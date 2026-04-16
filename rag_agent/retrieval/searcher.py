"""
Dual-path hybrid searcher.

Path B (direct L2)
  Hybrid search chunk_index directly → top-M chunks.

Path A (L1 → expand to L2)
    1. Hybrid search toc_index (level >= 1) → top-N sections.
    2. Fetch L2 chunks from chunk_index whose section_path matches those sections.

Path B always runs first. Path A is only invoked when direct retrieval looks weak.
Results are merged and deduplicated by chunk_id (highest score wins).

L0 doc summaries are fetched separately for context enrichment.
"""

from __future__ import annotations

import asyncio
import logging
from threading import Lock
from typing import Any

from pymilvus import (
    AnnSearchRequest,
    Collection,
    WeightedRanker,
    connections,
)

from rag_agent.config import (
    CHUNK_COLLECTION,
    HYBRID_DENSE_WEIGHT,
    HYBRID_SPARSE_WEIGHT,
    PATH_A_TRIGGER_CHUNKS,
    PATH_A_TRIGGER_DOCS,
    PATH_A_TOP_SECTIONS,
    PATH_B_TOP_CHUNKS,
    TOC_COLLECTION,
    get_embeddings,
    get_milvus_connection_args,
)
from rag_agent.cache import normalize_cache_text
from rag_agent.models import QueryAnalysis, RetrievedChunk, SubQuery

logger = logging.getLogger(__name__)

_RETRIEVAL_ALIAS = "rag_agent_retrieval"
_COLLECTIONS_LOCK = Lock()
_LOADED_COLLECTIONS: tuple[Collection, Collection] | None = None


def _get_loaded_collections() -> tuple[Collection, Collection]:
    global _LOADED_COLLECTIONS
    if _LOADED_COLLECTIONS is not None:
        return _LOADED_COLLECTIONS

    with _COLLECTIONS_LOCK:
        if _LOADED_COLLECTIONS is not None:
            return _LOADED_COLLECTIONS

        conn_args = get_milvus_connection_args()
        connections.connect(alias=_RETRIEVAL_ALIAS, **conn_args)
        toc_col = Collection(TOC_COLLECTION, using=_RETRIEVAL_ALIAS)
        chunk_col = Collection(CHUNK_COLLECTION, using=_RETRIEVAL_ALIAS)
        toc_col.load()
        chunk_col.load()
        _LOADED_COLLECTIONS = (toc_col, chunk_col)

    return _LOADED_COLLECTIONS


def warm_retrieval_resources() -> None:
    _get_loaded_collections()


def _build_metadata_expr(metadata_filter: dict[str, Any] | None) -> str | None:
    """Convert a metadata filter dict to a Milvus boolean expression."""
    if not metadata_filter:
        return None
    parts = []
    for key, value in metadata_filter.items():
        if isinstance(value, str):
            parts.append(f'metadata["{key}"] == "{value}"')
        elif isinstance(value, (int, float)):
            parts.append(f'metadata["{key}"] == {value}')
        elif isinstance(value, bool):
            parts.append(f'metadata["{key}"] == {"true" if value else "false"}')
    return " && ".join(parts) if parts else None


async def _embed_query(query: str) -> list[float]:
    embedder = get_embeddings()
    return await embedder.aembed_query(query)


async def _embed_sub_queries(sub_queries: list[SubQuery]) -> dict[str, list[float]]:
    if not sub_queries:
        return {}

    queries_by_key: dict[str, str] = {}
    for sub_query in sub_queries:
        key = normalize_cache_text(sub_query.query).lower()
        if key and key not in queries_by_key:
            queries_by_key[key] = sub_query.query

    embedder = get_embeddings()
    embeddings = await embedder.aembed_documents(list(queries_by_key.values()))
    return {
        key: embedding
        for key, embedding in zip(queries_by_key.keys(), embeddings)
    }


def _hybrid_search(
    col: Collection,
    dense_vector: list[float],
    query_text: str,
    extra_expr: str | None,
    top_k: int,
    output_fields: list[str],
) -> list[dict]:
    """
    Run sparse+dense hybrid search on *col*.

    Returns list of hit dicts with output_fields + 'distance'.
    """
    dense_req = AnnSearchRequest(
        data=[dense_vector],
        anns_field="dense_vector",
        param={"metric_type": "IP", "params": {}},
        limit=top_k,
        expr=extra_expr,
    )
    sparse_req = AnnSearchRequest(
        data=[query_text],
        anns_field="sparse_vector",
        param={},
        limit=top_k,
        expr=extra_expr,
    )

    ranker = WeightedRanker(HYBRID_SPARSE_WEIGHT, HYBRID_DENSE_WEIGHT)
    results = col.hybrid_search(
        [sparse_req, dense_req],
        rerank=ranker,
        limit=top_k,
        output_fields=output_fields,
    )

    hits = []
    for hit in results[0]:
        record = {field: hit.entity.get(field) for field in output_fields}
        record["_score"] = hit.distance
        hits.append(record)
    return hits


async def _path_a(
    toc_col: Collection,
    chunk_col: Collection,
    sub_query: SubQuery,
    dense_vec: list[float],
    meta_expr: str | None,
) -> list[RetrievedChunk]:
    """L1 section search → expand to L2 chunks."""
    # Filter to sections only (level >= 1)
    level_expr = "level >= 1"
    expr = f"{level_expr} && {meta_expr}" if meta_expr else level_expr

    section_hits = _hybrid_search(
        toc_col,
        dense_vec,
        sub_query.query,
        expr,
        PATH_A_TOP_SECTIONS,
        ["doc_id", "section_path", "summary"],
    )
    if not section_hits:
        return []

    matched_paths = [h["section_path"] for h in section_hits]
    # Build IN expression for section paths
    path_list = ", ".join(f'"{p}"' for p in matched_paths)
    path_expr = f"section_path in [{path_list}]"
    full_expr = f"{path_expr} && {meta_expr}" if meta_expr else path_expr

    # Fetch all chunks from matched sections (no re-embedding needed — just scalar filter)
    query_results = chunk_col.query(
        expr=full_expr,
        output_fields=["chunk_id", "doc_id", "section_path", "text", "metadata"],
        limit=PATH_A_TOP_SECTIONS * 10,
    )

    return [
        RetrievedChunk(
            chunk_id=r["chunk_id"],
            doc_id=r["doc_id"],
            section_path=r["section_path"],
            text=r["text"],
            metadata=r.get("metadata") or {},
            score=0.5,  # Section-expansion: use mid-range score
        )
        for r in query_results
    ]


async def _path_b(
    chunk_col: Collection,
    sub_query: SubQuery,
    dense_vec: list[float],
    meta_expr: str | None,
) -> list[RetrievedChunk]:
    """Direct L2 chunk search."""
    hits = _hybrid_search(
        chunk_col,
        dense_vec,
        sub_query.query,
        meta_expr,
        PATH_B_TOP_CHUNKS,
        ["chunk_id", "doc_id", "section_path", "text", "metadata"],
    )

    return [
        RetrievedChunk(
            chunk_id=h["chunk_id"],
            doc_id=h["doc_id"],
            section_path=h["section_path"],
            text=h["text"],
            metadata=h.get("metadata") or {},
            score=h["_score"],
        )
        for h in hits
    ]


def _merge_chunks(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """Deduplicate by chunk_id, keeping highest score."""
    seen: dict[str, RetrievedChunk] = {}
    for c in chunks:
        existing = seen.get(c.chunk_id)
        if existing is None or c.score > existing.score:
            seen[c.chunk_id] = c
    return list(seen.values())


def _should_run_path_a(
    query_analysis: QueryAnalysis,
    path_b_chunks: list[RetrievedChunk],
) -> bool:
    if not path_b_chunks:
        return True

    unique_docs = {chunk.doc_id for chunk in path_b_chunks}
    if len(path_b_chunks) < PATH_A_TRIGGER_CHUNKS:
        return True

    if query_analysis.is_multi_hop and len(unique_docs) < PATH_A_TRIGGER_DOCS:
        return True

    return False


async def _fetch_doc_context(
    toc_col: Collection,
    doc_ids: list[str],
) -> dict[str, str]:
    """Fetch L0 (doc root) summaries for context enrichment."""
    if not doc_ids:
        return {}
    id_list = ", ".join(f'"{d}"' for d in doc_ids)
    expr = f'level == 0 && doc_id in [{id_list}]'
    results = toc_col.query(
        expr=expr,
        output_fields=["doc_id", "summary"],
        limit=len(doc_ids),
    )
    return {r["doc_id"]: r["summary"] for r in results}


async def retrieve(
    query_analysis: QueryAnalysis,
    path_b_only: bool = False,
) -> tuple[list[RetrievedChunk], dict[str, str]]:
    """
    Run dual-path retrieval for all sub-queries.

    Parameters
    ----------
    query_analysis: Output from query_analyzer.
    path_b_only:    Skip Path A (used on judge re-entry for speed).

    Returns
    -------
    (merged_chunks, doc_context_dict)
    """
    toc_col, chunk_col = _get_loaded_collections()
    query_vectors = await _embed_sub_queries(query_analysis.sub_queries)

    all_chunks: list[RetrievedChunk] = []

    async def _search_one(sq: SubQuery) -> list[RetrievedChunk]:
        key = normalize_cache_text(sq.query).lower()
        dense_vec = query_vectors.get(key)
        if dense_vec is None:
            dense_vec = await _embed_query(sq.query)
        meta_expr = _build_metadata_expr(sq.metadata_filter)

        merged: list[RetrievedChunk] = []
        path_b_chunks: list[RetrievedChunk] = []

        try:
            path_b_chunks = await _path_b(chunk_col, sq, dense_vec, meta_expr)
            merged.extend(path_b_chunks)
        except Exception as exc:
            logger.warning("Direct retrieval path failed: %s", exc)

        if path_b_only or not _should_run_path_a(query_analysis, path_b_chunks):
            return merged

        try:
            merged.extend(await _path_a(toc_col, chunk_col, sq, dense_vec, meta_expr))
        except Exception as exc:
            logger.warning("Section expansion path failed: %s", exc)

        return merged

    sub_results = await asyncio.gather(
        *[_search_one(sq) for sq in query_analysis.sub_queries]
    )
    for sr in sub_results:
        all_chunks.extend(sr)

    merged = _merge_chunks(all_chunks)

    doc_ids = list({c.doc_id for c in merged})
    doc_context = await _fetch_doc_context(toc_col, doc_ids)

    logger.info(
        "Retrieved %d unique chunks from %d doc(s) (path_b_only=%s)",
        len(merged),
        len(doc_ids),
        path_b_only,
    )
    return merged, doc_context
