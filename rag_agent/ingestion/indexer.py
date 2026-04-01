"""
Milvus / Zilliz Cloud indexer.

Creates or reuses two collections:
  toc_index   – L0 (doc root) + L1+ (section) records with dense+sparse vectors
                on the ``summary`` field.
  chunk_index – L2 raw chunk records with dense+sparse vectors on the ``text`` field.

Ingestion is idempotent: existing records for a doc_id are deleted before
re-inserting, so you can safely re-run ingestion when a file changes.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

from pymilvus import (
    Collection,
    CollectionSchema,
    DataType,
    FieldSchema,
    connections,
    utility,
)
from pymilvus.model.sparse import BM25EmbeddingFunction

from rag_agent.config import (
    CHUNK_COLLECTION,
    EMBEDDING_DIM,
    TOC_COLLECTION,
    get_embeddings,
    get_milvus_connection_args,
)
from rag_agent.ingestion.chunker import chunk_section
from rag_agent.ingestion.metadata import discover_schema, extract_metadata_batch, load_schema
from rag_agent.ingestion.parser import iter_all_nodes, parse_markdown_file
from rag_agent.ingestion.summarizer import summarize_all_nodes
from rag_agent.models import SectionNode

logger = logging.getLogger(__name__)

_EMBED_BATCH = 50
_UPSERT_BATCH = 100


# ---------------------------------------------------------------------------
# Collection definitions
# ---------------------------------------------------------------------------

def _toc_schema() -> CollectionSchema:
    fields = [
        FieldSchema("id", DataType.VARCHAR, max_length=64, is_primary=True),
        FieldSchema("doc_id", DataType.VARCHAR, max_length=256),
        FieldSchema("level", DataType.INT16),
        FieldSchema("section_path", DataType.VARCHAR, max_length=1024),
        FieldSchema("title", DataType.VARCHAR, max_length=512),
        FieldSchema("summary", DataType.VARCHAR, max_length=4096, enable_analyzer=True),
        FieldSchema("metadata", DataType.JSON),
        FieldSchema("dense_vector", DataType.FLOAT_VECTOR, dim=EMBEDDING_DIM),
        FieldSchema("sparse_vector", DataType.SPARSE_FLOAT_VECTOR),
    ]
    return CollectionSchema(fields, description="TOC index (L0 + L1 sections)")


def _chunk_schema() -> CollectionSchema:
    fields = [
        FieldSchema("chunk_id", DataType.VARCHAR, max_length=64, is_primary=True),
        FieldSchema("doc_id", DataType.VARCHAR, max_length=256),
        FieldSchema("section_path", DataType.VARCHAR, max_length=1024),
        FieldSchema("text", DataType.VARCHAR, max_length=8192, enable_analyzer=True),
        FieldSchema("metadata", DataType.JSON),
        FieldSchema("dense_vector", DataType.FLOAT_VECTOR, dim=EMBEDDING_DIM),
        FieldSchema("sparse_vector", DataType.SPARSE_FLOAT_VECTOR),
    ]
    return CollectionSchema(fields, description="Chunk index (L2 raw chunks)")


def _ensure_collection(name: str, schema: CollectionSchema, text_field: str) -> Collection:
    if utility.has_collection(name):
        col = Collection(name)
        col.load()
        return col

    col = Collection(name, schema)

    # Dense vector index
    col.create_index(
        "dense_vector",
        {"index_type": "AUTOINDEX", "metric_type": "IP"},
    )
    # Sparse vector index (BM25)
    col.create_index(
        "sparse_vector",
        {"index_type": "SPARSE_INVERTED_INDEX", "metric_type": "IP"},
    )
    # Create BM25 function on the text/summary field
    col.create_index(
        text_field,
        {
            "index_type": "INVERTED",
            "params": {
                "bm25_k1": 1.5,
                "bm25_b": 0.75,
            },
        },
    )
    col.load()
    logger.info("Created collection: %s", name)
    return col


# ---------------------------------------------------------------------------
# Embedding helpers
# ---------------------------------------------------------------------------

async def _embed_texts(texts: list[str]) -> list[list[float]]:
    embedder = get_embeddings()
    all_vectors: list[list[float]] = []
    for i in range(0, len(texts), _EMBED_BATCH):
        batch = texts[i : i + _EMBED_BATCH]
        vectors = await embedder.aembed_documents(batch)
        all_vectors.extend(vectors)
    return all_vectors


def _bm25_sparse(bm25_fn: BM25EmbeddingFunction, texts: list[str]) -> list[dict]:
    """Return BM25 sparse vectors as list of {token_id: weight} dicts."""
    sparse_matrix = bm25_fn.encode_documents(texts)
    result = []
    for i in range(sparse_matrix.shape[0]):
        row = sparse_matrix.getrow(i)
        result.append(dict(zip(row.indices.tolist(), row.data.tolist())))
    return result


def _doc_id(file_path: str | Path) -> str:
    p = Path(file_path)
    return hashlib.sha256(str(p.resolve()).encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Idempotent delete
# ---------------------------------------------------------------------------

def _delete_by_doc_id(col: Collection, doc_id: str, id_field: str = "id") -> None:
    expr = f'doc_id == "{doc_id}"'
    try:
        col.delete(expr)
        logger.debug("Deleted existing records for doc_id=%s from %s", doc_id, col.name)
    except Exception as exc:
        logger.warning("Delete failed for doc_id=%s: %s", doc_id, exc)


# ---------------------------------------------------------------------------
# Main ingestion entry point
# ---------------------------------------------------------------------------

async def ingest_file(
    file_path: str | Path,
    schema_dir: str | Path = ".",
) -> dict[str, int]:
    """
    Ingest a single markdown file into both Milvus collections.

    Returns a stats dict: {"toc_records": N, "chunk_records": M}.
    """
    file_path = Path(file_path)
    doc_id = _doc_id(file_path)

    # --- Parse ---
    root = parse_markdown_file(file_path)
    all_nodes = iter_all_nodes(root)
    logger.info(
        "Parsed %s → %d nodes (doc_id=%s)", file_path.name, len(all_nodes), doc_id
    )

    # --- Metadata ---
    schema_fields = load_schema(schema_dir)
    if not schema_fields:
        schema_fields = await discover_schema(
            [root.content], schema_dir=schema_dir
        )
    metadatas = await extract_metadata_batch(
        [root.content], schema_fields, concurrency=1
    )
    doc_metadata: dict[str, Any] = metadatas[0] if metadatas else {}

    # --- Summarize ---
    summaries = await summarize_all_nodes(all_nodes, concurrency=5)

    # --- Connect to Milvus ---
    conn_args = get_milvus_connection_args()
    connections.connect(**conn_args)

    toc_col = _ensure_collection(TOC_COLLECTION, _toc_schema(), "summary")
    chunk_col = _ensure_collection(CHUNK_COLLECTION, _chunk_schema(), "text")

    # --- Delete existing records for this doc (idempotent) ---
    _delete_by_doc_id(toc_col, doc_id)
    _delete_by_doc_id(chunk_col, doc_id, id_field="chunk_id")

    # --- Build TOC records (L0 + L1+) ---
    toc_texts = [summaries.get(n.section_path, n.title) for n in all_nodes]
    toc_dense = await _embed_texts(toc_texts)

    bm25_toc = BM25EmbeddingFunction()
    bm25_toc.fit(toc_texts)
    toc_sparse = _bm25_sparse(bm25_toc, toc_texts)

    toc_records = []
    for i, node in enumerate(all_nodes):
        record_id = hashlib.sha256(
            f"{doc_id}||{node.section_path}".encode()
        ).hexdigest()[:32]
        toc_records.append(
            {
                "id": record_id,
                "doc_id": doc_id,
                "level": node.level,
                "section_path": node.section_path,
                "title": node.title[:512],
                "summary": toc_texts[i][:4096],
                "metadata": doc_metadata,
                "dense_vector": toc_dense[i],
                "sparse_vector": toc_sparse[i],
            }
        )

    for i in range(0, len(toc_records), _UPSERT_BATCH):
        toc_col.insert(toc_records[i : i + _UPSERT_BATCH])
    toc_col.flush()
    logger.info("Upserted %d TOC records for %s", len(toc_records), file_path.name)

    # --- Build chunk records (L2) ---
    chunks = []
    for node in all_nodes:
        if node.level == 0:
            continue  # Skip root — chunks come from sections only
        chunks.extend(chunk_section(node, doc_id, doc_metadata))

    if chunks:
        chunk_texts = [c.text for c in chunks]
        chunk_dense = await _embed_texts(chunk_texts)

        bm25_chunk = BM25EmbeddingFunction()
        bm25_chunk.fit(chunk_texts)
        chunk_sparse = _bm25_sparse(bm25_chunk, chunk_texts)

        chunk_records = [
            {
                "chunk_id": c.chunk_id,
                "doc_id": c.doc_id,
                "section_path": c.section_path,
                "text": c.text[:8192],
                "metadata": c.metadata,
                "dense_vector": chunk_dense[j],
                "sparse_vector": chunk_sparse[j],
            }
            for j, c in enumerate(chunks)
        ]

        for i in range(0, len(chunk_records), _UPSERT_BATCH):
            chunk_col.insert(chunk_records[i : i + _UPSERT_BATCH])
        chunk_col.flush()
        logger.info(
            "Upserted %d chunk records for %s", len(chunk_records), file_path.name
        )

    return {"toc_records": len(toc_records), "chunk_records": len(chunks)}


async def ingest_directory(
    directory: str | Path,
    schema_dir: str | Path | None = None,
    glob: str = "**/*.md",
) -> dict[str, dict[str, int]]:
    """
    Ingest all markdown files matching *glob* under *directory*.

    Returns a dict mapping filename → stats.
    """
    directory = Path(directory)
    schema_dir = Path(schema_dir) if schema_dir else directory

    # Discover schema from up to 3 representative files first.
    all_files = sorted(directory.glob(glob))
    if not all_files:
        logger.warning("No markdown files found in %s", directory)
        return {}

    sample_texts = [
        p.read_text(encoding="utf-8")[:2000] for p in all_files[:3]
    ]
    await discover_schema(sample_texts, schema_dir=schema_dir)

    results: dict[str, dict[str, int]] = {}
    for fp in all_files:
        try:
            stats = await ingest_file(fp, schema_dir=schema_dir)
            results[fp.name] = stats
        except Exception as exc:
            logger.error("Failed to ingest %s: %s", fp.name, exc)
            results[fp.name] = {"error": str(exc)}

    return results
