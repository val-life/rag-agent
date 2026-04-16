"""
MuSiQue-Answerable benchmark runner.

This runner builds a dedicated benchmark corpus from the paragraphs shipped with
MuSiQue, ingests it into isolated Milvus collections, and evaluates the live
retrieval stack in parallel.

Usage:
    python -m rag_agent.benchmark.musique --split dev --limit 10 --parallelism 4

Notes:
    - The benchmark uses a fast-path corpus ingester for MuSiQue paragraphs so
      setup does not depend on LLM summarization or metadata extraction.
        - Retrieval mode evaluates query analysis, hybrid retrieval, and reranking.
        - Full mode keeps the original end-to-end answer generation path.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
import re
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from huggingface_hub import hf_hub_download

logger = logging.getLogger(__name__)

DATASET_REPO = "dgslibisey/MuSiQue"
DATASET_FILES = {
    "dev": "musique_ans_v1.0_dev.jsonl",
    "train": "musique_ans_v1.0_train.jsonl",
}
TOC_BATCH_SIZE = 100
EMBED_BATCH_SIZE = 50
LOAD_PROGRESS_EVERY = 100
INGEST_PROGRESS_EVERY = 250

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b")
_PUNCT_RE = re.compile(r"[^a-z0-9\s]")
_SLUG_RE = re.compile(r"[^a-z0-9]+")


@dataclass(frozen=True)
class ParagraphDoc:
    key: str
    title: str
    text: str
    file_path: Path
    doc_id: str


@dataclass(frozen=True)
class MusiqueExample:
    example_id: str
    question: str
    answers: tuple[str, ...]
    supporting_doc_ids: frozenset[str]


def _slugify(value: str) -> str:
    slug = _SLUG_RE.sub("-", value.lower()).strip("-")
    return slug or "doc"


def _compute_doc_id(file_path: Path) -> str:
    return hashlib.sha256(str(file_path.resolve()).encode("utf-8")).hexdigest()[:16]


def _paragraph_key(title: str, text: str) -> str:
    digest = hashlib.sha256(f"{title}\n{text}".encode("utf-8")).hexdigest()
    return digest[:16]


def _chunk_id(doc_id: str) -> str:
    return hashlib.sha256(f"{doc_id}||chunk".encode("utf-8")).hexdigest()[:32]


def _toc_record_id(doc_id: str, section_path: str) -> str:
    return hashlib.sha256(f"{doc_id}||{section_path}".encode("utf-8")).hexdigest()[:32]


def _normalize_answer(text: str) -> str:
    text = text.lower()
    text = _PUNCT_RE.sub(" ", text)
    text = _ARTICLES_RE.sub(" ", text)
    return " ".join(text.split())


def _exact_match(prediction: str, gold_answers: Iterable[str]) -> float:
    normalized_prediction = _normalize_answer(prediction)
    return float(any(normalized_prediction == _normalize_answer(answer) for answer in gold_answers))


def _contains_answer(prediction: str, gold_answers: Iterable[str]) -> float:
    normalized_prediction = _normalize_answer(prediction)
    if not normalized_prediction:
        return 0.0

    for answer in gold_answers:
        normalized_answer = _normalize_answer(answer)
        if normalized_answer and normalized_answer in normalized_prediction:
            return 1.0
    return 0.0


def _token_f1(prediction: str, gold_answers: Iterable[str]) -> float:
    pred_tokens = _normalize_answer(prediction).split()
    if not pred_tokens:
        return 0.0

    best = 0.0
    for answer in gold_answers:
        gold_tokens = _normalize_answer(answer).split()
        if not gold_tokens:
            continue

        overlap = 0
        remaining = gold_tokens.copy()
        for token in pred_tokens:
            if token in remaining:
                overlap += 1
                remaining.remove(token)

        if overlap == 0:
            continue

        precision = overlap / len(pred_tokens)
        recall = overlap / len(gold_tokens)
        score = 2 * precision * recall / (precision + recall)
        if score > best:
            best = score

    return best


def _doc_hit_and_recall(
    observed_doc_ids: Iterable[str],
    supporting_doc_ids: frozenset[str],
) -> tuple[float, float]:
    observed = set(observed_doc_ids)
    overlap = len(observed & set(supporting_doc_ids))
    hit = float(overlap > 0)
    recall = overlap / len(supporting_doc_ids) if supporting_doc_ids else 0.0
    return hit, recall


def _all_support_docs_retrieved(
    observed_doc_ids: Iterable[str],
    supporting_doc_ids: frozenset[str],
) -> float:
    if not supporting_doc_ids:
        return 0.0
    observed = set(observed_doc_ids)
    return float(set(supporting_doc_ids).issubset(observed))


def _write_markdown_doc(file_path: Path, title: str, text: str) -> None:
    content = f"# {title}\n\n## Paragraph\n\n{text.strip()}\n"
    file_path.write_text(content, encoding="utf-8")


def _load_examples(
    split: str,
    limit: int | None,
    offset: int,
    corpus_dir: Path,
) -> tuple[list[MusiqueExample], list[ParagraphDoc]]:
    filename = DATASET_FILES[split]
    dataset_path = Path(
        hf_hub_download(repo_id=DATASET_REPO, repo_type="dataset", filename=filename)
    )

    corpus_dir.mkdir(parents=True, exist_ok=True)

    paragraph_docs: dict[str, ParagraphDoc] = {}
    examples: list[MusiqueExample] = []

    logger.info(
        "Loading MuSiQue split=%s offset=%d limit=%s into corpus_dir=%s",
        split,
        offset,
        "all" if limit is None else limit,
        corpus_dir,
    )

    with dataset_path.open("r", encoding="utf-8") as handle:
        for line_index, line in enumerate(handle):
            if line_index < offset:
                continue
            if limit is not None and len(examples) >= limit:
                break

            row = json.loads(line)
            if not row.get("answerable", True):
                continue

            supporting_indices = {
                paragraph["idx"]
                for paragraph in row.get("paragraphs", [])
                if paragraph.get("is_supporting")
            }
            supporting_indices.update(
                step["paragraph_support_idx"]
                for step in row.get("question_decomposition", [])
                if "paragraph_support_idx" in step
            )

            supporting_doc_ids: set[str] = set()
            for paragraph in row.get("paragraphs", []):
                title = (paragraph.get("title") or "Untitled").strip()
                text = (paragraph.get("paragraph_text") or "").strip()
                if not text:
                    continue

                key = _paragraph_key(title, text)
                doc = paragraph_docs.get(key)
                if doc is None:
                    file_path = corpus_dir / f"{_slugify(title)}-{key}.md"
                    if not file_path.exists():
                        _write_markdown_doc(file_path, title, text)
                    doc = ParagraphDoc(
                        key=key,
                        title=title,
                        text=text,
                        file_path=file_path,
                        doc_id=_compute_doc_id(file_path),
                    )
                    paragraph_docs[key] = doc

                if paragraph.get("idx") in supporting_indices:
                    supporting_doc_ids.add(doc.doc_id)

            answers = tuple(
                answer.strip()
                for answer in [row.get("answer", ""), *row.get("answer_aliases", [])]
                if answer and answer.strip()
            )
            if not answers:
                continue

            examples.append(
                MusiqueExample(
                    example_id=row["id"],
                    question=row["question"].strip(),
                    answers=answers,
                    supporting_doc_ids=frozenset(supporting_doc_ids),
                )
            )

            if len(examples) % LOAD_PROGRESS_EVERY == 0:
                logger.info(
                    "Loaded %d questions and %d unique paragraph docs so far (last_question=%s)",
                    len(examples),
                    len(paragraph_docs),
                    row["id"],
                )

    docs = sorted(paragraph_docs.values(), key=lambda item: item.file_path.name)
    logger.info(
        "Loaded %d questions and %d unique paragraph docs total",
        len(examples),
        len(docs),
    )
    return examples, docs


async def _embed_texts(texts: list[str], phase: str = "embedding") -> list[list[float]]:
    from rag_agent.config import get_embeddings

    embedder = get_embeddings()
    vectors: list[list[float]] = []
    for index in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[index : index + EMBED_BATCH_SIZE]
        logger.info(
            "%s batch %d-%d/%d",
            phase,
            index + 1,
            index + len(batch),
            len(texts),
        )
        vectors.extend(await embedder.aembed_documents(batch))
    return vectors


async def _ingest_paragraph_docs(
    docs: list[ParagraphDoc],
    clean: bool,
) -> dict[str, int]:
    from pymilvus import Collection, connections, utility

    from rag_agent.config import CHUNK_COLLECTION, TOC_COLLECTION, get_milvus_connection_args
    from rag_agent.ingestion.indexer import _chunk_schema, _delete_by_doc_id, _ensure_collection, _toc_schema

    logger.info(
        "Ingesting %d docs into collections toc=%s chunk=%s (clean=%s)",
        len(docs),
        TOC_COLLECTION,
        CHUNK_COLLECTION,
        clean,
    )
    connections.connect(**get_milvus_connection_args())

    if clean:
        logger.info("Dropping existing benchmark collections before fresh ingest")
        if utility.has_collection(TOC_COLLECTION):
            utility.drop_collection(TOC_COLLECTION)
        if utility.has_collection(CHUNK_COLLECTION):
            utility.drop_collection(CHUNK_COLLECTION)

    toc_col = _ensure_collection(TOC_COLLECTION, _toc_schema(), "summary")
    chunk_col = _ensure_collection(CHUNK_COLLECTION, _chunk_schema(), "text")

    if not clean:
        logger.info("Removing existing records doc-by-doc before reinsert")
        for index, doc in enumerate(docs, start=1):
            _delete_by_doc_id(toc_col, doc.doc_id)
            _delete_by_doc_id(chunk_col, doc.doc_id, id_field="chunk_id")
            if index % INGEST_PROGRESS_EVERY == 0 or index == len(docs):
                logger.info(
                    "Delete progress %d/%d (last_doc=%s)",
                    index,
                    len(docs),
                    doc.file_path.name,
                )

    vectors = await _embed_texts(
        [doc.text[:4096] for doc in docs],
        phase="Ingest embedding",
    )

    toc_records: list[dict[str, object]] = []
    chunk_records: list[dict[str, object]] = []
    for doc, vector in zip(docs, vectors, strict=True):
        section_path = f"{doc.title} > Paragraph"
        metadata: dict[str, object] = {}
        summary = doc.text[:4096]
        toc_records.append(
            {
                "id": _toc_record_id(doc.doc_id, doc.title[:1024]),
                "doc_id": doc.doc_id,
                "level": 0,
                "section_path": doc.title[:1024],
                "title": doc.title[:512],
                "summary": summary,
                "metadata": metadata,
                "dense_vector": vector,
            }
        )
        toc_records.append(
            {
                "id": _toc_record_id(doc.doc_id, section_path[:1024]),
                "doc_id": doc.doc_id,
                "level": 1,
                "section_path": section_path[:1024],
                "title": "Paragraph",
                "summary": summary,
                "metadata": metadata,
                "dense_vector": vector,
            }
        )
        chunk_records.append(
            {
                "chunk_id": _chunk_id(doc.doc_id),
                "doc_id": doc.doc_id,
                "section_path": section_path[:1024],
                "text": doc.text[:8192],
                "metadata": metadata,
                "dense_vector": vector,
            }
        )

    logger.info("Writing %d TOC records", len(toc_records))
    for index in range(0, len(toc_records), TOC_BATCH_SIZE):
        batch = toc_records[index : index + TOC_BATCH_SIZE]
        toc_col.insert(batch)
        logger.info(
            "TOC insert progress %d-%d/%d",
            index + 1,
            index + len(batch),
            len(toc_records),
        )
    toc_col.flush()

    logger.info("Writing %d chunk records", len(chunk_records))
    for index in range(0, len(chunk_records), TOC_BATCH_SIZE):
        batch = chunk_records[index : index + TOC_BATCH_SIZE]
        chunk_col.insert(batch)
        logger.info(
            "Chunk insert progress %d-%d/%d",
            index + 1,
            index + len(batch),
            len(chunk_records),
        )
    chunk_col.flush()

    Collection(TOC_COLLECTION).load()
    Collection(CHUNK_COLLECTION).load()

    logger.info("Finished ingest: %d docs, %d TOC records, %d chunk records", len(docs), len(toc_records), len(chunk_records))

    return {
        "documents": len(docs),
        "toc_records": len(toc_records),
        "chunk_records": len(chunk_records),
    }


def _existing_ingestion_stats(docs: list[ParagraphDoc]) -> dict[str, int]:
    return {
        "documents": len(docs),
        "toc_records": len(docs) * 2,
        "chunk_records": len(docs),
    }


def _assert_collections_exist() -> None:
    from pymilvus import connections, utility

    from rag_agent.config import CHUNK_COLLECTION, TOC_COLLECTION, get_milvus_connection_args

    connections.connect(**get_milvus_connection_args())

    missing: list[str] = []
    if not utility.has_collection(TOC_COLLECTION):
        missing.append(TOC_COLLECTION)
    if not utility.has_collection(CHUNK_COLLECTION):
        missing.append(CHUNK_COLLECTION)

    if missing:
        missing_list = ", ".join(missing)
        raise RuntimeError(
            f"Cannot use --skip-ingest because these benchmark collections do not exist: {missing_list}"
        )


async def _run_retrieval_queries(
    examples: list[MusiqueExample],
    schema_dir: Path,
    parallelism: int,
) -> list[dict[str, object]]:
    from rag_agent.retrieval.query_analyzer import analyze_query
    from rag_agent.retrieval.reranker import rerank
    from rag_agent.retrieval.searcher import retrieve

    logger.info(
        "Starting retrieval benchmark for %d questions with parallelism=%d",
        len(examples),
        parallelism,
    )
    semaphore = asyncio.Semaphore(max(1, parallelism))

    async def _run_one(index: int, example: MusiqueExample) -> dict[str, object]:
        async with semaphore:
            started_at = time.perf_counter()
            logger.info(
                "[Q %d/%d] start %s | %s",
                index,
                len(examples),
                example.example_id,
                example.question,
            )
            try:
                analysis = await analyze_query(example.question, schema_dir=schema_dir)
                retrieved_chunks, _ = await retrieve(analysis)
                reranked_chunks = await rerank(example.question, retrieved_chunks)
                latency = time.perf_counter() - started_at
            except Exception as exc:
                latency = time.perf_counter() - started_at
                logger.error(
                    "[Q %d/%d] error %s after %.1fs: %s",
                    index,
                    len(examples),
                    example.example_id,
                    latency,
                    exc,
                )
                return {
                    "id": example.example_id,
                    "question": example.question,
                    "supporting_doc_ids": sorted(example.supporting_doc_ids),
                    "is_multi_hop": False,
                    "sub_query_count": 0,
                    "sub_queries": [],
                    "retrieved_chunk_count": 0,
                    "reranked_chunk_count": 0,
                    "retrieved_doc_count": 0,
                    "reranked_doc_count": 0,
                    "retrieved_doc_ids": [],
                    "reranked_doc_ids": [],
                    "retrieved_doc_hit": 0.0,
                    "retrieved_doc_recall": 0.0,
                    "all_support_docs_retrieved": 0.0,
                    "reranked_doc_hit": 0.0,
                    "reranked_doc_recall": 0.0,
                    "all_support_docs_after_rerank": 0.0,
                    "latency_seconds": round(latency, 4),
                    "error": str(exc),
                }

        retrieved_doc_ids = sorted({chunk.doc_id for chunk in retrieved_chunks})
        reranked_doc_ids = sorted({chunk.doc_id for chunk in reranked_chunks})
        retrieved_hit, retrieved_recall = _doc_hit_and_recall(
            retrieved_doc_ids,
            example.supporting_doc_ids,
        )
        retrieved_all_support = _all_support_docs_retrieved(
            retrieved_doc_ids,
            example.supporting_doc_ids,
        )
        reranked_hit, reranked_recall = _doc_hit_and_recall(
            reranked_doc_ids,
            example.supporting_doc_ids,
        )
        reranked_all_support = _all_support_docs_retrieved(
            reranked_doc_ids,
            example.supporting_doc_ids,
        )

        logger.info(
            "[Q %d/%d] done %s in %.1fs | sub_queries=%d retrieved_docs=%d reranked_docs=%d support_hit=%.1f",
            index,
            len(examples),
            example.example_id,
            latency,
            len(analysis.sub_queries),
            len(retrieved_doc_ids),
            len(reranked_doc_ids),
            reranked_hit,
        )

        return {
            "id": example.example_id,
            "question": example.question,
            "supporting_doc_ids": sorted(example.supporting_doc_ids),
            "is_multi_hop": analysis.is_multi_hop,
            "sub_query_count": len(analysis.sub_queries),
            "sub_queries": [sub_query.query for sub_query in analysis.sub_queries],
            "retrieved_chunk_count": len(retrieved_chunks),
            "reranked_chunk_count": len(reranked_chunks),
            "retrieved_doc_count": len(retrieved_doc_ids),
            "reranked_doc_count": len(reranked_doc_ids),
            "retrieved_doc_ids": retrieved_doc_ids,
            "reranked_doc_ids": reranked_doc_ids,
            "retrieved_doc_hit": retrieved_hit,
            "retrieved_doc_recall": retrieved_recall,
            "all_support_docs_retrieved": retrieved_all_support,
            "reranked_doc_hit": reranked_hit,
            "reranked_doc_recall": reranked_recall,
            "all_support_docs_after_rerank": reranked_all_support,
            "latency_seconds": round(latency, 4),
            "error": None,
        }

    tasks = [asyncio.create_task(_run_one(index, example)) for index, example in enumerate(examples, start=1)]
    results: list[dict[str, object]] = []
    for task in asyncio.as_completed(tasks):
        results.append(await task)
    return results


async def _run_full_queries(
    examples: list[MusiqueExample],
    schema_dir: Path,
    parallelism: int,
) -> list[dict[str, object]]:
    from rag_agent.agent import configure, rag_query

    configure(schema_dir=schema_dir)
    logger.info(
        "Starting full benchmark for %d questions with parallelism=%d",
        len(examples),
        parallelism,
    )
    semaphore = asyncio.Semaphore(max(1, parallelism))

    async def _run_one(index: int, example: MusiqueExample) -> dict[str, object]:
        async with semaphore:
            started_at = time.perf_counter()
            logger.info(
                "[Q %d/%d] start %s | %s",
                index,
                len(examples),
                example.example_id,
                example.question,
            )
            result = await rag_query(example.question)
            latency = time.perf_counter() - started_at

        source_doc_ids = sorted({source.doc_id for source in result.sources})
        source_overlap = len(set(source_doc_ids) & set(example.supporting_doc_ids))
        logger.info(
            "[Q %d/%d] done %s in %.1fs | iterations=%d sources=%d support_hit=%.1f",
            index,
            len(examples),
            example.example_id,
            latency,
            result.iterations_used,
            len(result.sources),
            float(source_overlap > 0),
        )
        return {
            "id": example.example_id,
            "question": example.question,
            "gold_answers": list(example.answers),
            "prediction": result.answer,
            "exact_match": _exact_match(result.answer, example.answers),
            "contains_answer": _contains_answer(result.answer, example.answers),
            "token_f1": _token_f1(result.answer, example.answers),
            "support_doc_hit": float(source_overlap > 0),
            "support_doc_recall": (
                source_overlap / len(example.supporting_doc_ids)
                if example.supporting_doc_ids
                else 0.0
            ),
            "latency_seconds": round(latency, 4),
            "confidence": result.confidence,
            "iterations_used": result.iterations_used,
            "source_doc_ids": source_doc_ids,
            "supporting_doc_ids": sorted(example.supporting_doc_ids),
            "source_count": len(result.sources),
            "error": result.error,
        }

    tasks = [asyncio.create_task(_run_one(index, example)) for index, example in enumerate(examples, start=1)]
    results: list[dict[str, object]] = []
    for task in asyncio.as_completed(tasks):
        results.append(await task)
    return results


def _summarize_retrieval_results(
    args: argparse.Namespace,
    limit: int | None,
    ingest_stats: dict[str, int],
    results: list[dict[str, object]],
    wall_started: float,
) -> dict[str, object]:
    latencies = [float(row["latency_seconds"]) for row in results]
    errors = sum(1 for row in results if row.get("error"))
    sub_query_counts = [int(row["sub_query_count"]) for row in results]

    return {
        "dataset": "MuSiQue-Answerable",
        "mode": "retrieval",
        "split": args.split,
        "offset": args.offset,
        "limit": limit,
        "parallelism": args.parallelism,
        "collections": {
            "toc": os.environ["RAG_TOC_COLLECTION"],
            "chunk": os.environ["RAG_CHUNK_COLLECTION"],
        },
        "questions_loaded": len(results),
        "processed": len(results),
        "runtime_errors": errors,
        "ingestion": ingest_stats,
        "metrics": {
            "retrieved_doc_hit": round(statistics.mean(float(row["retrieved_doc_hit"]) for row in results), 4),
            "retrieved_doc_recall": round(statistics.mean(float(row["retrieved_doc_recall"]) for row in results), 4),
            "all_support_docs_retrieved": round(statistics.mean(float(row["all_support_docs_retrieved"]) for row in results), 4),
            "reranked_doc_hit": round(statistics.mean(float(row["reranked_doc_hit"]) for row in results), 4),
            "reranked_doc_recall": round(statistics.mean(float(row["reranked_doc_recall"]) for row in results), 4),
            "all_support_docs_after_rerank": round(statistics.mean(float(row["all_support_docs_after_rerank"]) for row in results), 4),
            "avg_sub_queries": round(statistics.mean(sub_query_counts), 4),
            "max_sub_queries": max(sub_query_counts, default=0),
            "avg_retrieved_doc_count": round(statistics.mean(float(row["retrieved_doc_count"]) for row in results), 4),
            "avg_reranked_doc_count": round(statistics.mean(float(row["reranked_doc_count"]) for row in results), 4),
        },
        "latency_seconds": {
            "avg": round(statistics.mean(latencies), 4),
            "p50": round(_percentile(latencies, 0.5), 4),
            "p95": round(_percentile(latencies, 0.95), 4),
        },
        "wall_clock_seconds": round(time.perf_counter() - wall_started, 4),
    }


def _summarize_full_results(
    args: argparse.Namespace,
    limit: int | None,
    ingest_stats: dict[str, int],
    predictions: list[dict[str, object]],
    wall_started: float,
) -> dict[str, object]:
    latencies = [float(row["latency_seconds"]) for row in predictions]
    errors = sum(1 for row in predictions if row.get("error"))
    answered = sum(1 for row in predictions if str(row.get("prediction", "")).strip())

    return {
        "dataset": "MuSiQue-Answerable",
        "mode": "full",
        "split": args.split,
        "offset": args.offset,
        "limit": limit,
        "parallelism": args.parallelism,
        "collections": {
            "toc": os.environ["RAG_TOC_COLLECTION"],
            "chunk": os.environ["RAG_CHUNK_COLLECTION"],
        },
        "questions_loaded": len(predictions),
        "answered": answered,
        "runtime_errors": errors,
        "ingestion": ingest_stats,
        "metrics": {
            "exact_match": round(statistics.mean(float(row["exact_match"]) for row in predictions), 4),
            "contains_answer": round(statistics.mean(float(row["contains_answer"]) for row in predictions), 4),
            "token_f1": round(statistics.mean(float(row["token_f1"]) for row in predictions), 4),
            "support_doc_hit": round(statistics.mean(float(row["support_doc_hit"]) for row in predictions), 4),
            "support_doc_recall": round(statistics.mean(float(row["support_doc_recall"]) for row in predictions), 4),
            "avg_confidence": round(statistics.mean(float(row["confidence"]) for row in predictions), 4),
        },
        "latency_seconds": {
            "avg": round(statistics.mean(latencies), 4),
            "p50": round(_percentile(latencies, 0.5), 4),
            "p95": round(_percentile(latencies, 0.95), 4),
        },
        "wall_clock_seconds": round(time.perf_counter() - wall_started, 4),
    }


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    ordered = sorted(values)
    index = (len(ordered) - 1) * percentile
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    weight = index - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _write_outputs(output_dir: Path, predictions: list[dict[str, object]], summary: dict[str, object]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "predictions.jsonl"
    with predictions_path.open("w", encoding="utf-8") as handle:
        for row in predictions:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _collection_name(prefix: str, split: str, limit: int | None, offset: int) -> str:
    limit_text = "all" if limit is None else str(limit)
    raw = f"musique_{prefix}_{split}_{offset}_{limit_text}"
    return re.sub(r"[^a-zA-Z0-9_]", "_", raw)[:120]


def _ensure_empty_schema(schema_dir: Path) -> None:
    schema_dir.mkdir(parents=True, exist_ok=True)
    schema_path = schema_dir / "_metadata_schema.json"
    if not schema_path.exists():
        schema_path.write_text('{"fields": []}', encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the MuSiQue-Answerable benchmark.")
    parser.add_argument(
        "--mode",
        choices=["retrieval", "full"],
        default="retrieval",
        help="Benchmark retrieval-only by default, or run the full answer-generation pipeline.",
    )
    parser.add_argument("--split", choices=sorted(DATASET_FILES), default="dev")
    parser.add_argument("--limit", type=int, default=5, help="Number of benchmark questions to run.")
    parser.add_argument("--offset", type=int, default=0, help="Question offset within the split.")
    parser.add_argument("--parallelism", type=int, default=3, help="Max concurrent rag_query calls.")
    parser.add_argument(
        "--output-dir",
        default=str(Path("benchmarks") / "musique" / "runs"),
        help="Directory where summary.json and predictions.jsonl will be written.",
    )
    parser.add_argument(
        "--corpus-dir",
        default=str(Path("benchmarks") / "musique" / "corpus"),
        help="Directory where generated markdown docs will be stored.",
    )
    parser.add_argument(
        "--prepare-corpus-only",
        action="store_true",
        help="Prepare and ingest the benchmark corpus but do not run queries.",
    )
    parser.add_argument(
        "--skip-clean",
        action="store_true",
        help="Reuse the existing benchmark collections instead of recreating them.",
    )
    parser.add_argument(
        "--skip-ingest",
        action="store_true",
        help="Reuse an already ingested benchmark corpus in Milvus and skip deletion, embedding, and reinsertion.",
    )
    return parser.parse_args()


async def _async_main(args: argparse.Namespace) -> int:
    limit = args.limit if args.limit and args.limit > 0 else None
    run_slug = f"{args.split}-offset{args.offset}-n{'all' if limit is None else limit}"
    output_dir = Path(args.output_dir) / run_slug
    corpus_dir = Path(args.corpus_dir) / run_slug
    schema_dir = output_dir / "schema"

    os.environ.setdefault("RAG_TOC_COLLECTION", _collection_name("toc", args.split, limit, args.offset))
    os.environ.setdefault("RAG_CHUNK_COLLECTION", _collection_name("chunk", args.split, limit, args.offset))

    _ensure_empty_schema(schema_dir)
    examples, docs = _load_examples(args.split, limit, args.offset, corpus_dir)
    if not examples:
        raise RuntimeError("No MuSiQue examples were loaded for the requested split/limit.")

    logger.info(
        "Prepared benchmark plan: mode=%s split=%s questions=%d docs=%d collections=(%s, %s)",
        args.mode,
        args.split,
        len(examples),
        len(docs),
        os.environ["RAG_TOC_COLLECTION"],
        os.environ["RAG_CHUNK_COLLECTION"],
    )

    wall_started = time.perf_counter()
    if args.skip_ingest:
        logger.info("Skipping ingest and reusing existing collections")
        _assert_collections_exist()
        ingest_stats = _existing_ingestion_stats(docs)
    else:
        ingest_stats = await _ingest_paragraph_docs(docs, clean=not args.skip_clean)

    if args.prepare_corpus_only:
        summary = {
            "dataset": "MuSiQue-Answerable",
            "mode": args.mode,
            "split": args.split,
            "offset": args.offset,
            "limit": limit,
            "parallelism": args.parallelism,
            "collections": {
                "toc": os.environ["RAG_TOC_COLLECTION"],
                "chunk": os.environ["RAG_CHUNK_COLLECTION"],
            },
            "prepared_only": True,
            "skip_ingest": args.skip_ingest,
            "questions_loaded": len(examples),
            "ingestion": ingest_stats,
            "wall_clock_seconds": round(time.perf_counter() - wall_started, 4),
        }
        _write_outputs(output_dir, [], summary)
        print(json.dumps(summary, indent=2))
        return 0

    if args.mode == "full":
        results = await _run_full_queries(examples, schema_dir=schema_dir, parallelism=args.parallelism)
        summary = _summarize_full_results(args, limit, ingest_stats, results, wall_started)
    else:
        results = await _run_retrieval_queries(examples, schema_dir=schema_dir, parallelism=args.parallelism)
        summary = _summarize_retrieval_results(args, limit, ingest_stats, results, wall_started)

    _write_outputs(output_dir, results, summary)
    print(json.dumps(summary, indent=2))
    return 0


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = _parse_args()
    return asyncio.run(_async_main(args))


if __name__ == "__main__":
    raise SystemExit(main())