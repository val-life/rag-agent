"""
Jina Reranker v3 client.

Calls https://api.jina.ai/v1/rerank with model jina-reranker-v3.
Returns the top-N chunks sorted by relevance score.

Retry strategy: exponential backoff on 429 / 5xx, max 3 attempts.
Graceful fallback: if all retries fail, chunks are returned sorted by their
existing hybrid-search score (no reranking).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from threading import Lock

import httpx

from rag_agent.cache import LRUCache, normalize_cache_text
from rag_agent.config import RERANKER_TOP_N, RERANK_CACHE_SIZE, get_jina_api_key
from rag_agent.models import RetrievedChunk

logger = logging.getLogger(__name__)

_JINA_ENDPOINT = "https://api.jina.ai/v1/rerank"
_MODEL = "jina-reranker-v3"
_MAX_RETRIES = 3
_BASE_DELAY = 1.0  # seconds
_RERANK_CACHE = LRUCache[list[tuple[int, float]]](RERANK_CACHE_SIZE)
_RERANK_CLIENT: httpx.AsyncClient | None = None
_RERANK_CLIENT_LOCK = Lock()


def _get_client() -> httpx.AsyncClient:
    global _RERANK_CLIENT
    if _RERANK_CLIENT is None:
        with _RERANK_CLIENT_LOCK:
            if _RERANK_CLIENT is None:
                _RERANK_CLIENT = httpx.AsyncClient(timeout=30.0)
    return _RERANK_CLIENT


def _cache_key(query: str, documents: list[str], top_n: int) -> str:
    payload = {
        "query": normalize_cache_text(query).lower(),
        "documents": [normalize_cache_text(document) for document in documents],
        "top_n": top_n,
    }
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("utf-8")).hexdigest()


def _apply_cached_results(
    unique_chunks: list[RetrievedChunk],
    cached: list[tuple[int, float]],
) -> list[RetrievedChunk]:
    reranked: list[RetrievedChunk] = []
    for idx, score in cached:
        if idx >= len(unique_chunks):
            continue
        reranked.append(unique_chunks[idx].model_copy(update={"score": score}))
    return reranked


async def rerank(
    query: str,
    chunks: list[RetrievedChunk],
    top_n: int = RERANKER_TOP_N,
) -> list[RetrievedChunk]:
    """
    Rerank *chunks* against *query* using Jina Reranker v3.

    Returns the top-*top_n* chunks sorted by descending relevance score.
    Falls back to hybrid-score ordering if the API is unavailable.
    """
    if not chunks:
        return []

    # Deduplicate identical texts before sending to avoid wasting tokens.
    seen_texts: dict[str, RetrievedChunk] = {}
    for c in chunks:
        if c.text not in seen_texts:
            seen_texts[c.text] = c
    unique_chunks = list(seen_texts.values())

    documents = [c.text for c in unique_chunks]
    effective_top_n = min(top_n, len(documents))
    cache_key = _cache_key(query, documents, effective_top_n)
    cached = _RERANK_CACHE.get(cache_key)
    if cached is not None:
        return _apply_cached_results(unique_chunks, cached)

    payload = {
        "model": _MODEL,
        "query": query,
        "documents": documents,
        "top_n": effective_top_n,
        "return_documents": False,
    }
    headers = {
        "Authorization": f"Bearer {get_jina_api_key()}",
        "Content-Type": "application/json",
    }

    for attempt in range(1, _MAX_RETRIES + 1):
        try:
            response = await _get_client().post(_JINA_ENDPOINT, json=payload, headers=headers)

            if response.status_code == 200:
                data = response.json()
                results = data.get("results", [])
                cache_value = [
                    (item["index"], item["relevance_score"])
                    for item in results
                ]
                _RERANK_CACHE.set(cache_key, cache_value)
                reranked: list[RetrievedChunk] = []
                for idx, score in cache_value:
                    chunk = unique_chunks[idx].model_copy(update={"score": score})
                    reranked.append(chunk)
                logger.info(
                    "Jina reranker returned %d results (from %d candidates)",
                    len(reranked),
                    len(unique_chunks),
                )
                return reranked

            if response.status_code in (429, 500, 502, 503, 504):
                delay = _BASE_DELAY * (2 ** (attempt - 1))
                logger.warning(
                    "Jina API %d on attempt %d/%d; retrying in %.1fs",
                    response.status_code,
                    attempt,
                    _MAX_RETRIES,
                    delay,
                )
                await asyncio.sleep(delay)
                continue

            # Non-retryable error
            logger.error(
                "Jina API non-retryable error %d: %s",
                response.status_code,
                response.text[:200],
            )
            break

        except (httpx.TimeoutException, httpx.ConnectError) as exc:
            delay = _BASE_DELAY * (2 ** (attempt - 1))
            logger.warning(
                "Jina API connection error on attempt %d/%d (%s); retrying in %.1fs",
                attempt,
                _MAX_RETRIES,
                exc,
                delay,
            )
            await asyncio.sleep(delay)

    # Fallback: sort by existing hybrid search score
    logger.warning("Jina reranker unavailable; falling back to hybrid-search score ordering.")
    fallback = sorted(unique_chunks, key=lambda c: c.score, reverse=True)
    return fallback[:top_n]
