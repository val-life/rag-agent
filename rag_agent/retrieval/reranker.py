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
import logging

import httpx

from rag_agent.config import RERANKER_TOP_N, get_jina_api_key
from rag_agent.models import RetrievedChunk

logger = logging.getLogger(__name__)

_JINA_ENDPOINT = "https://api.jina.ai/v1/rerank"
_MODEL = "jina-reranker-v3"
_MAX_RETRIES = 3
_BASE_DELAY = 1.0  # seconds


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
    payload = {
        "model": _MODEL,
        "query": query,
        "documents": documents,
        "top_n": min(top_n, len(documents)),
        "return_documents": False,
    }
    headers = {
        "Authorization": f"Bearer {get_jina_api_key()}",
        "Content-Type": "application/json",
    }

    for attempt in range(1, _MAX_RETRIES + 1):
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.post(_JINA_ENDPOINT, json=payload, headers=headers)

            if response.status_code == 200:
                data = response.json()
                results = data.get("results", [])
                reranked: list[RetrievedChunk] = []
                for item in results:
                    idx = item["index"]
                    score = item["relevance_score"]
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
