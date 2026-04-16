import os
from functools import lru_cache
from threading import Lock
from typing import Any

import httpx
from dotenv import load_dotenv
from langchain_openrouter import ChatOpenRouter

from rag_agent.cache import LRUCache, normalize_cache_text

load_dotenv()


def _require(key: str) -> str:
    value = os.getenv(key)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {key}")
    return value


@lru_cache(maxsize=1)
def get_llm() -> ChatOpenRouter:
    return ChatOpenRouter(
        api_key=_require("OPEN_ROUTER_API_KEY"),
        model="x-ai/grok-4.1-fast",
        temperature=0.3,
        streaming=False,
        reasoning={"enabled": False},
    )


class OpenRouterEmbeddingsClient:
    def __init__(
        self,
        api_key: str,
        model: str,
        dimensions: int,
        base_url: str = "https://openrouter.ai/api/v1",
        timeout: float = 60.0,
        cache_size: int | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.dimensions = dimensions
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._cache = LRUCache[list[float]](cache_size or EMBEDDING_CACHE_SIZE)
        self._client: httpx.AsyncClient | None = None
        self._client_lock = Lock()

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            with self._client_lock:
                if self._client is None:
                    self._client = httpx.AsyncClient(
                        timeout=self.timeout,
                        follow_redirects=True,
                    )
        return self._client

    async def _embed(self, inputs: list[str]) -> list[list[float]]:
        if not inputs:
            return []

        normalized_inputs = [normalize_cache_text(text) for text in inputs]
        cached_embeddings: dict[str, list[float]] = {}
        missing_texts: list[str] = []
        missing_keys: list[str] = []
        seen_missing: set[str] = set()

        for text, key in zip(inputs, normalized_inputs):
            cached = self._cache.get(key)
            if cached is not None:
                cached_embeddings[key] = cached
                continue
            if key in seen_missing:
                continue
            seen_missing.add(key)
            missing_texts.append(text)
            missing_keys.append(key)

        if missing_texts:
            payload: dict[str, Any] = {
                "model": self.model,
                "input": missing_texts,
                "dimensions": self.dimensions,
            }
            response = await self._get_client().post(
                f"{self.base_url}/embeddings",
                json=payload,
                headers=self._headers(),
            )
            response.raise_for_status()
            body = response.json()
            data = body.get("data") or []
            embeddings = [item.get("embedding") for item in data]

            if len(embeddings) != len(missing_texts) or any(not embedding for embedding in embeddings):
                raise ValueError("No embedding data received")

            for key, embedding in zip(missing_keys, embeddings):
                self._cache.set(key, embedding)
                cached_embeddings[key] = embedding

        return [cached_embeddings[key] for key in normalized_inputs]

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        return await self._embed(texts)

    async def aembed_query(self, text: str) -> list[float]:
        return (await self._embed([text]))[0]


@lru_cache(maxsize=1)
def get_embeddings() -> OpenRouterEmbeddingsClient:
    return OpenRouterEmbeddingsClient(
        api_key=_require("OPEN_ROUTER_API_KEY"),
        model="perplexity/pplx-embed-v1-4b",
        dimensions=2560,
        cache_size=EMBEDDING_CACHE_SIZE,
    )


def get_milvus_connection_args() -> dict:
    return {
        "uri": _require("ZILLIZ_ENDPOINT"),
        "user": _require("MILVUS_USER"),
        "password": _require("MILVUS_PASSWORD"),
    }


def get_jina_api_key() -> str:
    return _require("JINA_API_KEY")


# Collection names
# v2 uses Milvus server-side BM25 functions for correct sparse+dense hybrid search.
TOC_COLLECTION = os.getenv("RAG_TOC_COLLECTION", "toc_index_v2")
CHUNK_COLLECTION = os.getenv("RAG_CHUNK_COLLECTION", "chunk_index_v2")

# Retrieval settings
HYBRID_DENSE_WEIGHT = 1.0
HYBRID_SPARSE_WEIGHT = 0.7
PATH_A_TOP_SECTIONS = 5
PATH_B_TOP_CHUNKS = 15
PATH_A_TRIGGER_DOCS = 2
PATH_A_TRIGGER_CHUNKS = 8
RERANKER_TOP_N = 15
MAX_JUDGE_ITERATIONS = 2
CONTEXT_TOKEN_BUDGET = 8000
SIMPLE_QUERY_SUBQUERY_LIMIT = 3
MULTI_HOP_QUERY_SUBQUERY_LIMIT = 5
EMBEDDING_CACHE_SIZE = 1024
QUERY_ANALYSIS_CACHE_SIZE = 256
RERANK_CACHE_SIZE = 256

# Chunking settings
CHUNK_SIZE_TOKENS = 512
CHUNK_OVERLAP_TOKENS = 50
MIN_SECTION_TOKENS_FOR_SUMMARY = 100

# Embedding dimension
EMBEDDING_DIM = 2560
