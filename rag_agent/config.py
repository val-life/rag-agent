import os
from functools import lru_cache
from typing import Any

import httpx
from dotenv import load_dotenv
from langchain_openrouter import ChatOpenRouter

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
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.dimensions = dimensions
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    async def _embed(self, inputs: list[str]) -> list[list[float]]:
        if not inputs:
            return []

        payload: dict[str, Any] = {
            "model": self.model,
            "input": inputs,
            "dimensions": self.dimensions,
        }
        async with httpx.AsyncClient(timeout=self.timeout, follow_redirects=True) as client:
            response = await client.post(
                f"{self.base_url}/embeddings",
                json=payload,
                headers=self._headers(),
            )
        response.raise_for_status()
        body = response.json()
        data = body.get("data") or []
        embeddings = [item.get("embedding") for item in data]

        if len(embeddings) != len(inputs) or any(not embedding for embedding in embeddings):
            raise ValueError("No embedding data received")

        return embeddings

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
RERANKER_TOP_N = 15
MAX_JUDGE_ITERATIONS = 2
CONTEXT_TOKEN_BUDGET = 8000

# Chunking settings
CHUNK_SIZE_TOKENS = 512
CHUNK_OVERLAP_TOKENS = 50
MIN_SECTION_TOKENS_FOR_SUMMARY = 100

# Embedding dimension
EMBEDDING_DIM = 2560
