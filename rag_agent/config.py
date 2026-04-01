import os
from functools import lru_cache

from dotenv import load_dotenv
from langchain_openrouter import ChatOpenRouter
from langchain_openai import OpenAIEmbeddings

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


@lru_cache(maxsize=1)
def get_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        api_key=_require("OPEN_ROUTER_API_KEY"),
        base_url="https://openrouter.ai/api/v1",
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
TOC_COLLECTION = "toc_index"
CHUNK_COLLECTION = "chunk_index"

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
