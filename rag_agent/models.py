from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field
from typing_extensions import TypedDict


# ---------------------------------------------------------------------------
# Document hierarchy (ingestion)
# ---------------------------------------------------------------------------

class SectionNode(BaseModel):
    title: str
    level: int  # 0 = doc root, 1 = h1, 2 = h2, etc.
    content: str  # raw text of this section (excluding sub-sections)
    section_path: str  # e.g. "Doc Title > Chapter 1 > Section 1.1"
    children: list["SectionNode"] = Field(default_factory=list)


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    section_path: str
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    chunk_index: int = 0  # position within the section


# ---------------------------------------------------------------------------
# Query pipeline
# ---------------------------------------------------------------------------

class SubQuery(BaseModel):
    query: str
    query_type: Literal["semantic", "keyword"] = "semantic"
    metadata_filter: dict[str, Any] | None = None


class QueryAnalysis(BaseModel):
    sub_queries: list[SubQuery] = Field(
        description="All queries to run, including rephrasings and keyword variants."
    )
    is_multi_hop: bool = Field(
        description="True if the question requires multiple independent facts to answer."
    )
    original_intent: str = Field(
        description="One-sentence summary of what the user is really asking."
    )


class JudgeResult(BaseModel):
    sufficient: bool = Field(
        description="True if the retrieved passages contain enough information to fully answer the question."
    )
    missing_info: str | None = Field(
        default=None,
        description="Description of what specific information is missing, if not sufficient.",
    )
    follow_up_queries: list[str] | None = Field(
        default=None,
        description="1-2 targeted search queries to find the missing information.",
    )


class RetrievedChunk(BaseModel):
    chunk_id: str
    doc_id: str
    section_path: str
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    score: float = 0.0


class Source(BaseModel):
    chunk_id: str
    doc_id: str
    section_path: str


class RAGResult(BaseModel):
    answer: str
    sources: list[Source]
    confidence: float = Field(ge=0.0, le=1.0)
    iterations_used: int
    error: str | None = None


# ---------------------------------------------------------------------------
# LangGraph state
# ---------------------------------------------------------------------------

def _merge_chunks(
    left: list[RetrievedChunk], right: list[RetrievedChunk]
) -> list[RetrievedChunk]:
    """Merge chunk lists, keeping highest-score occurrence per chunk_id."""
    seen: dict[str, RetrievedChunk] = {}
    for chunk in left + right:
        existing = seen.get(chunk.chunk_id)
        if existing is None or chunk.score > existing.score:
            seen[chunk.chunk_id] = chunk
    return list(seen.values())


class RAGState(TypedDict):
    query: str
    query_analysis: QueryAnalysis | None
    retrieved_chunks: Annotated[list[RetrievedChunk], _merge_chunks]
    reranked_chunks: list[RetrievedChunk]
    judge_result: JudgeResult | None
    answer: str
    iteration: int
    sources: list[Source]
    doc_context: dict[str, str]  # doc_id -> L0 summary text
