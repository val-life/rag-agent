"""
Public entry point for the RAG agent.

Usage (standalone):
    import asyncio
    from rag_agent.agent import rag_query

    result = asyncio.run(rag_query("What is the main finding of the 2019 report?"))
    print(result.answer)
    for s in result.sources:
        print(f"  [{s.doc_id}] {s.section_path}")

Usage (as a LangChain Tool):
    from rag_agent.agent import as_tool
    tool = as_tool()
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Any

warnings.filterwarnings(
    "ignore",
    message=r"Core Pydantic V1 functionality isn't compatible with Python 3\.14 or greater\.",
    category=UserWarning,
)

from rag_agent.graph import build_graph
from rag_agent.models import RAGResult, Source

logger = logging.getLogger(__name__)

_compiled_graph = None
_schema_dir: Path = Path(".")


def _build_initial_state(
    query: str,
) -> dict[str, Any]:
    return {
        "query": query,
        "query_analysis": None,
        "retrieved_chunks": [],
        "reranked_chunks": [],
        "judge_result": None,
        "answer": "",
        "iteration": 0,
        "sources": [],
        "doc_context": {},
    }


async def _invoke_graph(
    query: str,
    schema_dir: str | Path | None = None,
) -> dict[str, Any]:
    if schema_dir is not None:
        graph = build_graph(schema_dir=schema_dir)
    else:
        graph = _get_graph()

    initial_state = _build_initial_state(query=query)
    return await graph.ainvoke(initial_state)


def _confidence_from_reranked(reranked: list[Any]) -> float:
    if reranked:
        top_score = reranked[0].score
        return round(min(1.0, max(0.0, float(top_score))), 3)
    return 0.0


def configure(schema_dir: str | Path = ".") -> None:
    """
    Call this once at startup to set the schema directory and pre-compile the graph.
    If not called, defaults are used on first ``rag_query`` call.
    """
    global _compiled_graph, _schema_dir
    from rag_agent.retrieval.searcher import warm_retrieval_resources

    _schema_dir = Path(schema_dir)
    _compiled_graph = build_graph(schema_dir=_schema_dir)
    warm_retrieval_resources()
    logger.info("RAG agent configured with schema_dir=%s", _schema_dir)


def _get_graph():
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_graph(schema_dir=_schema_dir)
    return _compiled_graph


async def rag_query(
    query: str,
    schema_dir: str | Path | None = None,
) -> RAGResult:
    """
    Run a full RAG pipeline for *query*.

    Parameters
    ----------
    query:      The user's natural language question.
    schema_dir: Directory containing ``_metadata_schema.json``.
                If None, uses the directory set by :func:`configure` (default: cwd).

    Returns
    -------
    RAGResult with answer, sources, confidence, and iterations_used.
    """
    try:
        final_state = await _invoke_graph(query=query, schema_dir=schema_dir)
    except Exception as exc:
        logger.error("RAG pipeline failed: %s", exc, exc_info=True)
        return RAGResult(
            answer=f"An error occurred while processing your query: {exc}",
            sources=[],
            confidence=0.0,
            iterations_used=0,
            error=str(exc),
        )

    sources: list[Source] = final_state.get("sources", [])
    reranked = final_state.get("reranked_chunks", [])
    iterations = final_state.get("iteration", 1)

    return RAGResult(
        answer=final_state.get("answer", ""),
        sources=sources,
        confidence=_confidence_from_reranked(reranked),
        iterations_used=iterations,
        error=None,
    )


def as_tool():
    """
    Wrap rag_query as a LangChain Tool for use in agent frameworks.

    Requires langchain-core to be installed (already a dependency).
    """
    import asyncio

    from langchain_core.tools import Tool

    def _sync_query(query: str) -> str:
        result = asyncio.get_event_loop().run_until_complete(rag_query(query))
        source_lines = "\n".join(
            f"  - [{s.doc_id}] {s.section_path}" for s in result.sources
        )
        return f"{result.answer}\n\nSources:\n{source_lines}"

    return Tool(
        name="knowledge_search",
        func=_sync_query,
        description=(
            "Search the knowledge base to answer questions. "
            "Input should be a clear, specific question in natural language."
        ),
    )
