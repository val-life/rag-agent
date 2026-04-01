"""
LangGraph state graph for the RAG agent.

Nodes:
  query_analyzer  – decompose query, generate sub-queries, extract filters
  retrieve        – dual-path hybrid search (L1 expand + L2 direct)
  rerank          – Jina Reranker v3 on merged candidates
  judge           – LLM completeness check; routes to generate or back to retrieve
  generate        – produce final answer with citations

Conditional edge:
  judge → generate   (sufficient or max iterations)
  judge → retrieve   (not sufficient, path_b_only=True for speed)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from rag_agent.config import CONTEXT_TOKEN_BUDGET, get_llm
from rag_agent.ingestion.chunker import count_tokens
from rag_agent.models import (
    JudgeResult,
    QueryAnalysis,
    RAGState,
    RetrievedChunk,
    Source,
    SubQuery,
)
from rag_agent.retrieval.judge import judge
from rag_agent.retrieval.query_analyzer import analyze_query
from rag_agent.retrieval.reranker import rerank
from rag_agent.retrieval.searcher import retrieve

logger = logging.getLogger(__name__)

_GENERATE_SYSTEM = """\
You are a knowledgeable assistant. Answer the user's question using ONLY the \
provided context passages. Be accurate, concise, and cite sources.

Citation format: [doc_id > section_path]

If the context does not contain enough information to fully answer, say so \
clearly and explain what is missing. Do not fabricate information.
"""

_DEFAULT_SCHEMA_DIR = Path(".")


# ---------------------------------------------------------------------------
# Node implementations
# ---------------------------------------------------------------------------

async def _node_query_analyzer(state: RAGState) -> dict[str, Any]:
    logger.info("Node: query_analyzer | query=%r", state["query"])
    analysis = await analyze_query(state["query"], schema_dir=_DEFAULT_SCHEMA_DIR)
    return {
        "query_analysis": analysis,
        "iteration": 0,
        "retrieved_chunks": [],
        "reranked_chunks": [],
        "doc_context": {},
        "sources": [],
        "answer": "",
        "judge_result": None,
    }


async def _node_retrieve(state: RAGState) -> dict[str, Any]:
    iteration = state.get("iteration", 0)
    judge_result: JudgeResult | None = state.get("judge_result")
    query_analysis: QueryAnalysis = state["query_analysis"]

    # On re-entry: use follow-up queries from judge, Path B only
    path_b_only = iteration > 0
    if path_b_only and judge_result and judge_result.follow_up_queries:
        follow_up_sqs = [
            SubQuery(query=q, query_type="semantic")
            for q in judge_result.follow_up_queries
        ]
        query_analysis = QueryAnalysis(
            sub_queries=follow_up_sqs,
            is_multi_hop=False,
            original_intent=query_analysis.original_intent,
        )
        logger.info(
            "Node: retrieve (re-entry, path_b_only) | %d follow-up queries",
            len(follow_up_sqs),
        )

    chunks, doc_context = await retrieve(query_analysis, path_b_only=path_b_only)

    # Merge with existing retrieved chunks (state reducer handles dedup)
    return {
        "retrieved_chunks": chunks,
        "doc_context": {**state.get("doc_context", {}), **doc_context},
    }


async def _node_rerank(state: RAGState) -> dict[str, Any]:
    chunks = state.get("retrieved_chunks", [])
    logger.info("Node: rerank | %d candidates", len(chunks))
    reranked = await rerank(state["query"], chunks)
    return {"reranked_chunks": reranked}


async def _node_judge(state: RAGState) -> dict[str, Any]:
    iteration = state.get("iteration", 0)
    logger.info("Node: judge | iteration=%d", iteration)
    result = await judge(
        query=state["query"],
        chunks=state["reranked_chunks"],
        iteration=iteration,
    )
    return {
        "judge_result": result,
        "iteration": iteration + 1,
    }


def _build_context(
    reranked_chunks: list[RetrievedChunk],
    doc_context: dict[str, str],
    token_budget: int,
) -> tuple[str, list[Source]]:
    """
    Assemble LLM context from reranked chunks + L0 doc summaries.
    Enforces token budget by dropping lowest-ranked chunks if needed.
    """
    parts: list[str] = []
    sources: list[Source] = []
    total_tokens = 0

    # Prepend L0 doc summaries (once per doc)
    seen_docs: set[str] = set()

    for chunk in reranked_chunks:
        # Attach doc summary on first appearance of a doc
        if chunk.doc_id not in seen_docs:
            doc_summary = doc_context.get(chunk.doc_id, "")
            if doc_summary:
                summary_block = f"[Document context: {chunk.doc_id}]\n{doc_summary}"
                t = count_tokens(summary_block)
                if total_tokens + t <= token_budget:
                    parts.append(summary_block)
                    total_tokens += t
            seen_docs.add(chunk.doc_id)

        chunk_text = f"[{chunk.doc_id} > {chunk.section_path}]\n{chunk.text}"
        t = count_tokens(chunk_text)
        if total_tokens + t > token_budget:
            break
        parts.append(chunk_text)
        total_tokens += t
        sources.append(
            Source(
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                section_path=chunk.section_path,
            )
        )

    return "\n\n---\n\n".join(parts), sources


async def _node_generate(state: RAGState) -> dict[str, Any]:
    logger.info("Node: generate | %d reranked chunks", len(state.get("reranked_chunks", [])))
    reranked = state.get("reranked_chunks", [])

    if not reranked:
        return {
            "answer": "I could not find relevant information to answer your question.",
            "sources": [],
        }

    context, sources = _build_context(
        reranked,
        state.get("doc_context", {}),
        CONTEXT_TOKEN_BUDGET,
    )

    llm = get_llm()
    user_content = f"Context:\n{context}\n\nQuestion: {state['query']}"
    response = await llm.ainvoke(
        [
            SystemMessage(content=_GENERATE_SYSTEM),
            HumanMessage(content=user_content),
        ]
    )
    return {
        "answer": response.content.strip(),
        "sources": sources,
    }


# ---------------------------------------------------------------------------
# Conditional routing
# ---------------------------------------------------------------------------

def _route_judge(state: RAGState) -> str:
    result: JudgeResult | None = state.get("judge_result")
    if result is None or result.sufficient:
        return "generate"
    return "retrieve"


# ---------------------------------------------------------------------------
# Graph compilation
# ---------------------------------------------------------------------------

def build_graph(schema_dir: str | Path = ".") -> Any:
    """Build and compile the RAG LangGraph."""
    global _DEFAULT_SCHEMA_DIR
    _DEFAULT_SCHEMA_DIR = Path(schema_dir)

    graph = StateGraph(RAGState)

    graph.add_node("query_analyzer", _node_query_analyzer)
    graph.add_node("retrieve", _node_retrieve)
    graph.add_node("rerank", _node_rerank)
    graph.add_node("judge", _node_judge)
    graph.add_node("generate", _node_generate)

    graph.add_edge(START, "query_analyzer")
    graph.add_edge("query_analyzer", "retrieve")
    graph.add_edge("retrieve", "rerank")
    graph.add_edge("rerank", "judge")
    graph.add_conditional_edges("judge", _route_judge, {"generate": "generate", "retrieve": "retrieve"})
    graph.add_edge("generate", END)

    return graph.compile()
