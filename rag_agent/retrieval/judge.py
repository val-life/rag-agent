"""
LLM-as-Judge node.

Evaluates whether the reranked chunks contain sufficient information to fully
answer the user's question.  Returns a structured JudgeResult.

Routing:
  sufficient=True  OR  iteration >= MAX_JUDGE_ITERATIONS  → generate
  sufficient=False AND iteration  <  MAX_JUDGE_ITERATIONS → retry retrieval
"""

from __future__ import annotations

import json
import logging

from langchain_core.messages import HumanMessage, SystemMessage

from rag_agent.config import MAX_JUDGE_ITERATIONS, get_llm
from rag_agent.models import JudgeResult, RetrievedChunk

logger = logging.getLogger(__name__)

_SYSTEM = """\
You are a retrieval quality judge for a RAG system.

Given the user's question and a set of retrieved passages, decide whether \
the passages contain sufficient information to provide a complete and accurate \
answer.

Return valid JSON (no markdown fences):
{{
  "sufficient": true | false,
  "missing_info": "<description of what is missing, or null if sufficient>",
  "follow_up_queries": ["<query 1>", "<query 2>"] | null
}}

Rules:
- "sufficient" is true only if the question can be FULLY answered from the passages.
- Partial answers → sufficient=false.
- If sufficient=false, write 1-2 targeted search queries in follow_up_queries \
  to find the missing information. Make them specific and different from the \
  original question.
- Do NOT hallucinate information that is not in the passages.
"""

_MAX_PASSAGE_CHARS = 6000  # Limit context sent to judge to save tokens


def _format_passages(chunks: list[RetrievedChunk]) -> str:
    parts = []
    total = 0
    for i, c in enumerate(chunks, 1):
        snippet = f"[{i}] ({c.section_path})\n{c.text}"
        if total + len(snippet) > _MAX_PASSAGE_CHARS:
            break
        parts.append(snippet)
        total += len(snippet)
    return "\n\n".join(parts)


async def judge(
    query: str,
    chunks: list[RetrievedChunk],
    iteration: int,
) -> JudgeResult:
    """
    Assess whether *chunks* are sufficient to answer *query*.

    Always returns a JudgeResult.  If iteration >= MAX_JUDGE_ITERATIONS,
    returns sufficient=True to prevent infinite loops.
    """
    if iteration >= MAX_JUDGE_ITERATIONS:
        logger.info("Max judge iterations reached; forcing proceed-to-generate.")
        return JudgeResult(sufficient=True)

    if not chunks:
        return JudgeResult(
            sufficient=False,
            missing_info="No passages were retrieved.",
            follow_up_queries=[query],
        )

    passages = _format_passages(chunks)
    user_content = f"Question: {query}\n\nPassages:\n{passages}"

    llm = get_llm()
    response = await llm.ainvoke(
        [
            SystemMessage(content=_SYSTEM),
            HumanMessage(content=user_content),
        ]
    )

    try:
        raw = json.loads(response.content)
        return JudgeResult(
            sufficient=raw.get("sufficient", False),
            missing_info=raw.get("missing_info"),
            follow_up_queries=raw.get("follow_up_queries"),
        )
    except (json.JSONDecodeError, KeyError) as exc:
        logger.warning("Judge parse failed (%s); defaulting to sufficient=True.", exc)
        return JudgeResult(sufficient=True)
