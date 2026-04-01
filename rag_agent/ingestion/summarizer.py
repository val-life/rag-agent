"""
LLM-based summarizer for document hierarchy nodes.

  L0 (doc root) → 3-5 sentence executive summary of the whole document.
  L1+ (sections) → 2-3 sentence paragraph summary.

If a section's content is shorter than MIN_SECTION_TOKENS_FOR_SUMMARY tokens,
the content is used verbatim as the summary to avoid unnecessary LLM calls.
"""

from __future__ import annotations

import asyncio
import logging

from langchain_core.messages import HumanMessage, SystemMessage

from rag_agent.config import MIN_SECTION_TOKENS_FOR_SUMMARY, get_llm
from rag_agent.ingestion.chunker import count_tokens
from rag_agent.models import SectionNode

logger = logging.getLogger(__name__)

_DOC_SUMMARY_SYSTEM = """\
You are a technical writer. Write a concise executive summary (3-5 sentences) \
of the document below. Capture the main topic, key findings or arguments, and \
any notable conclusions. Be factual and neutral.
"""

_SECTION_SUMMARY_SYSTEM = """\
You are a technical writer. Write a concise summary (2-3 sentences) of the \
section below. Focus on what this section covers and its key points. \
Be factual and neutral.
"""


async def _summarize_text(text: str, system_prompt: str, max_input_chars: int = 4000) -> str:
    llm = get_llm()
    excerpt = text[:max_input_chars]
    response = await llm.ainvoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=excerpt),
        ]
    )
    return response.content.strip()


async def summarize_node(node: SectionNode) -> str:
    """Return a summary string for a single SectionNode."""
    if not node.content.strip():
        return node.title

    token_count = count_tokens(node.content)
    if token_count < MIN_SECTION_TOKENS_FOR_SUMMARY:
        return node.content.strip()

    system = _DOC_SUMMARY_SYSTEM if node.level == 0 else _SECTION_SUMMARY_SYSTEM
    return await _summarize_text(node.content, system)


async def summarize_all_nodes(
    nodes: list[SectionNode],
    concurrency: int = 5,
) -> dict[str, str]:
    """
    Summarize a list of SectionNodes concurrently.

    Returns
    -------
    dict mapping section_path → summary string.
    """
    semaphore = asyncio.Semaphore(concurrency)

    async def _bounded(node: SectionNode) -> tuple[str, str]:
        async with semaphore:
            summary = await summarize_node(node)
            logger.debug("Summarized: %s (%d chars)", node.section_path, len(summary))
            return node.section_path, summary

    results = await asyncio.gather(*[_bounded(n) for n in nodes])
    return dict(results)
