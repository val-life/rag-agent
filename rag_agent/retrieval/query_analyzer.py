"""
Query Analyzer node.

Given the user's query and the discovered metadata schema, the LLM produces a
QueryAnalysis with:
  - Decomposed sub-queries for multi-hop questions.
  - 2-3 semantic rephrasings + 1 keyword query per sub-question.
  - Metadata filters mapped to known schema fields.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage

from rag_agent.config import get_llm
from rag_agent.ingestion.metadata import load_schema
from rag_agent.models import QueryAnalysis, SubQuery

logger = logging.getLogger(__name__)

_SYSTEM = """\
You are a search query expert for a retrieval-augmented generation system.

Your job: analyze the user's question and produce a structured set of search \
queries that maximize retrieval recall.

Instructions:
1. DECOMPOSE: If the question requires multiple independent facts (multi-hop), \
break it into independent sub-questions. Each sub-question should be answerable \
on its own.

2. EXPAND: For each sub-question, generate:
   - 2-3 semantic rephrasings (vary vocabulary, perspective).
   - 1 keyword-focused query (important terms only, no filler words).

3. METADATA FILTERS: If the question implies constraints (year, author, category, \
etc.) AND those fields exist in the available schema below, extract a metadata \
filter dict. Only use fields from the schema.

Available metadata schema fields:
{schema_fields}

Return valid JSON matching this exact structure:
{{
  "sub_queries": [
    {{
      "query": "<query text>",
      "query_type": "semantic" | "keyword",
      "metadata_filter": {{"field": "value"}} | null
    }}
  ],
  "is_multi_hop": true | false,
  "original_intent": "<one-sentence description of what the user wants>"
}}

Rules:
- Total sub_queries should be 3-8 (avoid explosion).
- keyword queries should be terse (5-10 words max).
- metadata_filter values must be scalar (string, int, float) or null.
- Do NOT wrap JSON in markdown code fences.
"""


def _schema_summary(schema_dir: str | Path) -> str:
    fields = load_schema(schema_dir)
    if not fields:
        return "(none — no metadata schema discovered yet)"
    lines = [f"  - {f.name} ({f.type}): {f.description}" for f in fields]
    return "\n".join(lines)


async def analyze_query(
    query: str,
    schema_dir: str | Path = ".",
) -> QueryAnalysis:
    """Run query analysis and return a QueryAnalysis."""
    llm = get_llm()
    schema_str = _schema_summary(schema_dir)

    response = await llm.ainvoke(
        [
            SystemMessage(content=_SYSTEM.format(schema_fields=schema_str)),
            HumanMessage(content=query),
        ]
    )

    try:
        raw = json.loads(response.content)
        sub_queries = [SubQuery(**sq) for sq in raw.get("sub_queries", [])]
        return QueryAnalysis(
            sub_queries=sub_queries,
            is_multi_hop=raw.get("is_multi_hop", False),
            original_intent=raw.get("original_intent", query),
        )
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        logger.warning("QueryAnalysis parse failed (%s); falling back to single query.", exc)
        # Graceful fallback: treat as a single semantic query
        return QueryAnalysis(
            sub_queries=[SubQuery(query=query, query_type="semantic")],
            is_multi_hop=False,
            original_intent=query,
        )
