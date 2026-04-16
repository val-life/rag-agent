"""
Query Analyzer node.

Given the user's query and the discovered metadata schema, the LLM produces a
QueryAnalysis with:
  - Decomposed sub-queries for multi-hop questions.
  - 2-3 semantic rephrasings + 1 keyword query per sub-question.
  - Metadata filters mapped to known schema fields.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage

from rag_agent.cache import LRUCache, normalize_cache_text
from rag_agent.config import (
    MULTI_HOP_QUERY_SUBQUERY_LIMIT,
    QUERY_ANALYSIS_CACHE_SIZE,
    SIMPLE_QUERY_SUBQUERY_LIMIT,
    get_llm,
)
from rag_agent.ingestion.metadata import load_schema
from rag_agent.models import QueryAnalysis, SubQuery

logger = logging.getLogger(__name__)

_QUERY_ANALYSIS_CACHE = LRUCache[QueryAnalysis](QUERY_ANALYSIS_CACHE_SIZE)
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_MULTI_HOP_HINT_RE = re.compile(
    r"\b(after|before|during|following|preceding|where|whose|which|while|when)\b",
    re.IGNORECASE,
)
_STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "did",
    "do",
    "does",
    "for",
    "from",
    "how",
    "in",
    "is",
    "of",
    "on",
    "or",
    "that",
    "the",
    "to",
    "was",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
}

_SYSTEM = """\
You are a search query expert for a retrieval-augmented generation system.

Your job: analyze the user's question and produce a structured set of search \
queries that maximize retrieval recall.

Optimize for production latency as well as recall.

Instructions:
1. DECOMPOSE: If the question requires multiple independent facts (multi-hop), \
break it into independent sub-questions. Each sub-question should be answerable \
on its own.

2. EXPAND: For each sub-question, generate:
    - For simple or single-hop questions: exactly 1 semantic query and 1 keyword query.
    - For clearly multi-hop questions: 2-4 total semantic queries across the needed hops,
      plus at most 1 keyword-focused query.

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
- Default to 1-3 total sub_queries.
- Use 4-5 total sub_queries only when the question is clearly multi-hop.
- Never exceed 5 total sub_queries.
- keyword queries should be terse (5-10 words max).
- metadata_filter values must be scalar (string, int, float) or null.
- Do NOT wrap JSON in markdown code fences.
"""


def _schema_cache_key(query: str, schema_str: str) -> str:
    schema_digest = hashlib.sha256(schema_str.encode("utf-8")).hexdigest()
    query_key = normalize_cache_text(query).lower()
    return f"{schema_digest}:{query_key}"


def _looks_multi_hop(query: str) -> bool:
    normalized = normalize_cache_text(query)
    if _MULTI_HOP_HINT_RE.search(normalized):
        return True
    lowered = normalized.lower()
    return lowered.count(" and ") >= 1 and lowered.count("?") <= 1 and len(lowered.split()) >= 10


def _keyword_query(query: str) -> str:
    tokens = [
        token
        for token in _TOKEN_RE.findall(query.lower())
        if token not in _STOP_WORDS and len(token) > 2
    ]
    deduped = list(dict.fromkeys(tokens))[:8]
    return " ".join(deduped)


def _sub_query_identity(sub_query: SubQuery) -> str:
    metadata = json.dumps(sub_query.metadata_filter or {}, sort_keys=True, separators=(",", ":"))
    normalized_query = normalize_cache_text(sub_query.query).lower()
    return f"{sub_query.query_type}:{normalized_query}:{metadata}"


def _dedupe_sub_queries(sub_queries: list[SubQuery]) -> list[SubQuery]:
    deduped: list[SubQuery] = []
    seen: set[str] = set()
    for sub_query in sub_queries:
        if not normalize_cache_text(sub_query.query):
            continue
        key = _sub_query_identity(sub_query)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(sub_query)
    return deduped


def _fallback_analysis(query: str, *, is_multi_hop: bool | None = None) -> QueryAnalysis:
    keyword_query = _keyword_query(query)
    sub_queries = [SubQuery(query=query, query_type="semantic")]
    if keyword_query and normalize_cache_text(keyword_query).lower() != normalize_cache_text(query).lower():
        sub_queries.append(SubQuery(query=keyword_query, query_type="keyword"))

    return QueryAnalysis(
        sub_queries=sub_queries,
        is_multi_hop=_looks_multi_hop(query) if is_multi_hop is None else is_multi_hop,
        original_intent=query,
    )


def _select_simple_queries(query: str, candidates: list[SubQuery]) -> list[SubQuery]:
    selected = [SubQuery(query=query, query_type="semantic")]
    seen = {_sub_query_identity(selected[0])}

    keyword_query = next((sq for sq in candidates if sq.query_type == "keyword"), None)
    if keyword_query is None:
        fallback_keyword = _keyword_query(query)
        if fallback_keyword:
            keyword_query = SubQuery(query=fallback_keyword, query_type="keyword")

    if keyword_query is not None:
        key = _sub_query_identity(keyword_query)
        if key not in seen:
            selected.append(keyword_query)
            seen.add(key)

    for sub_query in candidates:
        key = _sub_query_identity(sub_query)
        if key in seen:
            continue
        selected.append(sub_query)
        seen.add(key)
        if len(selected) >= SIMPLE_QUERY_SUBQUERY_LIMIT:
            break

    return selected[:SIMPLE_QUERY_SUBQUERY_LIMIT]


def _select_multi_hop_queries(query: str, candidates: list[SubQuery]) -> list[SubQuery]:
    selected: list[SubQuery] = []
    seen: set[str] = set()
    first_keyword: SubQuery | None = None

    for sub_query in candidates:
        if sub_query.query_type == "keyword" and first_keyword is None:
            first_keyword = sub_query
            continue

        key = _sub_query_identity(sub_query)
        if key in seen:
            continue
        selected.append(sub_query)
        seen.add(key)
        if len(selected) >= MULTI_HOP_QUERY_SUBQUERY_LIMIT:
            break

    if first_keyword is not None and len(selected) < MULTI_HOP_QUERY_SUBQUERY_LIMIT:
        key = _sub_query_identity(first_keyword)
        if key not in seen:
            selected.append(first_keyword)
            seen.add(key)

    if not selected:
        return _fallback_analysis(query, is_multi_hop=True).sub_queries

    return selected[:MULTI_HOP_QUERY_SUBQUERY_LIMIT]


def _finalize_analysis(query: str, raw: dict[str, object]) -> QueryAnalysis:
    raw_sub_queries = [SubQuery(**sq) for sq in raw.get("sub_queries", [])]
    deduped = _dedupe_sub_queries(raw_sub_queries)
    is_multi_hop = bool(raw.get("is_multi_hop", False)) or _looks_multi_hop(query)

    if not deduped:
        return _fallback_analysis(query, is_multi_hop=is_multi_hop)

    selected = (
        _select_multi_hop_queries(query, deduped)
        if is_multi_hop
        else _select_simple_queries(query, deduped)
    )

    return QueryAnalysis(
        sub_queries=selected,
        is_multi_hop=is_multi_hop,
        original_intent=str(raw.get("original_intent", query) or query),
    )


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
    schema_str = _schema_summary(schema_dir)
    cache_key = _schema_cache_key(query, schema_str)
    cached = _QUERY_ANALYSIS_CACHE.get(cache_key)
    if cached is not None:
        return cached.model_copy(deep=True)

    llm = get_llm()

    response = await llm.ainvoke(
        [
            SystemMessage(content=_SYSTEM.format(schema_fields=schema_str)),
            HumanMessage(content=query),
        ]
    )

    try:
        raw = json.loads(response.content)
        analysis = _finalize_analysis(query, raw)
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        logger.warning("QueryAnalysis parse failed (%s); falling back to single query.", exc)
        analysis = _fallback_analysis(query)

    _QUERY_ANALYSIS_CACHE.set(cache_key, analysis.model_copy(deep=True))
    return analysis
