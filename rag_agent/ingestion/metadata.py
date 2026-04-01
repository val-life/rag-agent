"""
Schema-agnostic metadata extractor.

Two-phase approach:
  1. Discovery  – send a sample of documents to the LLM; it returns a JSON
                  schema describing what metadata fields are present.
  2. Extraction – for each document, LLM fills in values for those fields.

The discovered schema is persisted as ``_metadata_schema.json`` inside the
provided ``schema_dir`` so it can be reloaded on subsequent runs and shared
with the query analyzer for filter mapping.
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, create_model

from rag_agent.config import get_llm

logger = logging.getLogger(__name__)

_DISCOVERY_SYSTEM = """\
You are a metadata analyst. Analyze the provided document excerpts and identify \
all metadata fields that are present or strongly implied (e.g. date, author, \
category, tags, version, source, language, topic, year).

Return a JSON object with a single key "fields" containing an array of objects:
{
  "fields": [
    {"name": "year", "type": "integer", "description": "Publication year"},
    {"name": "author", "type": "string", "description": "Author name(s)"},
    ...
  ]
}

Rules:
- Only include fields you actually see evidence for in the texts.
- Use snake_case for field names.
- Types must be one of: string, integer, float, boolean, list_of_string.
- Do not invent fields that are not evidenced.
"""

_EXTRACTION_SYSTEM = """\
You are a metadata extractor. Extract metadata from the provided document \
according to the schema below.

Schema:
{schema}

Return a JSON object with the field values. Use null for any field not found. \
For list_of_string fields, return a JSON array. Do not add fields outside the schema.
"""


class _FieldDef(BaseModel):
    name: str
    type: str
    description: str


class _SchemaResponse(BaseModel):
    fields: list[_FieldDef]


def _build_pydantic_model(fields: list[_FieldDef]) -> type[BaseModel]:
    _type_map = {
        "string": (str | None, None),
        "integer": (int | None, None),
        "float": (float | None, None),
        "boolean": (bool | None, None),
        "list_of_string": (list[str] | None, None),
    }
    field_definitions: dict[str, Any] = {}
    for f in fields:
        field_definitions[f.name] = _type_map.get(f.type, (str | None, None))

    return create_model("DocumentMetadata", **field_definitions)  # type: ignore[call-overload]


def _schema_to_str(fields: list[_FieldDef]) -> str:
    return json.dumps([f.model_dump() for f in fields], indent=2)


async def discover_schema(
    doc_samples: list[str],
    schema_dir: str | Path,
    force_rediscover: bool = False,
) -> list[_FieldDef]:
    """
    Run the discovery phase on *doc_samples* (list of raw document texts).

    If ``_metadata_schema.json`` already exists in *schema_dir* and
    *force_rediscover* is False, the cached schema is returned immediately.
    """
    schema_path = Path(schema_dir) / "_metadata_schema.json"
    schema_path.parent.mkdir(parents=True, exist_ok=True)

    if schema_path.exists() and not force_rediscover:
        logger.info("Loading cached metadata schema from %s", schema_path)
        raw = json.loads(schema_path.read_text(encoding="utf-8"))
        return [_FieldDef(**f) for f in raw["fields"]]

    llm = get_llm()
    # Use at most 3 samples, truncated to ~2000 chars each to save tokens.
    samples = [s[:2000] for s in doc_samples[:3]]
    combined = "\n\n---DOCUMENT SEPARATOR---\n\n".join(samples)

    response = await llm.ainvoke(
        [
            SystemMessage(content=_DISCOVERY_SYSTEM),
            HumanMessage(content=combined),
        ]
    )

    try:
        parsed = json.loads(response.content)
        fields = [_FieldDef(**f) for f in parsed.get("fields", [])]
    except (json.JSONDecodeError, KeyError) as exc:
        logger.warning("Schema discovery parse failed (%s); using empty schema.", exc)
        fields = []

    schema_path.write_text(
        json.dumps({"fields": [f.model_dump() for f in fields]}, indent=2),
        encoding="utf-8",
    )
    logger.info("Discovered %d metadata fields, saved to %s", len(fields), schema_path)
    return fields


async def extract_metadata(
    doc_text: str,
    fields: list[_FieldDef],
) -> dict[str, Any]:
    """Extract metadata values for *doc_text* according to *fields*."""
    if not fields:
        return {}

    llm = get_llm()
    schema_str = _schema_to_str(fields)
    # Truncate to ~3000 chars to keep prompt size reasonable.
    excerpt = doc_text[:3000]

    response = await llm.ainvoke(
        [
            SystemMessage(content=_EXTRACTION_SYSTEM.format(schema=schema_str)),
            HumanMessage(content=excerpt),
        ]
    )

    try:
        return json.loads(response.content)
    except json.JSONDecodeError:
        logger.warning("Metadata extraction parse failed for excerpt; returning empty.")
        return {}


async def extract_metadata_batch(
    doc_texts: list[str],
    fields: list[_FieldDef],
    concurrency: int = 5,
) -> list[dict[str, Any]]:
    """Extract metadata for multiple documents with bounded concurrency."""
    semaphore = asyncio.Semaphore(concurrency)

    async def _extract(text: str) -> dict[str, Any]:
        async with semaphore:
            return await extract_metadata(text, fields)

    return await asyncio.gather(*[_extract(t) for t in doc_texts])


def load_schema(schema_dir: str | Path) -> list[_FieldDef]:
    """Load a previously discovered schema from disk. Returns [] if not found."""
    schema_path = Path(schema_dir) / "_metadata_schema.json"
    if not schema_path.exists():
        return []
    raw = json.loads(schema_path.read_text(encoding="utf-8"))
    return [_FieldDef(**f) for f in raw.get("fields", [])]
