"""
Split section content into overlapping token-bounded chunks.

Strategy
--------
- Use tiktoken (cl100k_base) for accurate token counting.
- If a section's content fits within CHUNK_SIZE_TOKENS → single chunk (no split).
- Otherwise split with CHUNK_OVERLAP_TOKENS token overlap between successive chunks.
- chunk_id is deterministic: SHA-256 of (doc_id + section_path + chunk_index).
"""

from __future__ import annotations

import hashlib

import tiktoken

from rag_agent.config import CHUNK_OVERLAP_TOKENS, CHUNK_SIZE_TOKENS
from rag_agent.models import Chunk, SectionNode

_TOKENIZER = tiktoken.get_encoding("cl100k_base")


def _chunk_id(doc_id: str, section_path: str, index: int) -> str:
    raw = f"{doc_id}||{section_path}||{index}"
    return hashlib.sha256(raw.encode()).hexdigest()[:32]


def _split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split *text* into chunks of at most *chunk_size* tokens with *overlap*."""
    tokens = _TOKENIZER.encode(text)
    if len(tokens) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunk_tokens = tokens[start:end]
        chunks.append(_TOKENIZER.decode(chunk_tokens))
        if end == len(tokens):
            break
        start += chunk_size - overlap

    return chunks


def chunk_section(
    node: SectionNode,
    doc_id: str,
    metadata: dict,
    chunk_size: int = CHUNK_SIZE_TOKENS,
    overlap: int = CHUNK_OVERLAP_TOKENS,
) -> list[Chunk]:
    """
    Produce Chunk objects from a single SectionNode.

    Parameters
    ----------
    node:       The section to chunk (level >= 1).
    doc_id:     Parent document identifier.
    metadata:   Extracted doc/section metadata to attach to every chunk.
    """
    if not node.content.strip():
        return []

    texts = _split_text(node.content, chunk_size, overlap)
    return [
        Chunk(
            chunk_id=_chunk_id(doc_id, node.section_path, i),
            doc_id=doc_id,
            section_path=node.section_path,
            text=text,
            metadata=metadata,
            chunk_index=i,
        )
        for i, text in enumerate(texts)
    ]


def count_tokens(text: str) -> int:
    return len(_TOKENIZER.encode(text))
