"""
Markdown → 3-level hierarchy parser.

Splits a markdown document on ATX headings (# through ######) into a tree of
SectionNode objects.  Correctly skips headings that appear inside fenced code
blocks so that `# comment` lines in code are not misinterpreted.

Tree levels:
  0  – document root (title = first h1 or filename, content = full raw text)
  1+ – heading levels matching the ATX # count
"""

from __future__ import annotations

import re
from pathlib import Path

from rag_agent.models import SectionNode

# Matches an ATX heading line: optional BOM/spaces, 1-6 hashes, space, text.
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)
# Fenced code block delimiter: ``` or ~~~, must be at the start of the line.
_FENCE_RE = re.compile(r"^(```+|~~~+)", re.MULTILINE)


def _strip_fence_regions(text: str) -> list[tuple[int, int]]:
    """Return list of (start, end) byte ranges that are inside fenced blocks."""
    fence_ranges: list[tuple[int, int]] = []
    open_fence: str | None = None
    open_start: int = 0
    for m in _FENCE_RE.finditer(text):
        marker = m.group(1)
        if open_fence is None:
            open_fence = marker[0] * len(marker)
            open_start = m.start()
        elif marker[0] == open_fence[0] and len(marker) >= len(open_fence):
            fence_ranges.append((open_start, m.end()))
            open_fence = None
    return fence_ranges


def _in_fence(pos: int, fence_ranges: list[tuple[int, int]]) -> bool:
    return any(start <= pos < end for start, end in fence_ranges)


def parse_markdown(text: str, doc_id: str) -> SectionNode:
    """
    Parse *text* into a SectionNode tree rooted at level 0.

    Parameters
    ----------
    text:    Full raw markdown content.
    doc_id:  Identifier for the document (used as fallback title).

    Returns
    -------
    Root SectionNode at level 0.
    """
    fence_ranges = _strip_fence_regions(text)

    # Collect all real headings with their positions.
    headings: list[tuple[int, int, str]] = []  # (start, level, title)
    for m in _HEADING_RE.finditer(text):
        if not _in_fence(m.start(), fence_ranges):
            headings.append((m.start(), len(m.group(1)), m.group(2).strip()))

    # Determine document title: first h1 or doc_id.
    # If there is exactly one h1 at the very start, use it as the root title
    # and skip it from the section tree (it IS the document, not a section).
    doc_title = doc_id
    skip_first_heading = False
    if headings and headings[0][1] == 1:
        doc_title = headings[0][2]
        # Only skip if this h1 is the sole h1 (typical "# Title" at top of file).
        h1_count = sum(1 for _, lvl, _ in headings if lvl == 1)
        skip_first_heading = h1_count == 1

    # Build flat list of (content_start, content_end, level, title).
    # Each section's content runs from just after its heading line to the start
    # of the next heading at the same level or higher.
    sections: list[tuple[int, int, int, str]] = []  # (start, end, lvl, title)
    for i, (pos, lvl, title) in enumerate(headings):
        # Skip the first h1 when it serves as the document title
        if i == 0 and skip_first_heading:
            continue
        # Find line end of this heading.
        line_end = text.find("\n", pos)
        content_start = line_end + 1 if line_end != -1 else len(text)
        # Content ends at the start of the next heading (any level).
        content_end = headings[i + 1][0] if i + 1 < len(headings) else len(text)
        sections.append((content_start, content_end, lvl, title))

    # If no headings exist (after potential skip), treat entire doc as a single section.
    if not sections:
        root = SectionNode(
            title=doc_title,
            level=0,
            content=text,
            section_path=doc_title,
        )
        return root

    # Normalize levels: the minimum heading level in sections becomes L1.
    # e.g. if doc uses h2/h3/h4, min_level=2 → h2→L1, h3→L2, h4→L3.
    min_level = min(lvl for _, _, lvl, _ in sections)
    level_offset = min_level - 1  # subtract to shift min to 1

    # Build the tree using a stack.
    root = SectionNode(
        title=doc_title,
        level=0,
        content=text,
        section_path=doc_title,
    )

    # Stack contains (node, level) pairs; root is always the base.
    stack: list[SectionNode] = [root]

    for content_start, content_end, lvl, title in sections:
        content = text[content_start:content_end].strip()
        normalized_lvl = lvl - level_offset  # L1, L2, L3, ...

        # Pop stack until we find a parent with lower level.
        while len(stack) > 1 and stack[-1].level >= normalized_lvl:
            stack.pop()

        parent = stack[-1]
        section_path = f"{parent.section_path} > {title}"

        node = SectionNode(
            title=title,
            level=normalized_lvl,
            content=content,
            section_path=section_path,
        )
        parent.children.append(node)
        stack.append(node)

    return root


def parse_markdown_file(path: str | Path) -> SectionNode:
    """Convenience wrapper that reads a file and calls :func:`parse_markdown`."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    doc_id = p.stem
    return parse_markdown(text, doc_id)


def iter_all_nodes(root: SectionNode) -> list[SectionNode]:
    """Flat list of every node in the tree (BFS order)."""
    result: list[SectionNode] = []
    queue = [root]
    while queue:
        node = queue.pop(0)
        result.append(node)
        queue.extend(node.children)
    return result


def iter_leaf_sections(root: SectionNode) -> list[SectionNode]:
    """Return level-1+ nodes that have non-empty direct content (suitable for chunking).
    
    Parent sections that contain only headings and no prose of their own are excluded;
    their children will be returned instead.
    """
    return [n for n in iter_all_nodes(root) if n.level >= 1 and n.content.strip()]
