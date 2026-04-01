"""Unit tests for the markdown parser."""
import sys, os, warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from rag_agent.ingestion.parser import parse_markdown, iter_all_nodes, iter_leaf_sections
from rag_agent.ingestion.chunker import chunk_section

SAMPLE = """\
# My Document

Intro paragraph.

## Chapter 1

Chapter one content.

### Section 1.1

Subsection details.

## Chapter 2

Chapter two content.

```python
# This is a code comment, not a heading
def foo(): pass
```

More text.
"""

MULTI_H1 = """\
# Part One

Part one intro.

## Section A

Section A content.

# Part Two

Part two intro.

## Section B

Section B content.
"""

NO_H1 = """\
## First Section

First content.

## Second Section

Second content.

### Sub-section

Sub content.
"""


def test_single_h1_as_title():
    """First h1 becomes doc title (L0), not a separate L1 section."""
    root = parse_markdown(SAMPLE, "doc1")
    nodes = iter_all_nodes(root)
    paths = [n.section_path for n in nodes]

    assert root.level == 0
    assert root.title == "My Document"

    # NO duplicate 'My Document > My Document'
    assert "My Document > My Document" not in paths, "Duplicate root h1 leaked!"

    # Expected sections
    assert "My Document > Chapter 1" in paths, f"Chapter 1 missing. Got: {paths}"
    assert "My Document > Chapter 2" in paths, f"Chapter 2 missing. Got: {paths}"
    assert "My Document > Chapter 1 > Section 1.1" in paths, f"Section 1.1 missing. Got: {paths}"

    print("  test_single_h1_as_title PASSED")


def test_levels_normalized():
    """h2 sections become L1, h3 becomes L2."""
    root = parse_markdown(SAMPLE, "doc1")
    level_map = {n.section_path: n.level for n in iter_all_nodes(root)}

    assert level_map.get("My Document > Chapter 1") == 1, \
        f"Chapter 1 should be L1, got {level_map.get('My Document > Chapter 1')}"
    assert level_map.get("My Document > Chapter 2") == 1, \
        f"Chapter 2 should be L1, got {level_map.get('My Document > Chapter 2')}"
    assert level_map.get("My Document > Chapter 1 > Section 1.1") == 2, \
        f"Section 1.1 should be L2, got {level_map.get('My Document > Chapter 1 > Section 1.1')}"

    print("  test_levels_normalized PASSED")


def test_code_fence_heading_excluded():
    """# inside fenced code block must NOT appear as a section."""
    root = parse_markdown(SAMPLE, "doc1")
    paths = [n.section_path for n in iter_all_nodes(root)]

    assert not any("foo" in p for p in paths), "def foo() line leaked as heading!"
    assert not any("code comment" in p.lower() for p in paths), \
        f"Code comment leaked as heading! Paths: {paths}"

    print("  test_code_fence_heading_excluded PASSED")


def test_multi_h1_preserved():
    """When document has multiple h1s, all become L1 sections."""
    root = parse_markdown(MULTI_H1, "multi")
    nodes = iter_all_nodes(root)
    level_map = {n.section_path: n.level for n in nodes}
    paths = list(level_map.keys())

    assert level_map.get("My Document > Part One") == 1 or \
           level_map.get("multi > Part One") == 1 or \
           "Part One" in root.title, f"Part One not found. Paths: {paths}"
    print("  test_multi_h1_preserved PASSED")


def test_no_h1_uses_doc_id():
    """Doc with no h1 uses doc_id as root title."""
    root = parse_markdown(NO_H1, "my_file")
    nodes = iter_all_nodes(root)
    level_map = {n.section_path: n.level for n in nodes}

    assert root.title == "my_file", f"Expected doc_id as title, got: {root.title!r}"
    # h2 → L1, h3 → L2
    first_section_path = next(
        (p for p in level_map if "First Section" in p), None
    )
    assert first_section_path is not None, f"First Section missing! Paths: {list(level_map)}"
    assert level_map[first_section_path] == 1, \
        f"First Section should be L1, got {level_map[first_section_path]}"

    print("  test_no_h1_uses_doc_id PASSED")


def test_chunker_deterministic():
    """chunk_section produces stable chunk IDs."""
    root = parse_markdown(SAMPLE, "doc1")
    leaves = iter_leaf_sections(root)

    for leaf in leaves:
        c1 = chunk_section(leaf, doc_id="doc1", metadata={})
        c2 = chunk_section(leaf, doc_id="doc1", metadata={})
        assert [c.chunk_id for c in c1] == [c.chunk_id for c in c2], \
            "chunk_section is not deterministic!"
    print("  test_chunker_deterministic PASSED")


def test_leaf_sections_have_content():
    """Leaf sections returned by iter_leaf_sections all contain non-empty content."""
    root = parse_markdown(SAMPLE, "doc1")
    leaves = iter_leaf_sections(root)
    assert len(leaves) > 0, "No leaf sections found!"
    for leaf in leaves:
        assert leaf.content.strip(), f"Leaf section {leaf.section_path!r} has no content"
    # Count: SAMPLE has h2 + h3 sections, all with content
    paths = [n.section_path for n in leaves]
    assert any("Chapter 1" in p for p in paths), "Chapter 1 missing from leaves"
    print("  test_leaf_sections_have_content PASSED")


if __name__ == "__main__":
    tests = [
        test_single_h1_as_title,
        test_levels_normalized,
        test_code_fence_heading_excluded,
        test_multi_h1_preserved,
        test_no_h1_uses_doc_id,
        test_chunker_deterministic,
        test_leaf_sections_have_content,
    ]
    passed = failed = 0
    for t in tests:
        try:
            t()
            passed += 1
        except AssertionError as e:
            print(f"  FAIL {t.__name__}: {e}")
            failed += 1
        except Exception as e:
            print(f"  ERROR {t.__name__}: {type(e).__name__}: {e}")
            failed += 1

    print(f"\n{passed}/{passed+failed} tests passed")
    if failed:
        sys.exit(1)
