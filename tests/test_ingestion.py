"""
Integration tests for the ingestion pipeline.

These tests require:
  - Valid OPEN_ROUTER_API_KEY (for summarizer + metadata LLM calls)
  - Valid ZILLIZ_ENDPOINT + MILVUS_USER + MILVUS_PASSWORD (for indexer)
  - Valid JINA_API_KEY (for reranker)

Set SKIP_LIVE_TESTS=1 to skip tests that hit external APIs.
Run the full suite: python tests/test_ingestion.py
"""
import sys, os, warnings, json, asyncio, pathlib
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

SKIP_LIVE = os.getenv("SKIP_LIVE_TESTS", "0") == "1"
SAMPLE_DIR = pathlib.Path(__file__).parent / "sample_docs"
SCHEMA_DIR = pathlib.Path(__file__).parent / "schema_cache"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def run(coro):
    return asyncio.get_event_loop().run_until_complete(coro)


def skip_if_live(test_fn):
    """Decorator: skip test when SKIP_LIVE_TESTS=1."""
    def wrapper():
        if SKIP_LIVE:
            print(f"  SKIP (live) {test_fn.__name__}")
            return
        test_fn()
    wrapper.__name__ = test_fn.__name__
    return wrapper


# ---------------------------------------------------------------------------
# Parser + Chunker (no external APIs needed)
# ---------------------------------------------------------------------------

def test_parser_on_real_files():
    """Parse all sample docs and verify the tree is coherent."""
    from rag_agent.ingestion.parser import parse_markdown_file, iter_all_nodes, iter_leaf_sections

    for md_file in sorted(SAMPLE_DIR.glob("*.md")):
        root = parse_markdown_file(str(md_file))
        nodes = iter_all_nodes(root)
        leaves = iter_leaf_sections(root)

        assert root.level == 0, f"{md_file.name}: root level should be 0"
        assert len(nodes) >= 2, f"{md_file.name}: expected at least root + 1 section"
        assert all(isinstance(n.section_path, str) for n in nodes), "section_path must be str"
        # No duplicate section_paths
        paths = [n.section_path for n in nodes]
        assert len(paths) == len(set(paths)), f"{md_file.name}: duplicate paths: {[p for p in paths if paths.count(p) > 1]}"
        # Levels must be 0..n with root at 0
        assert nodes[0].level == 0
        assert all(1 <= n.level <= 5 for n in nodes[1:]), f"{md_file.name}: unexpected levels in non-root nodes"
        # All leaves have content
        assert all(n.content.strip() for n in leaves), f"{md_file.name}: leaf with empty content"

        print(f"  {md_file.name}: {len(nodes)} nodes, {len(leaves)} leaves OK")


def test_chunker_on_real_files():
    """Chunk all leaf sections and verify basic invariants."""
    from rag_agent.ingestion.parser import parse_markdown_file, iter_leaf_sections
    from rag_agent.ingestion.chunker import chunk_section
    import tiktoken

    enc = tiktoken.get_encoding("cl100k_base")
    MAX_TOKENS = 512

    for md_file in sorted(SAMPLE_DIR.glob("*.md")):
        root = parse_markdown_file(str(md_file))
        leaves = iter_leaf_sections(root)
        all_chunks = []
        for leaf in leaves:
            chunks = chunk_section(leaf, doc_id=md_file.stem, metadata={})
            all_chunks.extend(chunks)
            # Each chunk must stay within token limit
            for c in chunks:
                n_tok = len(enc.encode(c.text))
                assert n_tok <= MAX_TOKENS + 20, (  # +20 for heading prefix
                    f"Chunk too large: {n_tok} tokens in {leaf.section_path!r}"
                )
            # Determinism
            again = chunk_section(leaf, doc_id=md_file.stem, metadata={})
            assert [c.chunk_id for c in chunks] == [c.chunk_id for c in again], \
                f"Non-deterministic chunk IDs in {leaf.section_path!r}"

        assert len(all_chunks) >= len(leaves), "Should have at least as many chunks as leaves"
        # All chunk IDs unique within file
        ids = [c.chunk_id for c in all_chunks]
        assert len(ids) == len(set(ids)), f"{md_file.name}: duplicate chunk IDs"
        print(f"  {md_file.name}: {len(all_chunks)} chunks OK")


# ---------------------------------------------------------------------------
# Summarizer (requires OpenRouter)
# ---------------------------------------------------------------------------

@skip_if_live
def test_summarizer_section():
    """Summarize a single section and verify output length."""
    from rag_agent.ingestion.parser import parse_markdown_file, iter_all_nodes
    from rag_agent.ingestion.summarizer import summarize_node

    md_file = SAMPLE_DIR / "rag_systems.md"
    root = parse_markdown_file(str(md_file))
    nodes = iter_all_nodes(root)
    # Pick a non-root node with enough content
    target = next(n for n in nodes if n.level >= 1 and len(n.content) > 100)

    result = run(summarize_node(target))
    assert isinstance(result, str), "summarize_node must return str"
    assert len(result) > 10, "Summary too short"
    assert len(result) < 2000, "Summary too long"
    print(f"  Summarized {target.section_path!r}: {len(result)} chars OK")


# ---------------------------------------------------------------------------
# Metadata Extractor (requires OpenRouter)
# ---------------------------------------------------------------------------

@skip_if_live
def test_metadata_schema_discovery():
    """Discover schema from sample docs without crashing."""
    from rag_agent.ingestion.metadata import discover_schema, load_schema

    SCHEMA_DIR.mkdir(parents=True, exist_ok=True)
    schema_file = SCHEMA_DIR / "_metadata_schema.json"
    if schema_file.exists():
        schema_file.unlink()  # Force re-discovery

    doc_samples = [
        (SAMPLE_DIR / "llm_fundamentals.md").read_text(),
        (SAMPLE_DIR / "rag_systems.md").read_text(),
    ]
    fields = run(discover_schema(doc_samples, schema_dir=str(SCHEMA_DIR), force_rediscover=True))

    assert isinstance(fields, list), "discover_schema should return a list of field defs"
    assert len(fields) >= 1, "Should discover at least one metadata field"
    for f in fields:
        assert "name" in f and "type" in f, f"Field missing name/type: {f}"

    # Schema file is now cached
    assert schema_file.exists(), "Schema cache file not created"
    loaded = load_schema(str(SCHEMA_DIR))
    assert loaded == fields, "Loaded schema differs from discovered schema"
    print(f"  Discovered {len(fields)} metadata fields OK")


@skip_if_live
def test_metadata_extraction():
    """Extract metadata from a doc using discovered schema."""
    from rag_agent.ingestion.metadata import discover_schema, extract_metadata

    SCHEMA_DIR.mkdir(parents=True, exist_ok=True)
    doc_text = (SAMPLE_DIR / "llm_fundamentals.md").read_text()
    fields = run(discover_schema([doc_text], schema_dir=str(SCHEMA_DIR)))

    result = run(extract_metadata(doc_text, fields))
    assert isinstance(result, dict), "extract_metadata must return dict"
    print(f"  Extracted metadata: {result} OK")


# ---------------------------------------------------------------------------
# Indexer (requires Zilliz Cloud + OpenRouter + BM25 fitting)
# ---------------------------------------------------------------------------

@skip_if_live
def test_ingest_single_file():
    """Ingest one markdown file end-to-end into Milvus."""
    from rag_agent.ingestion.indexer import ingest_file

    SCHEMA_DIR.mkdir(parents=True, exist_ok=True)
    md_file = str(SAMPLE_DIR / "rag_systems.md")
    result = run(ingest_file(md_file, schema_dir=str(SCHEMA_DIR)))

    assert result is not None, "ingest_file returned None"
    print(f"  Ingested {md_file}: doc_id={result} OK")


@skip_if_live
def test_ingest_directory():
    """Ingest all sample docs into Milvus (idempotent)."""
    from rag_agent.ingestion.indexer import ingest_directory

    SCHEMA_DIR.mkdir(parents=True, exist_ok=True)
    doc_ids = run(ingest_directory(str(SAMPLE_DIR), schema_dir=str(SCHEMA_DIR)))

    assert len(doc_ids) >= 3, f"Expected at least 3 docs ingested, got {len(doc_ids)}"
    print(f"  Ingested {len(doc_ids)} docs: {doc_ids} OK")


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    tests = [
        test_parser_on_real_files,
        test_chunker_on_real_files,
        test_summarizer_section,
        test_metadata_schema_discovery,
        test_metadata_extraction,
        test_ingest_single_file,
        test_ingest_directory,
    ]
    passed = failed = skipped = 0
    for t in tests:
        name = t.__name__
        try:
            t()
            passed += 1
        except SystemExit:
            skipped += 1
        except AssertionError as e:
            print(f"  FAIL {name}: {e}")
            failed += 1
        except Exception as e:
            print(f"  ERROR {name}: {type(e).__name__}: {e}")
            import traceback; traceback.print_exc()
            failed += 1

    print(f"\n{passed} passed, {failed} failed, {skipped} skipped out of {len(tests)}")
    if failed:
        sys.exit(1)
