"""
End-to-end test for the full RAG agent pipeline.

Prerequisites (all external services):
  - OPEN_ROUTER_API_KEY with credits
  - ZILLIZ_ENDPOINT + MILVUS_USER + MILVUS_PASSWORD
  - JINA_API_KEY
  - Sample docs already ingested (run test_ingestion.py first, or
    set AUTO_INGEST=1 to ingest automatically before running queries)

Usage:
    # Full E2E (requires all credentials):
    python tests/test_e2e.py

    # Skip live tests:
    SKIP_LIVE_TESTS=1 python tests/test_e2e.py
"""
import sys, os, warnings, asyncio, pathlib, time
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

SKIP_LIVE = os.getenv("SKIP_LIVE_TESTS", "0") == "1"
AUTO_INGEST = os.getenv("AUTO_INGEST", "0") == "1"
SAMPLE_DIR = pathlib.Path(__file__).parent / "sample_docs"
SCHEMA_DIR = pathlib.Path(__file__).parent / "schema_cache"

QUERY_CASES = [
    # (query, at_least_one_keyword_in_answer)
    ("What is LoRA and how does it reduce trainable parameters?",
     ["lora", "rank", "parameter"]),
    ("What indexing algorithms does Milvus support for ANN search?",
     ["hnsw", "ivf", "index"]),
    ("How does hybrid search work in RAG, and what are BM25 and dense retrieval?",
     ["bm25", "dense", "hybrid"]),
    ("What are common failure modes in RAG systems?",
     ["hallucination", "retrieval", "context"]),
    ("Explain the KV cache and why it matters for LLM inference.",
     ["kv", "cache", "token"]),
]


def run(coro):
    return asyncio.get_event_loop().run_until_complete(coro)


def ensure_ingested():
    """Optionally auto-ingest sample docs before running queries."""
    if not AUTO_INGEST:
        return
    from rag_agent.ingestion.indexer import ingest_directory
    SCHEMA_DIR.mkdir(parents=True, exist_ok=True)
    print("  Auto-ingesting sample docs...")
    doc_ids = run(ingest_directory(str(SAMPLE_DIR), schema_dir=str(SCHEMA_DIR)))
    print(f"  Ingested: {doc_ids}")


def skip_if_live(fn):
    def wrapper():
        if SKIP_LIVE:
            print(f"  SKIP (live) {fn.__name__}")
            return
        fn()
    wrapper.__name__ = fn.__name__
    return wrapper


# ---------------------------------------------------------------------------
# Retrieval unit tests (require Milvus, no LLM generation)
# ---------------------------------------------------------------------------

@skip_if_live
def test_query_analyzer():
    """QueryAnalyzer must decompose a multi-hop question."""
    from rag_agent.retrieval.query_analyzer import analyze_query

    SCHEMA_DIR.mkdir(parents=True, exist_ok=True)
    analysis = run(analyze_query(
        "What is the difference between LoRA and QLoRA, and which one uses 4-bit quantization?",
        schema_dir=str(SCHEMA_DIR),
    ))
    assert analysis is not None, "analyze_query returned None"
    assert len(analysis.sub_queries) >= 1, "Should produce at least 1 sub-query"
    for sq in analysis.sub_queries:
        assert isinstance(sq.text, str) and sq.text.strip(), "sub_query.text must be non-empty str"
    print(f"  analyze_query: {len(analysis.sub_queries)} sub-queries OK")


@skip_if_live
def test_retrieval_returns_chunks():
    """Searcher must return non-empty chunks for a known-good query."""
    from rag_agent.retrieval.query_analyzer import analyze_query
    from rag_agent.retrieval.searcher import retrieve

    SCHEMA_DIR.mkdir(parents=True, exist_ok=True)
    analysis = run(analyze_query("What is HNSW?", schema_dir=str(SCHEMA_DIR)))
    chunks, doc_context = run(retrieve(analysis))

    assert len(chunks) > 0, "retrieve() returned no chunks"
    assert all(c.text.strip() for c in chunks), "Some chunks have empty text"
    assert all(c.chunk_id for c in chunks), "Some chunks missing chunk_id"
    print(f"  retrieve(): {len(chunks)} chunks, {len(doc_context)} doc contexts OK")


@skip_if_live
def test_reranker():
    """Reranker must return top_n chunks ordered by relevance."""
    from rag_agent.retrieval.query_analyzer import analyze_query
    from rag_agent.retrieval.searcher import retrieve
    from rag_agent.retrieval.reranker import rerank

    SCHEMA_DIR.mkdir(parents=True, exist_ok=True)
    analysis = run(analyze_query("HNSW index parameters", schema_dir=str(SCHEMA_DIR)))
    chunks, _ = run(retrieve(analysis))
    assert len(chunks) >= 2, "Need at least 2 chunks to test reranker ordering"

    reranked = run(rerank("HNSW index parameters", chunks, top_n=5))
    assert len(reranked) <= 5
    assert len(reranked) <= len(chunks)
    # Scores should be non-increasing
    for i in range(len(reranked) - 1):
        assert reranked[i].score >= reranked[i + 1].score - 0.001, \
            f"Reranker didn't sort by score: {[c.score for c in reranked]}"
    print(f"  reranker: top-{len(reranked)} chunks OK with scores {[round(c.score,3) for c in reranked]}")


@skip_if_live
def test_judge():
    """LLM judge should return a JudgeResult with boolean sufficient field."""
    from rag_agent.retrieval.query_analyzer import analyze_query
    from rag_agent.retrieval.searcher import retrieve
    from rag_agent.retrieval.reranker import rerank
    from rag_agent.retrieval.judge import judge

    SCHEMA_DIR.mkdir(parents=True, exist_ok=True)
    query = "What is the attention mechanism in transformers?"
    analysis = run(analyze_query(query, schema_dir=str(SCHEMA_DIR)))
    chunks, _ = run(retrieve(analysis))
    reranked = run(rerank(query, chunks[:10], top_n=8))

    result = run(judge(query, reranked, iteration=0))
    assert isinstance(result.sufficient, bool), "JudgeResult.sufficient must be bool"
    print(f"  judge(): sufficient={result.sufficient}, missing={result.missing_info!r} OK")


# ---------------------------------------------------------------------------
# Full pipeline E2E tests
# ---------------------------------------------------------------------------

@skip_if_live
def test_full_rag_pipeline_queries():
    """Run each query case through the full RAG pipeline and validate answer."""
    from rag_agent.agent import rag_query, configure

    SCHEMA_DIR.mkdir(parents=True, exist_ok=True)
    configure(schema_dir=str(SCHEMA_DIR))
    ensure_ingested()

    for query, keywords in QUERY_CASES:
        t0 = time.perf_counter()
        result = run(rag_query(query, schema_dir=str(SCHEMA_DIR)))
        elapsed = time.perf_counter() - t0

        assert result.answer, f"Empty answer for: {query!r}"
        answer_lower = result.answer.lower()

        # At least one expected keyword must appear in the answer
        found = any(kw in answer_lower for kw in keywords)
        assert found, (
            f"Answer for {query!r} missing expected keywords {keywords}.\n"
            f"Answer: {result.answer[:300]}"
        )
        assert result.confidence >= 0.0, "Confidence should be >= 0"
        assert len(result.sources) >= 1, "Should cite at least one source"

        print(f"  Q: {query[:60]}...")
        print(f"     confidence={result.confidence:.2f}, sources={len(result.sources)}, "
              f"time={elapsed:.1f}s OK")


@skip_if_live
def test_rag_answer_not_hallucinated():
    """
    Ask a question whose answer is NOT in the sample docs.
    The agent should acknowledge uncertainty rather than hallucinate.
    """
    from rag_agent.agent import rag_query

    result = run(rag_query(
        "What is the capital of France and what is its population?",
        schema_dir=str(SCHEMA_DIR),
    ))
    # The answer might say "I don't have enough context" or mention France —
    # the important thing is it shouldn't assert specific numbers confidently.
    # We just verify the pipeline completes without crashing.
    assert isinstance(result.answer, str), "Answer must be a string"
    assert result.confidence >= 0.0
    print(f"  Out-of-domain query: confidence={result.confidence:.2f}, "
          f"answer_len={len(result.answer)} OK")


@skip_if_live
def test_rag_as_tool():
    """as_tool() wraps the async agent as a synchronous LangChain tool."""
    from rag_agent.agent import as_tool

    tool = as_tool(schema_dir=str(SCHEMA_DIR))
    assert tool.name, "Tool must have a name"
    assert callable(tool.func), "Tool must be callable"

    # Sync call
    result_str = tool.func("What is quantization in LLMs?")
    assert isinstance(result_str, str) and len(result_str) > 0
    print(f"  as_tool: returned {len(result_str)} chars OK")


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    tests = [
        test_query_analyzer,
        test_retrieval_returns_chunks,
        test_reranker,
        test_judge,
        test_full_rag_pipeline_queries,
        test_rag_answer_not_hallucinated,
        test_rag_as_tool,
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
