# RAG Agent

A production-grade Retrieval-Augmented Generation (RAG) agent built with LangGraph,
Milvus/Zilliz Cloud, and OpenRouter. Designed to be reusable across projects.

## Features

- **3-level document hierarchy**: L0 (document root + global summary), L1 (section summaries), L2 (raw chunks)
- **Query fusion**: Multi-hop question decomposition into parallel sub-queries
- **Dual-path hybrid retrieval**: Path A (TOC → expand to chunks) + Path B (direct dense+BM25 search) run in parallel to prevent cascade failures
- **Jina v3 reranker**: Cross-encoder rescoring with exponential backoff and fallback
- **LLM-as-judge**: Evaluates retrieval completeness; loops back for more context when needed (max 2 iterations)
- **All via OpenRouter**: Single API key for both LLM (grok-4.1-fast) and embeddings (perplexity/pplx-embed-v1-4b)

## Architecture

```
User query
    │
    ▼
QueryAnalyzer (LangGraph node)
    │  decompose into SubQuery list + metadata filters
    ▼
Retriever (dual-path)
    ├─ Path A: search toc_index_v2 (L1 sections) → expand to chunk_index_v2 by section_path
    └─ Path B: direct hybrid search on chunk_index_v2
    │  merge + deduplicate
    ▼
Reranker (Jina v3)
    │
    ▼
Judge (LLM-as-judge)
    │  sufficient? ──No──▶ Retriever (Path B only, follow-up queries)
    │  Yes
    ▼
Generator (LLM with grounded context)
    │
    ▼
RAGResult (answer + sources + confidence)
```

Two Milvus collections:
- `toc_index_v2` – L0 doc summaries + L1 section summaries with Milvus BM25 + dense vectors
- `chunk_index_v2` – L2 raw chunks with Milvus BM25 + dense vectors

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure credentials

Copy `.env` and fill in:

```env
OPEN_ROUTER_API_KEY=sk-or-...          # https://openrouter.ai/keys
ZILLIZ_ENDPOINT=https://...            # From Zilliz Cloud console
MILVUS_USER=db_...                     # Zilliz Cloud username
MILVUS_PASSWORD=...                    # Zilliz Cloud password
JINA_API_KEY=jina_...                  # https://jina.ai
```

### 3. Ingest documents

```python
import asyncio
from rag_agent.ingestion.indexer import ingest_directory

asyncio.run(ingest_directory("path/to/your/docs", schema_dir="."))
```

If you want to rebuild the entire Milvus knowledge base from scratch, use the
repo-level script:

```bash
python rebuild_knowledge_base.py --doc-dir path/to/your/docs --schema-dir .
```

For a safe smoke test without dropping the current collections first:

```bash
python rebuild_knowledge_base.py --doc-dir path/to/your/docs --schema-dir . --limit 3 --skip-clean
```

### 4. Query

```python
import asyncio
from rag_agent.agent import rag_query, configure

configure(schema_dir=".")   # one-time startup call

result = asyncio.run(rag_query("What is LoRA?"))
print(result.answer)
print(result.confidence)
for source in result.sources:
    print(f"  [{source.doc_id}] {source.section_path}")
```

### 5. Use as a LangChain Tool

```python
from rag_agent.agent import as_tool

rag_tool = as_tool(schema_dir=".")
# Pass to any LangChain agent executor
```

## Project Structure

```
rag_agent/
├── config.py              # API clients, constants (all settings in one place)
├── models.py              # Pydantic models + LangGraph RAGState TypedDict
├── graph.py               # LangGraph StateGraph (5 nodes + conditional judge loop)
├── agent.py               # Public API: configure(), rag_query(), as_tool()
├── ingestion/
│   ├── parser.py          # Markdown → 3-level SectionNode tree
│   ├── chunker.py         # tiktoken-based overlapping chunks
│   ├── metadata.py        # Schema discovery + LLM metadata extraction
│   ├── summarizer.py      # Async LLM section summarizer
│   └── indexer.py         # Milvus ingestion (BM25 + dense hybrid)
└── retrieval/
    ├── query_analyzer.py  # LLM query decomposition
    ├── searcher.py        # Dual-path hybrid search
    ├── reranker.py        # Jina v3 HTTP client with retry
    └── judge.py           # LLM-as-judge completeness evaluator

tests/
├── test_parser.py         # 7 unit tests (no external APIs needed)
├── test_ingestion.py      # Parser + chunker on real files; LLM/Milvus tests gated by SKIP_LIVE_TESTS
├── test_e2e.py            # Full pipeline E2E tests (gated by SKIP_LIVE_TESTS)
└── sample_docs/           # 3 markdown docs for testing
    ├── llm_fundamentals.md
    ├── rag_systems.md
    └── vector_db_internals.md
```

## Running Tests

```bash
# Offline tests only (no API keys needed):
SKIP_LIVE_TESTS=1 python tests/test_parser.py
SKIP_LIVE_TESTS=1 python tests/test_ingestion.py
SKIP_LIVE_TESTS=1 python tests/test_e2e.py

# Full test suite (requires all credentials in .env):
python tests/test_parser.py
python tests/test_ingestion.py
python tests/test_e2e.py

# E2E with auto-ingest of sample docs:
AUTO_INGEST=1 python tests/test_e2e.py
```

## Benchmarks

MuSiQue-Answerable can be run through the live RAG stack with isolated Milvus
collections so it does not overwrite your main knowledge base.

```bash
# Default mode is retrieval-only: query analysis + retrieval + rerank.
python -m rag_agent.benchmark.musique --split dev --limit 10 --parallelism 4

# Optional: run the full end-to-end answer-generation benchmark.
python -m rag_agent.benchmark.musique --mode full --split dev --limit 10 --parallelism 4

# Only build and ingest the benchmark corpus.
python -m rag_agent.benchmark.musique --split dev --limit 10 --prepare-corpus-only

# Reuse an already ingested benchmark corpus without re-ingesting it.
python -m rag_agent.benchmark.musique --split dev --limit 10 --parallelism 4 --skip-ingest
```

Outputs are written under `benchmarks/musique/runs/<run>/`:

- `summary.json` – aggregate retrieval, latency, and error metrics
- `predictions.jsonl` – per-question retrieval stats including supporting-doc hit/recall and sub-query counts

## Key Configuration

All tuneable constants live in `rag_agent/config.py`:

| Constant | Default | Description |
|----------|---------|-------------|
| `CHUNK_SIZE_TOKENS` | 512 | Max tokens per L2 chunk |
| `CHUNK_OVERLAP_TOKENS` | 50 | Overlap between consecutive chunks |
| `PATH_A_TOP_SECTIONS` | 5 | Top-K sections from toc_index (Path A) |
| `PATH_B_TOP_CHUNKS` | 15 | Top-K chunks from direct search (Path B) |
| `RERANKER_TOP_N` | 15 | Chunks kept after reranking |
| `MAX_JUDGE_ITERATIONS` | 2 | Max LLM-as-judge retry loops |
| `CONTEXT_TOKEN_BUDGET` | 8000 | Max tokens in the generation context |
| `HYBRID_SPARSE_WEIGHT` | 0.7 | BM25 weight in WeightedRanker |
| `HYBRID_DENSE_WEIGHT` | 1.0 | Dense embedding weight in WeightedRanker |
| `EMBEDDING_DIM` | 2560 | Embedding dimensions (perplexity/pplx-embed-v1-4b) |

## Design Notes

### Why dual-path retrieval?
Hierarchical (TOC-expand) retrieval is great for structured docs but fails when the answer spans sections or the TOC isn't indexed yet. Direct chunk search is robust but lacks structural context. Running both in parallel then merging gives resilience without sacrificing recall.

### Why server-side BM25?
Milvus now generates BM25 sparse vectors server-side through schema `FunctionType.BM25` definitions. That keeps indexing and querying consistent across the entire corpus, allows raw text sparse queries at search time, and avoids the corpus drift problems of per-document client-side BM25 fitting.

### Why schema-agnostic metadata?
Different document corpora have different attributes (software docs vs. research papers vs. API docs). The two-phase metadata pipeline discovers the schema from a sample of documents, caches it, then extracts structured values for each document. No schema changes are needed when switching corpora.
