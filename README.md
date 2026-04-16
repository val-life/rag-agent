# HybridHop RAG Agent

HybridHop RAG Agent is a multi-hop, hybrid-search retrieval-augmented generation system for markdown knowledge bases. It combines LangGraph orchestration, Milvus or Zilliz Cloud hybrid retrieval, OpenRouter-hosted models, and Jina reranking to answer questions with source citations.

It is designed for two related jobs:

- ingest a directory of markdown files into a searchable knowledge base
- answer natural-language questions with a retrieval pipeline that can decompose, expand, rerank, judge sufficiency, and then generate an answer

The repository also includes a live MuSiQue benchmark runner so you can measure retrieval quality and latency on a real multi-hop QA dataset.

## Why this project exists

Most simple RAG demos do one embedding lookup, stuff a few chunks into a prompt, and hope the answer is correct. This agent is built for harder questions:

- multi-hop questions that require more than one fact
- corpora with meaningful section structure
- hybrid search that benefits from both dense similarity and BM25-style lexical matching
- retrieval pipelines that should decide whether they have enough evidence before answering

## Core idea

This project uses a staged RAG pipeline rather than a single search call:

1. Query analysis decomposes the user question into semantic and keyword sub-queries.
2. Retrieval runs a dual-path search over Milvus/Zilliz.
3. Reranking compresses candidates down to the most relevant chunks.
4. An LLM judge decides whether the retrieved evidence is sufficient.
5. If needed, retrieval is retried with follow-up queries.
6. Final answer generation uses only the retrieved context and cites sources.

## Framework and stack

| Layer | Implementation |
| --- | --- |
| Workflow orchestration | LangGraph |
| Tooling and model interfaces | LangChain Core |
| Generation and query-analysis LLM | OpenRouter via `langchain_openrouter` |
| Dense embeddings | OpenRouter embeddings API |
| Vector and sparse retrieval | Milvus / Zilliz Cloud with server-side BM25 |
| Reranking | Jina Reranker v3 |
| Data models | Pydantic |
| Token-aware chunking | tiktoken |

## Model stack used by the current codebase

These are the models configured in `rag_agent/config.py` and therefore the models used by the checked-in benchmark runs:

| Role | Model |
| --- | --- |
| Query analysis | `x-ai/grok-4.1-fast` |
| Retrieval judge | `x-ai/grok-4.1-fast` |
| Final answer generation | `x-ai/grok-4.1-fast` |
| Dense embeddings | `perplexity/pplx-embed-v1-4b` |
| Reranker | `jina-reranker-v3` |

## How it works

### 1. Ingestion pipeline

The ingestion path turns markdown into two Milvus collections:

- `toc_index_v2` (or `RAG_TOC_COLLECTION`) stores document-level and section-level summary records
- `chunk_index_v2` (or `RAG_CHUNK_COLLECTION`) stores raw chunk records

During ingestion the system does the following:

1. Parse markdown headings into a tree of `SectionNode` objects.
2. Discover a metadata schema from sample documents if no cached schema exists.
3. Extract metadata values for each document using that schema.
4. Summarize the document root and sections.
5. Chunk leaf sections with token-aware overlap.
6. Embed summaries and chunks.
7. Insert dense vectors plus BM25-generated sparse vectors into Milvus.

That gives the retriever two complementary views of the same corpus:

- a higher-level section map for expansion and document context
- a lower-level chunk index for direct evidence retrieval

### 2. Retrieval pipeline

The runtime graph is:

`query_analyzer -> retrieve -> rerank -> judge -> generate`

The retrieval step itself has two paths:

- Path B: direct chunk-level hybrid search over the chunk collection
- Path A: section-level hybrid search over the TOC collection, then expansion into child chunks

Path B always runs first. Path A only runs when direct chunk retrieval looks weak, which reduces cost and latency on easier questions.

### 3. Query analysis

The query analyzer asks the LLM for:

- semantic sub-queries
- a keyword-focused query
- metadata filters if the discovered schema supports them
- a multi-hop flag and a compact statement of original user intent

The code then trims the result to latency-safe limits:

- simple questions are capped to a small number of sub-queries
- multi-hop questions can expand more, but never beyond five total sub-queries

### 4. Reranking and judging

After retrieval, Jina Reranker v3 reorders the chunk candidates. If the reranker API is unavailable, the system falls back to the hybrid retrieval score order instead of failing the whole request.

The judge step then asks whether the current evidence is sufficient to fully answer the question. If not, it proposes focused follow-up queries and the graph re-enters retrieval for another pass. The loop is bounded by `MAX_JUDGE_ITERATIONS`.

### 5. Answer generation

The final generator receives:

- the top reranked chunks
- document-level summary context for each referenced document
- a token budget to keep the prompt bounded

Answers are grounded in the provided context and cite sources in this format:

`[doc_id > section_path]`

## Performance-oriented design choices

This repo is not just a feature prototype. It includes several practical latency optimizations:

- Milvus collections are warmed once and reused across requests.
- Query embeddings are batched once per request and reused across both retrieval paths.
- Path A section expansion is skipped unless Path B looks weak.
- Query analysis, embeddings, and reranking use small in-memory caches.
- HTTP clients for embeddings and reranking are reused rather than recreated per call.

These optimizations are visible in the code and in the dedicated latency-oriented test coverage under `tests/test_latency_optimizations.py`.

## Repository layout

| Path | Purpose |
| --- | --- |
| `rag_agent/agent.py` | public async API and LangChain tool wrapper |
| `rag_agent/graph.py` | LangGraph workflow definition |
| `rag_agent/ingestion/` | parser, metadata extraction, summarization, chunking, indexing |
| `rag_agent/retrieval/` | query analysis, hybrid search, reranking, judge |
| `rag_agent/benchmark/musique.py` | MuSiQue benchmark runner |
| `benchmarks/musique/` | generated benchmark corpus and run outputs |
| `tests/` | ingestion, parser, E2E, and latency tests |

## Requirements

- Python 3.10+
- A Milvus or Zilliz Cloud instance
- OpenRouter API access
- Jina API access

Install dependencies:

```bash
pip install -r requirements.txt
```

## Environment variables

Required:

```env
OPEN_ROUTER_API_KEY=...
ZILLIZ_ENDPOINT=...
MILVUS_USER=...
MILVUS_PASSWORD=...
JINA_API_KEY=...
```

Optional overrides:

```env
RAG_TOC_COLLECTION=toc_index_v2
RAG_CHUNK_COLLECTION=chunk_index_v2
```

## Quick start

### Ingest a markdown corpus

```python
import asyncio

from rag_agent.ingestion.indexer import ingest_directory

asyncio.run(
    ingest_directory(
        "tests/sample_docs",
        schema_dir="tests/schema_cache",
    )
)
```

What this does:

- loads sample markdown files
- discovers or reuses `_metadata_schema.json`
- extracts metadata
- summarizes sections
- chunks content
- writes TOC and chunk records into Milvus

### Ask a question

```python
import asyncio

from rag_agent import configure, rag_query

configure(schema_dir="tests/schema_cache")

result = asyncio.run(
    rag_query("How does hybrid search combine BM25 and dense retrieval?")
)

print(result.answer)
print(result.confidence)
for source in result.sources:
    print(source.doc_id, source.section_path)
```

### Use it as a LangChain tool

```python
from rag_agent import as_tool, configure

configure(schema_dir="tests/schema_cache")
tool = as_tool()

print(tool.func("What is HNSW?"))
```

## Benchmarking

The repository includes a live benchmark runner for MuSiQue-Answerable.

Important details:

- benchmark mode defaults to `retrieval`
- retrieval mode measures query analysis, hybrid retrieval, and reranking
- full end-to-end answer generation is available with `--mode full`
- each run writes `summary.json` and `predictions.jsonl`
- benchmark runs use isolated Milvus collection names so they do not overwrite the default knowledge base

If you want to calculate strict support-document coverage from an existing retrieval run without rerunning the benchmark, use:

```bash
python scripts/calculate_musique_support_metrics.py benchmarks/musique/runs/dev-offset0-nall/predictions.jsonl
```

### Example commands

Small dev slice:

```bash
python -m rag_agent.benchmark.musique --split dev --limit 10 --parallelism 5
```

Full dev split, reusing an already ingested corpus:

```bash
python -m rag_agent.benchmark.musique --split dev --limit 0 --parallelism 10 --skip-ingest
```

### Current checked-in benchmark results

The benchmark results currently checked into this repo are retrieval-mode results.

| Run | Questions | Parallelism | Retrieved doc hit | Retrieved doc recall | All support docs retrieved | Reranked doc hit | Reranked doc recall | All support docs after rerank | Avg sub-queries | Avg latency | P95 latency | Runtime errors | Wall clock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MuSiQue dev, first 10 | 10 | 5 | 0.9000 | 0.7500 | 0.6000 | 0.9000 | 0.7500 | 0.6000 | 2.90 | 10.69s | 11.90s | 0 | 48.69s |
| MuSiQue dev, full split | 2417 | 10 | 0.9375 | 0.6534 | 0.3455 | 0.9326 | 0.6238 | 0.3045 | 3.7360 | 18.22s | 35.16s | 1 | 4622.02s |

### How to interpret these numbers

- `retrieved_doc_hit`: at least one dataset-annotated supporting document was retrieved
- `retrieved_doc_recall`: fraction of all required supporting documents retrieved before reranking
- `all_support_docs_retrieved`: strict evidence-coverage metric, 1 only if every required supporting document was retrieved before reranking; this is not the same as answer exact match
- `reranked_doc_hit`: at least one dataset-annotated supporting document remained after reranking
- `reranked_doc_recall`: fraction of all required supporting documents retained after reranking
- `all_support_docs_after_rerank`: strict evidence-coverage metric, 1 only if every required supporting document survived reranking; this is not the same as answer exact match

For MuSiQue, these are meaningful because many questions are multi-hop and require more than one supporting document. The full-dev run shows strong lenient hit rates with acceptable latency for a live external-service pipeline, but the strict all-support metrics show the harder truth: finding one useful document is much easier than recovering the complete evidence set needed for robust multi-hop answering.

## What is strong about this implementation

- It separates ingestion, retrieval, judgment, and generation cleanly.
- It supports both direct chunk search and section-expansion retrieval.
- It uses hybrid sparse+dense retrieval instead of forcing everything through embeddings.
- It is benchmarkable on a real multi-hop dataset instead of only sample docs.
- It is built with practical fallbacks and caches rather than assuming ideal API availability.

## Current limitations

- The pipeline depends on live external APIs, so cost and latency are real operational concerns.
- Metadata discovery and extraction are LLM-based, which is flexible but not deterministic.
- The checked-in benchmark results are retrieval-focused; no checked-in full answer-quality benchmark summary is included yet.
- End-to-end quality will vary with provider latency, network conditions, collection warmness, and benchmark mode.

## Good places to start reading the code

- `rag_agent/config.py` for model and retrieval settings
- `rag_agent/graph.py` for the end-to-end control flow
- `rag_agent/ingestion/indexer.py` for how documents are converted into Milvus records
- `rag_agent/retrieval/searcher.py` for dual-path hybrid retrieval
- `rag_agent/benchmark/musique.py` for evaluation logic and output format

## In short

If you want a RAG system that is more serious than a toy semantic-search demo, this repo already has the right building blocks:

- structured markdown ingestion
- schema-aware metadata extraction
- hybrid retrieval over Milvus or Zilliz
- multi-hop query expansion
- reranking and judge-driven retry
- benchmark coverage on MuSiQue

That makes it a solid base for experimentation, internal knowledge assistants, and retrieval research where both latency and evidence quality matter.