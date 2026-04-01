# Retrieval-Augmented Generation (RAG)

RAG is a hybrid architecture that combines a retrieval system with a generative language model.
Rather than relying solely on parametric knowledge stored in model weights, RAG retrieves
supporting documents at query time and conditions the generator on that context.

**Key benefits:**
- Reduces hallucination by grounding responses in evidence
- Enables knowledge updates without retraining
- Provides citations and traceability

## Document Ingestion Pipeline

Before retrieval can occur, documents must be processed and indexed.

### Chunking Strategies

Raw documents must be split into chunks small enough to fit in context but large enough to be semantically coherent.

Common strategies:

- **Fixed-size chunking**: Split every N tokens with M-token overlap. Simple and fast.
  Typical values: 512 tokens, 50-token overlap.
- **Semantic chunking**: Use embeddings to find natural boundary points where topic shifts.
  More compute-intensive but produces better chunks.
- **Hierarchical chunking**: Maintain parent–child relationships between section headings and content.
  This preserves document structure information during retrieval.

### Embeddings

Text is embedded into dense vectors for similarity search.

Popular embedding models:
- **OpenAI text-embedding-3-small**: 1536 dimensions, ~$0.02 per million tokens.
- **Jina v3**: 1024 dimensions, supports late-interaction and multi-task.
- **BGE-M3**: 1024 dimensions, tri-encoder (dense + sparse + multi-vec), runs locally.

Embedding quality directly impacts retrieval recall. Evaluate on your domain before committing.

### Vector Stores

Vector databases store embeddings and support Approximate Nearest Neighbor (ANN) search:

| Vector Store | ANN Index | Hybrid Search | Managed Cloud |
|--------------|-----------|---------------|---------------|
| Milvus/Zilliz | HNSW, IVF | Yes (BM25 + dense) | Yes (Zilliz) |
| Pinecone | Proprietary | Yes | Yes |
| Weaviate | HNSW | Yes | Yes |
| Chroma | HNSW | Partial | No |

## Retrieval

At query time, the user's question is embedded and used to search the vector store.

### Hybrid Search

Hybrid search combines sparse retrieval (BM25/TF-IDF) with dense retrieval (vector similarity):

```
score = α * bm25_score + (1 - α) * dense_score
```

BM25 excels at exact keyword matching; dense embeddings capture semantic intent.
Hybrid search consistently outperforms either method alone on most benchmarks.

### Query Expansion

Before retrieval, the query can be rewritten or expanded:

- **HyDE (Hypothetical Document Embeddings)**: Generate a hypothetical answer, embed it,
  use that embedding for retrieval. Works surprisingly well for open-domain QA.
- **Query decomposition**: Break complex multi-hop questions into sub-queries.
- **Multi-query retrieval**: Generate N paraphrases, retrieve for each, deduplicate results.

### Reranking

A cross-encoder reranker re-scores the top-K retrieved documents against the query:

```
score = cross_encoder(query, document)
```

Cross-encoders are more accurate than bi-encoders (which power initial retrieval)
because they process query and document jointly. At inference they are slower, so only
applied to the top 20–50 candidates from initial retrieval.

Popular rerankers:
- **Jina Reranker v3**: Supports 89 languages, ColBERT-style late interaction.
- **Cohere Rerank**: Managed API, easy to integrate.
- **BGE Reranker v2-m3**: Open-source, strong performance on BEIR benchmark.

## Generation

After retrieval and reranking, the context is assembled and passed to the generator.

### Context Assembly

Retrieved passages are concatenated with the query in the prompt. Considerations:

1. **Order matters**: Place most relevant passages first (primacy effect).
2. **Token budget**: Respect the model's context window. Typical budget: 3,000–8,000 tokens for context.
3. **Cite your sources**: Include document metadata (source, date) alongside each passage.

### LLM-as-Judge

A secondary LLM call can evaluate whether retrieved context is sufficient to answer the query:

```python
judge_prompt = """
Given the user query and retrieved passages, determine:
1. Are the passages sufficient to answer the query?
2. If not, what specific information is missing?
3. What follow-up queries would retrieve the missing information?
"""
```

If insufficient, the agent loops back to retrieve additional information before generating.

## Evaluation Metrics

RAG systems are evaluated across three axes:

### Retrieval Quality
- **Recall@K**: Fraction of relevant documents retrieved in top-K results.
- **MRR (Mean Reciprocal Rank)**: Position of first relevant document.
- **NDCG**: Weighted ranking metric giving higher importance to top positions.

### Generation Quality
- **Faithfulness**: Does the answer contain only claims supported by retrieved context?
- **Answer relevance**: Is the answer relevant to the question?
- **Context relevance**: Is the retrieved context relevant to the question?

### End-to-End
- **RAGAS** is a popular framework for automated RAG evaluation using LLM judges.
- Human evaluation remains the gold standard for production systems.

## Common Failure Modes

| Failure | Cause | Mitigation |
|---------|-------|------------|
| Hallucination | Generator ignores context | Lower temperature, explicit grounding instruction |
| Missing information | Retrieval recall too low | Improve chunking, add query expansion |
| Context overflow | Too much retrieved text | Rerank + truncate to budget |
| Slow latency | Sequential retrieval steps | Parallelize search, cache embeddings |
| Stale knowledge | Index not updated | Schedule incremental re-ingestion |
