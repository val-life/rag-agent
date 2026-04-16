from __future__ import annotations

import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from rag_agent.config import (
    MULTI_HOP_QUERY_SUBQUERY_LIMIT,
    PATH_A_TRIGGER_CHUNKS,
    OpenRouterEmbeddingsClient,
    SIMPLE_QUERY_SUBQUERY_LIMIT,
)
from rag_agent.models import QueryAnalysis, RetrievedChunk, SubQuery
from rag_agent.retrieval import query_analyzer, reranker, searcher


def _chunk(index: int, *, doc_id: str, text: str | None = None, score: float = 1.0) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"chunk-{index}",
        doc_id=doc_id,
        section_path=f"Doc > Section {index}",
        text=text or f"passage {index}",
        score=score,
    )


class _FakeResponse:
    def __init__(self, status_code: int, payload: dict[str, object]) -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = json.dumps(payload)

    def json(self) -> dict[str, object]:
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(self.text)


class _FakeLLM:
    def __init__(self, payload: dict[str, object]) -> None:
        self.calls = 0
        self._payload = payload

    async def ainvoke(self, _messages: list[object]) -> SimpleNamespace:
        self.calls += 1
        return SimpleNamespace(content=json.dumps(self._payload))


class QueryAnalyzerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        query_analyzer._QUERY_ANALYSIS_CACHE.clear()

    async def test_simple_queries_are_capped_and_cached(self) -> None:
        llm = _FakeLLM(
            {
                "sub_queries": [
                    {"query": "how does hnsw work", "query_type": "semantic"},
                    {"query": "hnsw index", "query_type": "keyword"},
                    {"query": "approximate nearest neighbor graph", "query_type": "semantic"},
                    {"query": "vector search hnsw", "query_type": "semantic"},
                ],
                "is_multi_hop": False,
                "original_intent": "Explain HNSW.",
            }
        )

        with patch("rag_agent.retrieval.query_analyzer.get_llm", return_value=llm), patch(
            "rag_agent.retrieval.query_analyzer.load_schema",
            return_value=[],
        ):
            result_one = await query_analyzer.analyze_query("What is HNSW?", schema_dir=".")
            result_two = await query_analyzer.analyze_query("What is HNSW?", schema_dir=".")

        self.assertEqual(llm.calls, 1)
        self.assertLessEqual(len(result_one.sub_queries), SIMPLE_QUERY_SUBQUERY_LIMIT)
        self.assertEqual(result_one.sub_queries[0].query, "What is HNSW?")
        self.assertTrue(any(sub_query.query_type == "keyword" for sub_query in result_one.sub_queries))
        self.assertEqual(result_one.model_dump(), result_two.model_dump())

    async def test_multi_hop_queries_are_trimmed(self) -> None:
        llm = _FakeLLM(
            {
                "sub_queries": [
                    {"query": "person linked to the film", "query_type": "semantic"},
                    {"query": "film starring the person", "query_type": "semantic"},
                    {"query": "director of the film", "query_type": "semantic"},
                    {"query": "release year of the film", "query_type": "semantic"},
                    {"query": "director film release year", "query_type": "keyword"},
                    {"query": "person film relationship", "query_type": "semantic"},
                ],
                "is_multi_hop": True,
                "original_intent": "Resolve the linked facts and identify the director.",
            }
        )

        with patch("rag_agent.retrieval.query_analyzer.get_llm", return_value=llm), patch(
            "rag_agent.retrieval.query_analyzer.load_schema",
            return_value=[],
        ):
            result = await query_analyzer.analyze_query(
                "Who directed the film that starred the actor mentioned before the awards ceremony?",
                schema_dir=".",
            )

        self.assertTrue(result.is_multi_hop)
        self.assertLessEqual(len(result.sub_queries), MULTI_HOP_QUERY_SUBQUERY_LIMIT)


class SearcherTests(unittest.IsolatedAsyncioTestCase):
    async def test_strong_direct_results_skip_section_expansion(self) -> None:
        analysis = QueryAnalysis(
            sub_queries=[SubQuery(query="alpha", query_type="semantic")],
            is_multi_hop=False,
            original_intent="alpha",
        )
        direct_chunks = [_chunk(index, doc_id=f"doc-{index}") for index in range(PATH_A_TRIGGER_CHUNKS)]

        with patch(
            "rag_agent.retrieval.searcher._get_loaded_collections",
            return_value=(object(), object()),
        ), patch(
            "rag_agent.retrieval.searcher._embed_sub_queries",
            new=AsyncMock(return_value={"alpha": [0.1, 0.2]}),
        ) as embed_mock, patch(
            "rag_agent.retrieval.searcher._path_b",
            new=AsyncMock(return_value=direct_chunks),
        ) as path_b_mock, patch(
            "rag_agent.retrieval.searcher._path_a",
            new=AsyncMock(return_value=[_chunk(999, doc_id="doc-extra")]),
        ) as path_a_mock, patch(
            "rag_agent.retrieval.searcher._fetch_doc_context",
            new=AsyncMock(return_value={}),
        ):
            chunks, doc_context = await searcher.retrieve(analysis)

        embed_mock.assert_awaited_once()
        path_b_mock.assert_awaited_once()
        self.assertEqual(path_a_mock.await_count, 0)
        self.assertEqual(len(chunks), len(direct_chunks))
        self.assertEqual(doc_context, {})

    async def test_weak_direct_results_trigger_section_expansion(self) -> None:
        analysis = QueryAnalysis(
            sub_queries=[
                SubQuery(query="alpha", query_type="semantic"),
                SubQuery(query="beta", query_type="keyword"),
            ],
            is_multi_hop=True,
            original_intent="alpha beta",
        )
        weak_chunks = [_chunk(1, doc_id="doc-1"), _chunk(2, doc_id="doc-1")]

        with patch(
            "rag_agent.retrieval.searcher._get_loaded_collections",
            return_value=(object(), object()),
        ), patch(
            "rag_agent.retrieval.searcher._embed_sub_queries",
            new=AsyncMock(return_value={"alpha": [0.1], "beta": [0.2]}),
        ) as embed_mock, patch(
            "rag_agent.retrieval.searcher._path_b",
            new=AsyncMock(side_effect=[weak_chunks, weak_chunks]),
        ) as path_b_mock, patch(
            "rag_agent.retrieval.searcher._path_a",
            new=AsyncMock(side_effect=[[_chunk(3, doc_id="doc-2")], [_chunk(4, doc_id="doc-3")]]),
        ) as path_a_mock, patch(
            "rag_agent.retrieval.searcher._fetch_doc_context",
            new=AsyncMock(return_value={}),
        ):
            chunks, _ = await searcher.retrieve(analysis)

        embed_mock.assert_awaited_once()
        self.assertEqual(path_b_mock.await_count, 2)
        self.assertEqual(path_a_mock.await_count, 2)
        self.assertEqual(len(chunks), 4)


class CachingTests(unittest.IsolatedAsyncioTestCase):
    async def test_embeddings_reuse_cached_vectors(self) -> None:
        client = AsyncMock()
        client.post = AsyncMock(
            return_value=_FakeResponse(
                200,
                {
                    "data": [
                        {"embedding": [1.0, 0.0]},
                        {"embedding": [0.0, 1.0]},
                    ]
                },
            )
        )
        embedder = OpenRouterEmbeddingsClient(
            api_key="test",
            model="test-model",
            dimensions=2,
            cache_size=8,
        )

        with patch.object(embedder, "_get_client", return_value=client):
            first = await embedder.aembed_documents(["Alpha", "Alpha ", "Beta"])
            second = await embedder.aembed_documents(["Alpha", "Beta"])

        self.assertEqual(client.post.await_count, 1)
        self.assertEqual(first[0], first[1])
        self.assertEqual(first[0], second[0])
        self.assertEqual(first[2], second[1])

    async def test_reranker_reuses_cached_results(self) -> None:
        reranker._RERANK_CACHE.clear()
        client = AsyncMock()
        client.post = AsyncMock(
            return_value=_FakeResponse(
                200,
                {
                    "results": [
                        {"index": 1, "relevance_score": 0.9},
                        {"index": 0, "relevance_score": 0.7},
                    ]
                },
            )
        )
        chunks = [
            _chunk(1, doc_id="doc-1", text="alpha passage", score=0.2),
            _chunk(2, doc_id="doc-2", text="beta passage", score=0.3),
        ]

        with patch("rag_agent.retrieval.reranker._get_client", return_value=client):
            first = await reranker.rerank("test query", chunks, top_n=2)
            second = await reranker.rerank("test query", chunks, top_n=2)

        self.assertEqual(client.post.await_count, 1)
        self.assertEqual([chunk.chunk_id for chunk in first], ["chunk-2", "chunk-1"])
        self.assertEqual([chunk.chunk_id for chunk in second], ["chunk-2", "chunk-1"])


if __name__ == "__main__":
    unittest.main()