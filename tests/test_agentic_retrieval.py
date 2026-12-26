"""Offline P2 tests: no model loading, database access or HTTP requests."""
import unittest
from unittest.mock import patch

from langsmith import tracing_context

from rag.agentic.graph import build_knowledge_graph
from rag.agentic.local_demo import PROBES, demo_dependencies
from rag.agentic.policy import analyze, assess
from rag.agentic.retrieval import KnowledgeRetriever, local_dependencies
from rag.context import ContextBuilder
from rag.query_rewrite import rewrite_for_gap
from rag.service import RAGService


class LocalRetrievalTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(tracing_context(enabled=False))
        self.enterContext(patch("rag.agentic.retrieval.RAG_ENABLED", True))
        self.enterContext(patch("rag.service.RAG_METHOD", "hybrid"))
        self.service = RAGService()

    def test_fixed_collection_separate_strategy_and_trace_snapshot(self):
        adapter = KnowledgeRetriever(self.service)
        hybrid = adapter.retrievers["hybrid"]
        keyword = adapter.retrievers["keyword"]
        self.assertIs(hybrid, self.service.retriever)
        self.assertIsNot(keyword, hybrid)
        self.assertEqual(keyword.collection, "knowledge_v1")
        self.assertEqual(hybrid.collection, "knowledge_v1")
        self.assertFalse(hybrid.use_ann)
        with patch.object(keyword, "search", return_value=[]) as search:
            keyword.last_trace = {"keyword_count": 0}
            batch = adapter.search("伤风", "keyword")
            search.assert_called_once_with("伤风", top_k=5)
            keyword.last_trace["keyword_count"] = 123
            self.assertEqual(batch.trace["keyword_count"], 0)
        self.assertEqual(hybrid.method, "hybrid")

    def test_reuse_embedding_when_legacy_strategy_differs(self):
        with patch("rag.service.RAG_METHOD", "keyword"):
            service = RAGService()
        adapter = KnowledgeRetriever(service)
        hybrid = adapter.retrievers["hybrid"]
        with patch.object(service.retriever, "get_embedder") as load, \
                patch.object(hybrid, "search", return_value=[]):
            adapter.search("查询一", "hybrid")
            adapter.search("查询二", "hybrid")
            load.assert_called_once()
            self.assertIs(hybrid.embedder, load.return_value)
        self.assertEqual(service.retriever.method, "keyword")

    def test_case_collection_rejected(self):
        self.service.retriever.collection = "cases_v1"
        with self.assertRaises(ValueError):
            KnowledgeRetriever(self.service)

    def test_local_probes_cannot_change_service_allowlist(self):
        deps = demo_dependencies(self.service)
        self.assertTrue(set(PROBES.values()).issubset(deps.approved_questions))
        self.assertTrue(set(PROBES.values()).isdisjoint(self.service.approved_questions))
        graph = build_knowledge_graph(local_dependencies(self.service))
        result = graph.invoke({"question": PROBES["retry"], "public_only": True})
        self.assertEqual(result["status"], "external_api_blocked")
        self.assertEqual(result["attempts"], 0)

    def test_local_rewrite_preserves_topic_and_negation(self):
        q = "如果身体没有不舒服，是不是就说明没有高血压？"
        plan = analyze(q)
        self.assertEqual(plan.initial_strategy, "hybrid")
        self.assertIn("无明显症状能否排除", rewrite_for_gap(q, plan, plan.aspects))
        q = PROBES["retry"]
        plan = analyze(q)
        self.assertEqual(plan.initial_strategy, "keyword")
        self.assertEqual(rewrite_for_gap(q, plan, plan.aspects), "普通感冒 常见表现 症状")
        self.assertEqual(rewrite_for_gap(q, plan, ()), q)

    def test_topic_and_required_aspect_must_both_match(self):
        q = "普通感冒有哪些表现和并发症？"
        plan = analyze(q)
        evidence = [
            {"citation_id": "S1", "text": "其他主题并发症包括甲。"},
            {"citation_id": "S2", "text": "普通感冒常见表现包括乙。"},
        ]
        self.assertEqual(assess(q, plan, evidence).supports, {"表现": "S2"})
        self.assertEqual(rewrite_for_gap(q, plan, ("并发症",)), "普通感冒 可能出现哪些并发症")

    def test_chunk_keys_are_scoped_by_document(self):
        hits = [
            {"doc_id": doc_id, "chunk_id": "0", "text": "片段", "source_type": "knowledge",
             "source_ref": "mock://" + doc_id} for doc_id in ("a", "b")
        ]
        approved = {h["doc_id"]: h for h in hits}
        result = ContextBuilder().build(hits + hits, approved)
        self.assertEqual([e["doc_id"] for e in result], ["a", "b"])
