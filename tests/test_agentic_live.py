"""Opt-in read-only checks against the current three-document knowledge_v1 corpus."""
import os
import unittest
from unittest.mock import patch

from langsmith import tracing_context

from rag.agentic.graph import build_knowledge_graph
from rag.agentic.local_demo import PROBES, demo_dependencies
from rag.config import POSTGRES_CONFIG
from rag.service import RAGService, ROOT, load_jsonl


@unittest.skipUnless(os.getenv("RUN_LOCAL_RAG") == "1", "Requires local BGE-M3 and pgvector")
class LiveKnowledgeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if POSTGRES_CONFIG["host"] not in {"localhost", "127.0.0.1", "::1"}:
            raise RuntimeError("This integration test only uses a local PostgreSQL server")
        cls.enterClassContext(patch.dict(os.environ, {
            "PGOPTIONS": "-c default_transaction_read_only=on",
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        }))
        cls.enterClassContext(tracing_context(enabled=False))
        cls.enterClassContext(patch("rag.generation.RAGGenerator.stream",
                                    side_effect=AssertionError("Unexpected external generation")))
        cls.service = RAGService()
        cls.deps = demo_dependencies(cls.service)
        if not cls.deps.enabled:
            raise RuntimeError("Set RAG_ENABLED=1 for local integration tests")
        cls.graph = build_knowledge_graph(cls.deps)

    def run_query(self, question, graph=None):
        return (graph or self.graph).invoke(
            {"question": question, "public_only": True}, {"recursion_limit": 24}
        )

    def test_approved_citations(self):
        # Gold labels are only read here, never by the graph policy.
        rows = load_jsonl(ROOT / "evals/datasets/generation_questions.jsonl")
        checked = set()
        for row in rows:
            if row["question"] not in self.service.approved_questions:
                continue
            with self.subTest(query_id=row["query_id"]):
                result = self.run_query(row["question"])
                self.assertEqual(result["status"], "answered")
                self.assertEqual(result["attempts"], 1)
                self.assertEqual({e["doc_id"] for e in result["citations"]},
                                 set(row["relevant_doc_ids"]))
                checked.add(row["query_id"])
        self.assertTrue({"q_gen_001", "q_gen_002", "q_gen_003"} <= checked)

    def test_keyword_miss_then_real_dense_and_sparse_retrieval(self):
        question = PROBES["retry"]
        baseline = self.run_query(question, build_knowledge_graph(self.deps, max_rewrites=0))
        self.assertEqual((baseline["status"], baseline["attempts"]), ("no_answer", 1))
        result = self.run_query(question)
        first, second = result["rounds"]
        self.assertEqual((first["strategy"], first["candidates"]), ("keyword", 0))
        self.assertEqual(second["strategy"], "hybrid")
        trace = second["trace"]
        for key in ("embedding_seconds", "dense_search_seconds", "dense_count",
                    "keyword_count", "fusion_seconds"):
            self.assertGreater(trace[key], 0)
        self.assertEqual(result["status"], "answered")
        self.assertEqual([c["doc_id"] for c in result["citations"]], ["knowledge_001"])
        self.assertIn(self.service.approved_documents["knowledge_001"]["text"], result["answer"])

    def test_related_document_does_not_guarantee_support(self):
        result = self.run_query(PROBES["insufficient"])
        self.assertEqual(result["attempts"], 2)
        self.assertIn("knowledge_001", result["retrieved_doc_ids"])
        self.assertEqual([r["missing_count"] for r in result["rounds"]], [1, 1])
        self.assertEqual(result["status"], "no_answer")
        self.assertEqual(result["citations"], [])
