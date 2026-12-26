"""Two opt-in negative controls. Each makes one real, billable DeepSeek request."""
import os
import unittest
from unittest.mock import patch

from langsmith import tracing_context

from rag.agentic.chains import KnowledgeChains
from rag.agentic.retrieval import KnowledgeRetriever
from rag.agentic.workflow import DeepSeekWorkflow
from rag.config import POSTGRES_CONFIG, RAG_ENABLED
from rag.service import RAGService
from rag.validation import finalize_answer


@unittest.skipUnless(os.getenv("RUN_P3_DEEPSEEK") == "1", "Requires paid DeepSeek access")
class LiveControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not RAG_ENABLED or POSTGRES_CONFIG["host"] not in ("127.0.0.1", "localhost", "::1"):
            raise RuntimeError("Requires RAG_ENABLED=1 and local pgvector")
        cls.enterClassContext(tracing_context(enabled=False))
        cls.enterClassContext(patch.dict(os.environ, {"PGOPTIONS": "-c default_transaction_read_only=on"}))
        cls.service = RAGService()
        cls.question = "普通感冒一般会有哪些症状？"
        if cls.question not in cls.service.approved_questions:
            raise RuntimeError("The public test question must still be approved")

    def test_no_retry_prevents_generation(self):
        workflow = DeepSeekWorkflow(self.service, retry_demo=True)
        result = workflow.run(self.question, public_only=True, max_rewrites=0)
        self.assertEqual(result["status"], "no_answer")
        self.assertEqual(result["attempts"], 1)
        self.assertEqual(result["citations"], [])
        self.assertEqual([c["stage"] for c in result["calls"]], ["grade"])

    def test_real_verifier_rejects_valid_id_with_wrong_evidence(self):
        # Only approved public excerpts. No fabricated medical statements are sent.
        rows = KnowledgeRetriever(self.service).search(self.question, "keyword").documents
        evidence = self.service.context_builder.build(rows, self.service.approved_documents)
        by_doc = {e["doc_id"]: e for e in evidence}
        claim = by_doc["knowledge_001"]["text"]
        wrong_id = by_doc["knowledge_002"]["citation_id"]
        status, answer, refs = finalize_answer(f"{claim}[{wrong_id}]", evidence, self.service.guard)
        self.assertEqual(status, "answered")  # Format and ID are valid.
        chains = KnowledgeChains()
        self.assertFalse(chains.check_support(answer, refs))
        self.assertEqual([c["stage"] for c in chains.calls], ["verify"])
