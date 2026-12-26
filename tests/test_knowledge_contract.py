"""P0: exercise the existing RAG service with in-memory public fixtures."""
import unittest
from unittest.mock import patch

from rag import service
from rag.safety import DISCLAIMER, INSUFFICIENT


QUESTION = "测试主题有哪些表现？"
DOC = {
    "doc_id": "mock_1", "source_type": "knowledge",
    "source_ref": "mock://public", "text": "测试主题的表现是甲。",
}
HIT = {**DOC, "chunk_id": "mock_1:0"}


class KnowledgeContractTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.multiple(
            service, RAG_ENABLED=True, RAG_ALLOW_FREE_TEXT=False, RAG_METHOD="hybrid"
        ))
        questions = [
            {"question": q, "category": category, "external_api_allowed": allowed}
            for q, category, allowed in [
                (QUESTION, "knowledge", True),
                ("未审核", "knowledge", False),
                ("模拟病例", "case", True),
            ]
        ]
        with patch.object(service, "load_jsonl", side_effect=[[DOC], questions]):
            self.rag = service.RAGService()
        self.search = self.enterContext(patch.object(
            self.rag.retriever, "search", return_value=[HIT, HIT]
        ))
        self.generate = self.enterContext(patch.object(
            self.rag.generator, "stream", return_value=["表现是甲。", "[S1]"]
        ))

    def test_single_search_stream_and_final_mapping(self):
        self.assertEqual(self.rag.retriever.collection, "knowledge_v1")
        self.assertEqual(self.rag.retriever.method, "hybrid")
        events = list(self.rag.stream(QUESTION, public_only=True))
        self.assertEqual([e["type"] for e in events],
                         ["status", "status", "delta", "delta", "done"])
        self.assertTrue(all(e["provisional"] for e in events if e["type"] == "delta"))
        final = events[-1]
        self.assertEqual(final["status"], "answered")
        self.assertEqual(final["answer"], "表现是甲。[S1]")
        self.assertEqual(final["disclaimer"], DISCLAIMER)
        self.assertEqual(final["citations"], [{
            "citation_id": "S1", "doc_id": "mock_1", "chunk_id": "mock_1:0",
            "source_ref": DOC["source_ref"], "text": DOC["text"],
        }])
        self.search.assert_called_once_with(QUESTION, top_k=5)
        self.generate.assert_called_once_with(QUESTION, final["citations"])

    def test_blocked_inputs_do_not_search_or_generate(self):
        for question, public, expected in [
            (QUESTION, False, "external_api_blocked"),
            (QUESTION, 1, "external_api_blocked"),
            ("未审核", True, "external_api_blocked"),
            ("模拟病例", True, "external_api_blocked"),
            ("病历号：模拟", True, "privacy_blocked"),
            ("帮我确诊", True, "restricted"),
            ("突然胸痛", True, "emergency"),
        ]:
            with self.subTest(question=question, public=public):
                event, = self.rag.stream(question, public_only=public)
                self.assertEqual(event["status"], expected)
                self.assertEqual(event["citations"], [])
        self.search.assert_not_called()
        self.generate.assert_not_called()

    def test_invalid_or_disabled(self):
        for question in (None, " ", "x" * 1001):
            event, = self.rag.stream(question, public_only=True)
            self.assertEqual(event["type"], "error")
        with patch.object(service, "RAG_ENABLED", False):
            event, = self.rag.stream(QUESTION, public_only=True)
            self.assertEqual(event["type"], "error")
        self.search.assert_not_called()
        self.generate.assert_not_called()

    def test_unapproved_evidence_never_reaches_generator(self):
        self.search.return_value = [
            {**HIT, "source_type": "case"}, {**HIT, "doc_id": "unknown"},
            {**HIT, "source_ref": "mock://wrong"}, {**HIT, "text": "未审核片段"},
        ]
        final = list(self.rag.stream(QUESTION, public_only=True))[-1]
        self.assertEqual(final["status"], "no_answer")
        self.assertEqual(final["citations"], [])
        self.generate.assert_not_called()

    def test_finalize_rejects_unsafe_or_uncited_output(self):
        evidence = self.rag.context_builder.build([HIT], self.rag.approved_documents)
        for draft, expected in [
            ("甲[S2]", "invalid_citation"), ("甲", "invalid_citation"),
            ("甲[S1]\n\n乙", "invalid_citation"),
            ("你已经确诊[S1]", "output_blocked"), (INSUFFICIENT, "no_answer"),
        ]:
            with self.subTest(draft=draft):
                status, answer, citations = self.rag.finalize(draft, evidence)
                self.assertEqual(status, expected)
                self.assertEqual(citations, [])
                self.assertNotIn("[S", answer)
