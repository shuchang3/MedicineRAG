"""Run the actual LangChain parsers and graph with no database, weights or API calls."""
import json
import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

from rag.agentic.chains import KnowledgeChains
from rag.agentic.workflow import DeepSeekWorkflow
from rag.safety import INSUFFICIENT
from rag.service import RAGService


QUESTION = "普通感冒一般会有哪些症状？"
SOURCE = {"doc_id": "test_id", "source_ref": "mock://fixture", "source_type": "knowledge",
          "chunk_id": "test_id:0", "text": "测试材料的表现包括甲和乙。"}
OTHER = {**SOURCE, "doc_id": "other", "chunk_id": "other:0", "text": "无关材料。"}
GRADE = {"aspect_id": "a1", "verdict": "supported", "citation_id": "S1", "quote": SOURCE["text"]}
MISSING = {"aspect_id": "a1", "verdict": "missing", "citation_id": None, "quote": None}
VERIFY = {"claim_id": "c1", "verdict": "supported", "citation_id": "S1", "quote": SOURCE["text"]}
DRAFT = "测试材料包括甲和乙[S1]。"


def reply(*items):
    return json.dumps({"items": list(items)}, ensure_ascii=False)


class ChainTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("rag.agentic.retrieval.RAG_ENABLED", True))
        self.enterContext(patch("rag.service.RAG_ALLOW_FREE_TEXT", True))
        with patch("rag.service.load_jsonl", side_effect=[
            [SOURCE, OTHER], [{"question": QUESTION, "category": "knowledge",
                               "external_api_allowed": True}],
        ]):
            service = RAGService()
        self.json_model = Mock(side_effect=[reply(GRADE), reply(VERIFY)])
        self.generator = Mock()
        self.generator.stream.return_value = [DRAFT[:3], DRAFT[3:]]
        self.search = Mock(return_value=[SOURCE, OTHER])
        self.workflow = DeepSeekWorkflow(
            service, chains_factory=lambda: KnowledgeChains(self.json_model, self.generator)
        )
        self.workflow.base = replace(self.workflow.base, search=self.search)

    def execute(self):
        return self.workflow.run(QUESTION, public_only=True)

    def payload(self, index):
        prompt = self.json_model.call_args_list[index].args[0]
        return json.loads(prompt.to_messages()[-1].content)

    def assert_withheld(self, result, status):
        self.assertEqual(result["status"], status)
        self.assertEqual(result["citations"], [])
        self.assertNotIn("draft", result)
        self.assertNotIn(DRAFT, str(result))

    def test_only_supported_evidence_goes_to_generation_and_verification(self):
        result = self.execute()
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["answer"], DRAFT)
        self.assertEqual([c["stage"] for c in result["calls"]], ["grade", "generate", "verify"])
        self.assertEqual([c["doc_id"] for c in result["citations"]], ["test_id"])
        self.assertEqual(len(self.payload(0)["evidence"]), 2)
        self.generator.stream.assert_called_once_with(
            QUESTION, [{"citation_id": "S1", "text": SOURCE["text"]}]
        )
        self.assertEqual(self.payload(1)["pairs"][0]["evidence"], SOURCE["text"])
        self.assertNotIn(OTHER["text"], str(self.payload(1)))
        self.assertNotIn("source_ref", str(self.payload(0)))

    def test_unapproved_queries_never_start_models_even_if_legacy_free_text_is_on(self):
        for question, public in [(QUESTION, False), ("未审核", True), ("病历号：测试", True)]:
            result = self.workflow.run(question, public_only=public)
            self.assertEqual(result["calls"], [])
            self.assertIn(result["status"], ("privacy_blocked", "external_api_blocked"))
        self.search.assert_not_called()
        self.json_model.assert_not_called()
        self.generator.stream.assert_not_called()

    def test_unapproved_chunks_never_reach_model(self):
        self.search.return_value = [{**SOURCE, "source_type": "case"}, {**OTHER, "text": "篡改"}]
        self.assert_withheld(self.execute(), "no_answer")
        self.json_model.assert_not_called()
        self.generator.stream.assert_not_called()

    def test_retry_sends_original_question_only(self):
        self.json_model.side_effect = [reply(MISSING), reply(GRADE), reply(VERIFY)]
        result = self.execute()
        self.assertEqual([r["missing_count"] for r in result["rounds"]], [1, 0])
        self.assertEqual(self.search.call_args_list[1].args, ("普通感冒 常见表现 症状", "hybrid"))
        self.assertEqual(self.payload(1)["question"], QUESTION)
        self.assertEqual(result["status"], "answered")
        self.generator.stream.assert_called_once()

    def test_conflict_and_exhaustion_prevent_generation(self):
        for answers, reason in [
            ([reply({**MISSING, "verdict": "conflict"})], "conflict"),
            ([reply(MISSING)] * 2, "budget_exhausted"),
        ]:
            self.json_model.side_effect = answers
            result = self.execute()
            self.assert_withheld(result, "no_answer")
            self.assertEqual(result["stop_reason"], reason)
        self.generator.stream.assert_not_called()

    def test_demo_only_narrows_the_first_local_query(self):
        self.workflow.base = replace(self.workflow.base, retry_demo=True)
        self.json_model.side_effect = [reply(MISSING), reply(GRADE), reply(VERIFY)]
        progress = []
        result = self.workflow.run(QUESTION, public_only=True, progress=progress.append)
        self.assertEqual(result["status"], "answered")
        self.assertEqual(self.search.call_args_list[0].args, ("症状", "keyword"))
        self.assertEqual(self.payload(0)["question"], QUESTION)
        self.assertEqual(self.payload(1)["question"], QUESTION)
        self.assertTrue(any("演示模式" in event["message"] for event in progress))
        self.assertTrue(any("普通感冒 常见表现 症状" in event["message"] for event in progress))

    def test_malformed_or_ungrounded_grade_is_a_technical_failure(self):
        for raw in ("", "{}", reply(GRADE)[:-1], reply(GRADE, GRADE),
                    reply({**GRADE, "citation_id": "S2"}), reply({**GRADE, "quote": "伪造"}),
                    reply({**GRADE, "aspect_id": "a9"}), reply({**GRADE, "command": "generate"})):
            with self.subTest(raw=raw):
                self.json_model.side_effect = [raw]
                self.assert_withheld(self.execute(), "error")
        self.generator.stream.assert_not_called()

    def test_valid_marker_but_unsupported_claim_is_rejected(self):
        for verdict in ("unsupported", "contradicted"):
            self.json_model.side_effect = [reply(GRADE), reply(
                {**VERIFY, "verdict": verdict, "quote": None}
            )]
            self.assert_withheld(self.execute(), "invalid_citation")

    def test_incorrect_source_quote_or_claim_mapping_is_rejected(self):
        for item in ({**VERIFY, "citation_id": "S2"}, {**VERIFY, "claim_id": "c2"},
                     {**VERIFY, "quote": "伪造"}, {**VERIFY, "quote": None}):
            self.json_model.side_effect = [reply(GRADE), reply(item)]
            self.assert_withheld(self.execute(), "invalid_citation")

    def test_multiple_sentences_need_complete_one_to_one_support(self):
        self.generator.stream.return_value = ["甲[S1]。\n乙。[S1]"]
        self.json_model.side_effect = [reply(GRADE), reply(VERIFY, {**VERIFY, "claim_id": "c2"})]
        self.assertEqual(self.execute()["status"], "answered")
        self.assertEqual(len(self.payload(1)["pairs"]), 2)
        for raw in (reply(VERIFY), reply(VERIFY, VERIFY)):
            self.json_model.side_effect = [reply(GRADE), raw]
            self.assert_withheld(self.execute(), "invalid_citation")

    def test_local_rejection_precedes_verifier(self):
        for draft, expected in [("甲。乙[S1]。", "invalid_citation"), ("甲[S9]。", "invalid_citation"),
                                ("你已经确诊[S1]。", "output_blocked"), (INSUFFICIENT, "no_answer")]:
            self.json_model.side_effect = [reply(GRADE)]
            self.generator.stream.return_value = [draft]
            result = self.execute()
            self.assert_withheld(result, expected)
            self.assertEqual([c["stage"] for c in result["calls"]], ["grade", "generate"])

    def test_verifier_error_never_publishes_draft_or_exception_body(self):
        for failure in (TimeoutError("secret test text"), "bad JSON", ""):
            self.json_model.side_effect = [reply(GRADE), failure]
            result = self.execute()
            self.assert_withheld(result, "error")
            self.assertNotIn("secret test text", str(result))

    def test_incomplete_stream_discards_all_chunks(self):
        def interrupted():
            yield DRAFT
            raise RuntimeError("Incomplete model response")

        self.generator.stream.return_value = interrupted()
        self.assert_withheld(self.execute(), "error")
        self.json_model.assert_called_once()
