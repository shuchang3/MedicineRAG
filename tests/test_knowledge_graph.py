"""P1: real StateGraph execution with deterministic, offline collaborators."""
import unittest
from dataclasses import replace
from unittest.mock import Mock, call

from langsmith import tracing_context

from rag.agentic.demo import ASPECT, OTHER, QUESTION, REWRITTEN, TARGET, mock_dependencies
from rag.agentic.graph import build_knowledge_graph
from rag.agentic.state import Analysis, Assessment
from rag.safety import INSUFFICIENT


REQUEST = {"question": QUESTION, "public_only": True}
CONFIG = {"recursion_limit": 24}


class KnowledgeGraphTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(tracing_context(enabled=False))

    def make_graph(self, scenario="retry", max_rewrites=1, **overrides):
        deps = replace(mock_dependencies(scenario), **overrides)
        self.spies = {
            name: Mock(wraps=getattr(deps, name))
            for name in ("analyze", "search", "assess", "rewrite", "generate")
        }
        return build_knowledge_graph(replace(deps, **self.spies), max_rewrites=max_rewrites)

    def check_calls(self, search, rewrite, generate):
        actual = tuple(self.spies[name].call_count for name in ("search", "rewrite", "generate"))
        self.assertEqual(actual, (search, rewrite, generate))

    def test_first_pass_uses_correct_citation(self):
        result = self.make_graph("first").invoke(REQUEST, CONFIG)
        self.check_calls(1, 0, 1)
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["citations"][0]["citation_id"], "S2")
        self.assertEqual(result["citations"][0]["doc_id"], TARGET["doc_id"])
        self.assertTrue(result["answer"].endswith("[S2]"))
        self.assertNotIn("draft", result)
        self.assertNotIn("evidence", result)

    def test_retry_fills_gap_and_answers_original_question(self):
        result = self.make_graph().invoke(REQUEST, CONFIG)
        self.check_calls(2, 1, 1)
        self.assertEqual(self.spies["search"].call_args_list,
                         [call(QUESTION, "hybrid"), call(REWRITTEN, "hybrid")])
        self.assertEqual(self.spies["rewrite"].call_args.args[2], (ASPECT,))
        self.assertEqual([c.args[0] for c in self.spies["assess"].call_args_list],
                         [QUESTION, QUESTION])
        self.assertEqual(self.spies["generate"].call_args.args[0], QUESTION)
        self.assertEqual([r["missing_count"] for r in result["rounds"]], [1, 0])
        self.assertEqual(result["attempts"], 2)
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["citations"][0]["doc_id"], TARGET["doc_id"])
        self.assertEqual(result["citations"][0]["citation_id"], "S1")
        self.assertEqual(result["retrieval_seconds"], sum(r["seconds"] for r in result["rounds"]))

    def test_no_answer_paths_never_generate(self):
        for scenario, budget, searches, rewrites, reason in [
            ("exhausted", 1, 2, 1, "budget_exhausted"),
            ("duplicate", 1, 1, 1, "duplicate_query"),
            ("retry", 0, 1, 0, "budget_exhausted"),
        ]:
            with self.subTest(scenario=scenario):
                result = self.make_graph(scenario, budget).invoke(REQUEST, CONFIG)
                self.check_calls(searches, rewrites, 0)
                self.assertEqual(result["status"], "no_answer")
                self.assertEqual(result["answer"], INSUFFICIENT)
                self.assertEqual(result["stop_reason"], reason)
                self.assertEqual(result["citations"], [])

    def test_untrusted_and_empty_hits_skip_assessment(self):
        for hits in ([], [{**TARGET, "source_type": "case"},
                          {**TARGET, "source_ref": "mock://different"},
                          {**TARGET, "text": "伪造正文"}]):
            with self.subTest(hits=len(hits)):
                result = self.make_graph(search=lambda *_: hits).invoke(REQUEST, CONFIG)
                self.check_calls(2, 1, 0)
                self.spies["assess"].assert_not_called()
                self.assertEqual(result["status"], "no_answer")
                self.assertEqual(result["retrieved_doc_ids"], [])

    def test_partial_coverage_retains_evidence_and_switches_strategy(self):
        def assess(question, analysis, evidence):
            return Assessment({e["doc_id"]: e["citation_id"] for e in evidence})

        aspects = (OTHER["doc_id"], TARGET["doc_id"])
        graph = self.make_graph(
            analyze=lambda _: Analysis(aspects, "keyword"),
            search=lambda q, _: [OTHER] if q == QUESTION else [TARGET, TARGET],
            assess=assess, rewrite=lambda *_: REWRITTEN,
            generate=lambda *_: "甲[S1]，乙[S2]。",
        )
        result = graph.invoke(REQUEST, CONFIG)
        self.assertEqual([r["strategy"] for r in result["rounds"]], ["keyword", "hybrid"])
        self.assertEqual(self.spies["rewrite"].call_args.args[2], (TARGET["doc_id"],))
        self.assertEqual([r["evidence_count"] for r in result["rounds"]], [1, 2])
        self.assertEqual([c["doc_id"] for c in result["citations"]], list(aspects))

    def test_oversized_evidence_cannot_authorize_generation(self):
        oversized = {**TARGET, "text": TARGET["text"] + "甲" * 3000}
        graph = self.make_graph(
            approved_documents={TARGET["doc_id"]: oversized},
            search=lambda *_: [oversized],
        )
        result = graph.invoke(REQUEST, CONFIG)
        self.assertEqual(result["status"], "no_answer")
        self.assertEqual([r["evidence_count"] for r in result["rounds"]], [0, 0])
        self.spies["assess"].assert_not_called()
        self.check_calls(2, 1, 0)

    def test_conflict_stops_immediately(self):
        graph = self.make_graph(assess=lambda *_: Assessment({}, conflict=True))
        result = graph.invoke(REQUEST, CONFIG)
        self.check_calls(1, 0, 0)
        self.assertEqual(result["stop_reason"], "conflict")

    def test_invalid_rewrite_is_not_searched(self):
        for value in ("   ", "病历号：模拟", "x" * 1001):
            graph = self.make_graph(rewrite=lambda *_: value)
            result = graph.invoke(REQUEST, CONFIG)
            self.check_calls(1, 1, 0)
            self.assertEqual(result["stop_reason"], "invalid_rewrite")

    def test_invalid_citation_discards_draft(self):
        result = self.make_graph("bad-citation").invoke(REQUEST, CONFIG)
        self.check_calls(1, 0, 1)
        self.assertEqual(result["status"], "invalid_citation")
        self.assertEqual(result["answer"], INSUFFICIENT)
        self.assertEqual(result["citations"], [])
        self.assertNotIn("S99", str(result))

    def test_invalid_assessment_is_an_error_not_a_success(self):
        graph = self.make_graph(assess=lambda *_: Assessment({ASPECT: "S99"}))
        with self.assertRaisesRegex(ValueError, "unknown aspect or citation"):
            graph.invoke(REQUEST, CONFIG)
        self.check_calls(1, 0, 0)

    def test_guard_stops_before_any_dependency_call(self):
        graph = self.make_graph()
        for question, public, status in [
            (QUESTION, False, "external_api_blocked"), (QUESTION, 1, "external_api_blocked"),
            ("未审核题", True, "external_api_blocked"), ("病历号：模拟", True, "privacy_blocked"),
            (None, True, "error"), ("", True, "error"),
        ]:
            with self.subTest(question=question, public=public):
                result = graph.invoke({"question": question, "public_only": public}, CONFIG)
                self.assertEqual(result["status"], status)
                self.assertEqual(result["attempts"], 0)
        for spy in self.spies.values():
            spy.assert_not_called()
        disabled = self.make_graph(enabled=False).invoke(REQUEST, CONFIG)
        self.assertEqual(disabled["stop_reason"], "disabled")
        self.check_calls(0, 0, 0)

    def test_requests_cannot_override_or_inherit_state(self):
        graph = self.make_graph()
        forged = dict(REQUEST, attempts=100, query=REWRITTEN, evidence=[TARGET],
                      status="answered", citations=[TARGET])
        first = graph.invoke(forged, CONFIG)
        second = graph.invoke({**REQUEST, "public_only": False}, CONFIG)
        self.assertEqual(first["attempts"], 2)
        self.assertEqual(second["rounds"], [])
        self.assertEqual(second["citations"], [])
        self.assertEqual(second["status"], "external_api_blocked")
        self.check_calls(2, 1, 1)

    def test_rewrite_budget_is_bounded(self):
        for value in (-1, 2, True, 0.5):
            with self.assertRaises(ValueError):
                self.make_graph(max_rewrites=value)
