"""Offline controls for the ablation harness. Never invokes a real model."""
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from langsmith import tracing_context

from evals.p5_experiments import configure, local_graph, run_live, scoped_service
from evals.p5_report import aggregate, contrasts, detail, percentile, report
from evals.run_agentic_rag import questions, record, schedule
from rag.agentic.demo import QUESTION, mock_dependencies
from rag.agentic.state import Analysis
from rag.service import RAGService


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(tracing_context(enabled=False))
        self.service = RAGService()

    def test_local_questions_are_held_apart(self):
        items = questions("local", self.service)
        self.assertEqual(len(items), 30)
        self.assertEqual(sum(item["split"] == "test" for item in items), 10)
        self.assertEqual(len({item["question"] for item in items}), len(items))
        self.assertTrue(all(q["external_api_allowed"] is False for q in items))
        self.assertEqual(len(list(schedule(items, "local", 2))), 360)
        with patch("evals.p5_experiments.KnowledgeChains") as chains:
            with self.assertRaises(PermissionError):
                run_live(self.service, items[0]["question"], "V")
            chains.assert_not_called()

    def test_paid_plan_is_explicit_and_balanced(self):
        items = questions("live", self.service)
        jobs = list(schedule(items, "live", 1))
        self.assertEqual(len(jobs), 30)
        self.assertEqual([a for _, _, s, a in jobs if s == "narrow"], ["D0", "R", "D"])
        self.assertEqual(len(list(schedule(questions("smoke", self.service), "smoke", 1))), 2)

    def test_withholding_does_not_change_production_state(self):
        masked = scoped_service(self.service, ["knowledge_001"])
        self.assertNotIn("knowledge_001", masked.approved_documents)
        self.assertIn("knowledge_001", self.service.approved_documents)
        self.assertIs(masked.retriever, self.service.retriever)

    def test_independent_query_and_strategy_controls(self):
        base = mock_dependencies("retry")
        spy = Mock(return_value=[])
        base = replace(base, search=spy, analyze=lambda _: Analysis(("a",), "keyword"))
        self.assertEqual(configure(base, "C", QUESTION).analyze(QUESTION).initial_strategy, "hybrid")
        for arm, expected in [("R", (QUESTION, "hybrid")), ("K", ("new", "keyword")),
                              ("D", ("new", "hybrid"))]:
            deps = configure(base, arm, QUESTION)
            deps.search("症状", "keyword")
            spy.assert_called_with("症状", "keyword")
            deps.search("new", "hybrid")
            spy.assert_called_with(*expected)

    def test_graph_budget_and_recovery(self):
        base = mock_dependencies("retry")
        one = local_graph(base, "D0", QUESTION)
        two = local_graph(base, "D", QUESTION)
        raw = local_graph(base, "R", QUESTION)
        self.assertEqual((one["attempts"], one["status"]), (1, "no_answer"))
        self.assertEqual((two["attempts"], two["status"]), (2, "answered"))
        self.assertEqual((raw["attempts"], raw["status"]), (2, "no_answer"))
        self.assertFalse(two["calls"])

    def row(self, arm="D", gold=("a",), cited=("a",), status="answered"):
        item = dict(query_id="fixture", category="fixture", relevant_doc_ids=list(gold), split="dev")
        result = dict(rounds=[dict(evidence_doc_ids=["a"], strategy="keyword"),
                              dict(evidence_doc_ids=["b"], strategy="hybrid")],
                      calls=[], status=status, citations=[dict(doc_id=c) for c in cited],
                      answer="ok", total_seconds=1, retrieval_seconds=0.1)
        return record((0, item, "local", arm), result)

    def test_final_recall_uses_last_round_not_union(self):
        row = detail(self.row(gold=("a","b"), cited=("b",)))
        self.assertEqual(row["recall5"], 0.5)
        self.assertEqual(row["final_complete"], 0)
        self.assertEqual(row["correct"], 0)

    def test_errors_are_not_correct_refusals(self):
        rows = [detail(self.row(gold=(), cited=(), status=s)) for s in ("error", "no_answer")]
        totals = aggregate(rows)
        self.assertEqual((totals["correct_refusal"], totals["errors"]), (1, 1))
        self.assertIsNone(totals["recall5"])
        self.assertIsNone(totals["citation_precision"])
        self.assertIsNone(totals["avg_first_token_ms"])

    def test_two_missing_points_are_not_counted_as_full_coverage(self):
        row = self.row()
        row.update(query_id="q_gen_002", answer="没有不舒服不能说明没有高血压[S1]。")
        scored = detail(row)
        self.assertEqual((scored["points_hit"], scored["points"]), (1, 3))

    def test_paired_comparison_requires_matching_query_ids(self):
        a = detail(self.row(arm="A", cited=(), status="no_answer"))
        b = detail(self.row(arm="D"))
        pairs = []
        delta, = contrasts([a, b], pairs)
        self.assertEqual(delta["gains"], 1)
        self.assertEqual(pairs[0]["delta_correct"], 1)
        self.assertEqual(pairs[0]["before_status"], "no_answer")
        with self.assertRaises(ValueError):
            contrasts([a, b, b])
        with self.assertRaises(ValueError):
            contrasts([a, {**b, "query_id": "other"}])
        self.assertEqual(percentile([10, 20, 30], 0.95), 30)

    def test_refuse_duplicate_or_incomplete_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "meta.json").write_text('{"jobs":2}')
            for count in (1, 2):
                (folder / "rows.jsonl").write_text((json.dumps(self.row()) + "\n") * count)
                with self.assertRaises(ValueError):
                    report(folder)
