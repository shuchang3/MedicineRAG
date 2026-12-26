"""Offline P5 main-graph stream regression and optional paired timing probe."""
import os
from time import perf_counter
import unittest
from unittest.mock import Mock, patch

from agent.service import AgentService
from agent.tools.rag_tools import RAGTools
from evals.p5_report import avg, percentile
from rag.agentic.demo import QUESTION, TARGET, mock_dependencies
from rag.agentic.workflow import DeepSeekWorkflow


class KnowledgeStreamTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"RAG_AGENTIC_ENABLED": "1",
                          "RAG_RETRY_DEMO": "0"}))
        self.tools = RAGTools()
        self.agent = AgentService(rag_tools=self.tools)
        self.router = self.enterContext(patch("openai.resources.chat.completions.Completions.create",
                                              side_effect=AssertionError("External router")))
        deps = mock_dependencies("retry")
        self.chains = Mock(calls=[], assess=Mock(wraps=deps.assess),
                           generate=Mock(wraps=deps.generate), check_support=Mock(return_value=True))
        self.flow = DeepSeekWorkflow(self.tools.knowledge_service, chains_factory=lambda: self.chains)
        self.flow.base = deps
        self.enterContext(patch("rag.agentic.workflow.DeepSeekWorkflow", return_value=self.flow))

    def tearDown(self):
        self.router.assert_not_called()

    def collect(self):
        start = perf_counter()
        events = [(event, (perf_counter() - start) * 1000)
                  for event in self.agent.stream(QUESTION, public_only=True)]
        self.assertEqual(sum(e["type"] in ("done", "error") for e, _ in events), 1)
        for event, _ in events[:-1]:
            self.assertEqual(event["type"], "status")
            self.assertNotIn(TARGET["text"], str(event))
        return events

    def test_timeout_then_new_request(self):
        self.chains.assess.side_effect = TimeoutError("model timeout")
        events = self.collect()
        self.assertEqual(events[-1][0]["type"], "error")
        self.chains.generate.assert_not_called()
        self.chains.assess.side_effect = None
        events = self.collect()
        self.assertEqual(events[-1][0]["status"], "answered")
        self.assertEqual([e["attempt"] for e, _ in events if e.get("stage") == "retrieve"], [1, 2])

    def test_close_then_fresh_stream(self):
        stream = self.agent.stream(QUESTION, public_only=True)
        self.assertEqual(next(e for e in stream if e.get("stage"))["stage"], "analyze")
        stream.close()
        self.chains.check_support.return_value = False
        events = self.collect()
        self.assertEqual(events[-1][0]["status"], "invalid_citation")
        self.assertEqual(events[-1][0]["citations"], [])
        self.assertNotIn(TARGET["text"], str(events))

    def test_main_graph_overhead(self):
        # Same fixture in both paths. Alternate order and discard the warm-up pair.
        n = int(os.getenv("P5_TIMING_PAIRS", "1"))
        self.assertTrue(1 <= n <= 1000)
        samples = []
        for idx in range(n + 1):
            pair = {}
            for path in (("agent", "direct") if idx % 2 else ("direct", "agent")):
                if path == "direct":
                    start = perf_counter()
                    result = self.flow.run(QUESTION, public_only=True)
                    pair[path] = (perf_counter() - start) * 1000
                else:
                    events = self.collect()
                    result, pair[path] = events[-1]
                    pair["first_stage"] = next(ms for e, ms in events if e.get("stage"))
                self.assertEqual(result["status"], "answered")
                self.assertEqual(result["citations"][0]["doc_id"], "knowledge_002")
            pair["overhead"] = pair["agent"] - pair["direct"]
            if idx:
                samples.append(pair)
        if n > 1:
            print("mock retry path ms, pairs", n)
            for k in ("first_stage", "direct", "agent", "overhead"):
                values = [s[k] for s in samples]
                print(k, "mean", avg(values), "p50", round(percentile(values, .5), 3),
                      "p95", round(percentile(values, .95), 3))
