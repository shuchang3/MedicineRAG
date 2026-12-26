"""Offline P6 safety, evidence, generation, and cost controls."""
import os
import unittest
from unittest.mock import Mock, patch

from agent.tools.rag_tools import RAGTools
from agent.service import AgentService
from rag.agentic import expanded
from rag.agentic.chains import KnowledgeChains
from rag.agentic.p6_local import LocalKnowledge, dataset
from rag.agentic.state import SearchResult
from rag.service import RAGService
from evals.run_p6_live import plan


class P6Tests(unittest.TestCase):
    def setUp(self):
        self.docs, self.questions = dataset()
        self.deps = LocalKnowledge.__new__(LocalKnowledge)
        self.deps.docs = self.docs
        self.deps.questions = frozenset(q["question"] for q in self.questions)
        self.enterContext(patch("rag.agentic.p6_local.RAG_ENABLED", True))

    def fragments(self, ids):
        return [dict(self.docs[k], chunk_id=k+"-0") for k in ids]

    def invoke(self, key, ids, **kwargs):
        q = next(q for q in self.questions if q["query_id"] == key)
        self.deps.search = Mock(return_value=SearchResult(self.fragments(ids), {}))
        return self.deps.run(q["question"], public_only=True, **kwargs)

    def test_private_local_split(self):
        self.assertEqual((len(self.docs), len(self.questions)), (21, 60))
        self.assertTrue(all(x["external_api_allowed"] is False
                            for x in self.questions + list(self.docs.values())))
        service = RAGService()
        self.assertEqual(len(list(plan(service))), 15)
        self.assertTrue(set(service.approved_questions).isdisjoint(self.deps.questions))
        service.approved_documents.update(self.docs)
        with self.assertRaises(ValueError):
            list(plan(service))

    def test_negative_forms_need_both_polarity_and_basis(self):
        for key in ("negative_3", "negative_4", "negative_6", "direct_4"):
            self.assertEqual(self.invoke(key, ["p6_17"])["status"], "no_answer")
            row = self.invoke(key, ["p6_17", "knowledge_002"])
            self.assertEqual(row["status"], "answered")
            self.assertIn("专业评估", row["answer"])
            self.assertEqual(row["citations"][0]["doc_id"], "knowledge_002")

    def test_missing_half_is_insufficient(self):
        for key, ids in [("multi_4", ["knowledge_001"]), ("p6_q26", ["p6_10"]),
                         ("p6_q30", ["p6_02"]), ("multi_6", ["knowledge_002"])]:
            result = self.invoke(key, ids)
            self.assertEqual(result["status"], "no_answer")
            self.assertEqual(result["citations"], [])

    def test_multi_subject_order_and_support(self):
        result = self.invoke("multi_6", ["knowledge_002", "knowledge_001"])
        self.assertEqual(result["status"], "answered")
        self.assertTrue(result["answer"].startswith("普通感冒"))
        self.assertEqual(len(result["citations"]), 2)
        self.assertFalse(expanded.check_extract(result["answer"].replace("无法", "可以"),
                                                result["citations"]))

    def test_same_topic_different_aspect(self):
        self.assertEqual(self.invoke("p6_q03", ["p6_02"])["status"], "no_answer")
        self.assertEqual(self.invoke("p6_q03", ["p6_03"])["status"], "answered")

    def test_no_external_fallback(self):
        self.deps.search = Mock(side_effect=RuntimeError("offline"))
        with patch.dict(os.environ, {"RAG_AGENTIC_ENABLED":"1", "RAG_P6_LOCAL":"1",
                                     "RAG_P6_RERANK":"1"}):
            tools = RAGTools()
        tools._local = self.deps
        q = self.questions[0]["question"]
        self.assertEqual(tools.search_knowledge(q).data["status"], "external_api_blocked")
        with self.assertRaises(RuntimeError):
            tools.search_knowledge(q, public_only=True)
        self.assertIsNone(tools._knowledge)
        self.assertTrue(self.deps.search.call_args.kwargs["rerank"])

    def test_reranker_only_reorders_equal_candidates(self):
        from threading import RLock
        self.deps.lock = RLock()
        retriever = Mock(last_trace={})
        docs = self.fragments(["p6_01", "p6_02"])
        retriever.search.return_value = docs
        rank = retriever.get_reranker.return_value
        rank.rerank.return_value = list(reversed(docs))
        self.deps.searchers = {"hybrid": retriever}
        self.assertEqual(self.deps.search("q", "hybrid").documents, docs)
        rank.rerank.assert_not_called()
        result = self.deps.search("q", "hybrid", True)
        self.assertEqual(result.documents, docs[::-1])
        self.assertEqual(result.trace["rerank_candidates"], 2)
        rank.rerank.side_effect = RuntimeError("missing weights")
        with self.assertRaises(RuntimeError):
            self.deps.search("q", "hybrid", True)

    def test_prompt_profiles(self):
        original = KnowledgeChains().generator.system_prompt
        self.assertEqual(original, KnowledgeChains(profile="grade").generator.system_prompt)
        self.assertIn("必要评估方式", KnowledgeChains(profile="p6").generator.system_prompt)
        with self.assertRaises(ValueError):
            KnowledgeChains(profile="other")

    def test_challenge_is_eval_only(self):
        _, items = dataset(challenge=True)
        challenge = [q for q in items if q["split"] == "challenge"]
        self.assertEqual(len(challenge), 12)
        self.assertFalse(self.deps.questions.intersection(q["question"] for q in challenge))

    def test_main_graph_local_only(self):
        with patch.dict(os.environ, {"RAG_AGENTIC_ENABLED": "1", "RAG_P6_LOCAL": "1",
                                     "RAG_P6_ENABLED": "1"}):
            tools = RAGTools()
            tools._local = self.deps
            agent = AgentService(rag_tools=tools)
        self.deps.search = Mock(return_value=SearchResult(self.fragments(["p6_02", "p6_03"]), {}))
        with patch("openai.resources.chat.completions.Completions.create") as router, \
                patch("rag.agentic.workflow.DeepSeekWorkflow") as cloud:
            events = list(agent.stream("哮喘的表现及常见诱因有哪些？", public_only=True))
            self.assertEqual(events[-1]["status"], "answered")
            self.assertEqual([c["doc_id"] for c in events[-1]["citations"]], ["p6_02", "p6_03"])
            self.assertIn("verify", [e.get("stage") for e in events])
            rejected = list(agent.stream("未审核题", public_only=True))
            self.assertEqual(rejected[-1]["status"], "external_api_blocked")
            router.assert_not_called()
            cloud.assert_not_called()

    def test_agent_uses_enhanced_profile_only_when_selected(self):
        for flag, prompt in [("0", "original"), ("1", "p6")]:
            with patch.dict(os.environ, {"RAG_AGENTIC_ENABLED":"1", "RAG_P6_LOCAL":"0",
                                         "RAG_P6_ENABLED":flag}):
                tools = RAGTools()
            with patch("rag.agentic.workflow.DeepSeekWorkflow") as cloud:
                cloud.return_value.run.return_value = {"status": "no_answer"}
                tools.search_knowledge("普通感冒一般会有哪些症状？", public_only=True)
                factory = cloud.call_args.kwargs["chains_factory"]
                self.assertEqual(factory().generator.system_prompt,
                                 KnowledgeChains(profile=prompt).generator.system_prompt)
