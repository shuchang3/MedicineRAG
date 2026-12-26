"""Knowledge nodes. External operations are supplied by the caller."""
import re
import time
import unicodedata

from rag.config import RAG_TOP_K
from rag.context import ContextBuilder
from rag.safety import INSUFFICIENT, SafetyGuard
from rag.validation import finalize_answer

from .state import Assessment, KnowledgeDeps, KnowledgeState, SearchResult


def normalized(query: str) -> str:
    text = unicodedata.normalize("NFKC", query).casefold()
    return re.sub(r"\s+", "", text).rstrip("。.!?")


class KnowledgeNodes:
    def __init__(self, deps: KnowledgeDeps):
        self.deps = deps
        self.guard = SafetyGuard()
        self.context = ContextBuilder()

    def notify(self, stage, message, attempt=0):
        if self.deps.progress is not None:
            self.deps.progress({"type": "status", "stage": stage,
                                "attempt": attempt, "message": message})

    def admit(self, state: KnowledgeState):
        initial = {
            "attempts": 0, "rounds": [], "retrieval_seconds": 0.0,
            "retrieved_doc_ids": [], "citations": [], "evidence": [],
            "seen_queries": [], "stop_reason": "", "status": "", "answer": "",
        }
        raw = state.get("question")
        question = raw.strip() if isinstance(raw, str) else ""
        if not question or len(question) > 1000 or not normalized(question):
            return {**initial, "status": "error", "stop_reason": "invalid_input",
                    "answer": "请输入有效的问题。"}
        blocked = self.guard.check_knowledge_request(
            question, enabled=self.deps.enabled, public_only=state.get("public_only"),
            approved_questions=self.deps.approved_questions,
        )
        if blocked:
            reason = {"error": "disabled", "external_api_blocked": "not_authorized"}
            return {**initial, **blocked,
                    "stop_reason": reason.get(blocked["status"], blocked["status"])}
        return {**initial, "original_question": question, "query": question}

    def analyze(self, state: KnowledgeState):
        self.notify("analyze", "分析问题与检索策略")
        analysis = self.deps.analyze(state["original_question"])
        if (not analysis.aspects or not all(analysis.aspects)
                or analysis.initial_strategy not in ("keyword", "hybrid")):
            raise ValueError("Invalid question analysis")
        # Controlled experiment shared by the CLI and the opt-in web demo.
        # Only narrow the local first search. Model calls always use the original.
        if self.deps.retry_demo and state["original_question"] == "普通感冒一般会有哪些症状？":
            return {"analysis": analysis, "query": "症状"}
        return {"analysis": analysis}

    def select_strategy(self, state: KnowledgeState):
        strategy = "hybrid" if state["attempts"] else state["analysis"].initial_strategy
        return {"strategy": strategy}

    def retrieve(self, state: KnowledgeState):
        attempt = state["attempts"] + 1
        mode = "关键词" if state["strategy"] == "keyword" else "向量与关键词混合"
        label = "检索" if attempt == 1 else "重新检索"
        if attempt == 1 and state["query"] != state["original_question"]:
            mode = "演示模式，仅检索「症状」"
        self.notify("retrieve", f"第 {attempt} 轮{label} · {mode}", attempt)
        start = time.perf_counter()
        result = self.deps.search(state["query"], state["strategy"])
        duration = time.perf_counter() - start
        if isinstance(result, list):  # Lightweight test retrievers.
            result = SearchResult(result, {})
        hits = result.documents[:RAG_TOP_K]

        # Carry only previously supported fragments. Rebuild the citation map
        # after merging so that references always belong to this round.
        prior = state.get("assessment")
        used = set(prior.supports.values()) if prior else set()
        retained = [
            {**item, "source_type": "knowledge"} for item in state["evidence"]
            if item["citation_id"] in used
        ]
        evidence = self.context.build(retained + hits, self.deps.approved_documents)[:RAG_TOP_K]
        current = {
            "attempt": attempt, "strategy": state["strategy"], "candidates": len(hits),
            "evidence_count": len(evidence), "missing_count": 0, "seconds": duration,
            "trace": result.trace, "evidence_doc_ids": [e["doc_id"] for e in evidence],
        }
        return {
            "attempts": attempt, "evidence": evidence,
            "retrieved_doc_ids": list(dict.fromkeys(
                state["retrieved_doc_ids"] + [item["doc_id"] for item in evidence]
            )),
            "rounds": [*state["rounds"], current],
            "seen_queries": [*state["seen_queries"], normalized(state["query"])],
            "retrieval_seconds": state["retrieval_seconds"] + duration,
        }

    def assess(self, state: KnowledgeState):
        analysis, evidence = state["analysis"], state["evidence"]
        attempt = state["attempts"]
        self.notify("assess", f"判断证据是否充分 · 已审核 {len(evidence)} 条片段", attempt)
        result = self.deps.assess(
            state["original_question"], analysis, evidence
        ) if evidence else Assessment({})
        valid_ids = {item["citation_id"] for item in evidence}
        if (not set(result.supports).issubset(analysis.aspects)
                or not set(result.supports.values()).issubset(valid_ids)):
            raise ValueError("Assessment refers to an unknown aspect or citation")
        missing = tuple(a for a in analysis.aspects if a not in result.supports)
        verdict = "证据存在冲突" if result.conflict else (
            f"证据不足 · 仍缺 {len(missing)} 项" if missing else "证据充分"
        )
        self.notify("assess", f"第 {attempt} 轮{verdict} · {len(evidence)} 条片段", attempt)
        rounds = state["rounds"]
        return {
            "assessment": result, "missing_aspects": missing,
            "rounds": [*rounds[:-1], {**rounds[-1], "missing_count": len(missing)}],
        }

    def rewrite(self, state: KnowledgeState):
        query = self.deps.rewrite(
            state["original_question"], state["analysis"], state["missing_aspects"]
        ).strip()
        key = normalized(query)
        if not key or len(query) > 1000 or self.guard.check_input(query):
            return {"stop_reason": "invalid_rewrite"}
        if key in state["seen_queries"]:
            return {"stop_reason": "duplicate_query"}
        self.notify("rewrite", f"查询改写为「{query}」", state["attempts"])
        return {"query": query}

    def generate(self, state: KnowledgeState):
        self.notify("generate", "根据已选证据生成回答")
        supported = set(state["assessment"].supports.values())
        evidence = [e for e in state["evidence"] if e["citation_id"] in supported]
        return {"draft": self.deps.generate(state["original_question"], evidence),
                "evidence": evidence}

    def verify(self, state: KnowledgeState):
        self.notify("verify", "校验引用编号与逐句证据支持度")
        status, answer, citations = finalize_answer(state["draft"], state["evidence"], self.guard)
        if status == "answered" and self.deps.check_support is not None:
            if self.deps.check_support(answer, citations) is not True:
                status, answer, citations = "invalid_citation", INSUFFICIENT, []
        return {"status": status, "answer": answer, "citations": citations,
                "stop_reason": status, "draft": ""}

    def abstain(self, state: KnowledgeState):
        reason = state["stop_reason"] or (
            "conflict" if state["assessment"].conflict else "budget_exhausted"
        )
        return {"status": "no_answer", "answer": INSUFFICIENT,
                "citations": [], "stop_reason": reason}
