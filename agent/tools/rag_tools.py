import os
import time
from threading import RLock

from agent.contracts import ToolResult


from rag.service import RAGService



class RAGTools:

    def __init__(self):
        self.agentic_enabled = os.getenv("RAG_AGENTIC_ENABLED", "1") == "1"
        self.retry_demo = os.getenv("RAG_RETRY_DEMO", "0") == "1"
        self.p6_enabled = os.getenv("RAG_P6_ENABLED", "0") == "1"
        self.local_mode = os.getenv("RAG_P6_LOCAL", "0") == "1"
        self.local_rerank = os.getenv("RAG_P6_RERANK", "0") == "1"
        self._local = None
        self._knowledge = None
        self._lock = RLock()

    @property
    def knowledge_service(self):
        with self._lock:
            if self._knowledge is None:
                self._knowledge = RAGService()

            return self._knowledge

    def approved_questions(self):
        if self.agentic_enabled and self.local_mode:
            return self.local_service.questions
        return self.knowledge_service.approved_questions

    @property
    def local_service(self):
        with self._lock:
            if self._local is None:
                from rag.agentic.p6_local import LocalKnowledge
                self._local = LocalKnowledge()
            return self._local

    def search_knowledge(
        self, question, public_only=False, *, progress=None
    ):

        start = time.perf_counter()

        if self.agentic_enabled and self.local_mode:
            from rag.safety import DISCLAIMER
            arm = "P6R" if self.local_rerank else "P6"
            final = self.local_service.run(question, arm, public_only=public_only, progress=progress)
            failed = final["status"] == "error"
            return ToolResult(
                tool_name="search_knowledge", ok=not failed,
                data=None if failed else {**final, "disclaimer": DISCLAIMER},
                error_code="RAG_FAILED" if failed else None,
                error_message=final["answer"] if failed else None,
                latency_ms=(time.perf_counter() - start) * 1000,
            )

        if self.agentic_enabled:
            from rag.agentic.workflow import DeepSeekWorkflow

            from rag.agentic.chains import KnowledgeChains
            profile = "p6" if self.p6_enabled else "original"
            workflow = DeepSeekWorkflow(
                self.knowledge_service, retry_demo=self.retry_demo,
                chains_factory=lambda: KnowledgeChains(profile=profile),
            )
            final = workflow.run(question, public_only=public_only, progress=progress)
            failed = final["status"] == "error"
            return ToolResult(
                tool_name="search_knowledge", ok=not failed,
                data=None if failed else final,
                error_code="RAG_FAILED" if failed else None,
                error_message=final["answer"] if failed else None,
                latency_ms=(time.perf_counter() - start) * 1000,
            )

        final = None

        for event in self.knowledge_service.stream(
            question,
            public_only=public_only,
        ):
            if event["type"] in {"done", "error"}:
                final = event

        elapsed = (time.perf_counter() - start) * 1000

        if final is None or final["type"] == "error":
            return ToolResult(
                tool_name="search_knowledge",
                ok=False,
                error_code="RAG_FAILED",
                error_message="知识问答执行失败",
                latency_ms=elapsed,
            )

        return ToolResult(
            tool_name="search_knowledge",
            ok=True,
            data=final,
            latency_ms=elapsed,
        )
