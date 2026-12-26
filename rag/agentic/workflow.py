"""P3 entry point. Only return a verified final answer or a safe failure."""
from dataclasses import replace
from time import perf_counter

from langsmith import tracing_context

from rag.safety import DISCLAIMER
from rag.service import RAGService

from .chains import KnowledgeChains
from .graph import build_knowledge_graph
from .retrieval import local_dependencies


class DeepSeekWorkflow:
    def __init__(self, service: RAGService, *, chains_factory=KnowledgeChains, retry_demo=False):
        self.base = replace(local_dependencies(service), retry_demo=retry_demo)
        self.chains_factory = chains_factory

    def run(self, question, *, public_only=False, max_rewrites=1, progress=None):
        start = perf_counter()
        # Model timings, prompts and intermediate states belong to a single request.
        with tracing_context(enabled=False):
            chains = self.chains_factory()
            deps = replace(self.base, assess=chains.assess, generate=chains.generate,
                           check_support=chains.check_support, progress=progress)
            graph = build_knowledge_graph(deps, max_rewrites=max_rewrites)
            try:
                result = graph.invoke(
                    {"question": question, "public_only": public_only},
                    config={"recursion_limit": 24},
                )
            except Exception as exc:
                # Parser and SDK exceptions can include complete prompts or responses.
                result = {
                    "status": "error", "stop_reason": type(exc).__name__,
                    "answer": "知识问答或校验失败，未发布生成内容。", "citations": [],
                    "error_code": getattr(exc, "status_code", None),
                }
        return {**result, "calls": chains.calls, "disclaimer": DISCLAIMER,
                "total_seconds": perf_counter() - start}
