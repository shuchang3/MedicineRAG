"""P5 experiment adapters. No changes to production graph or the database."""
import copy
from dataclasses import replace
from time import perf_counter

from rag.agentic.chains import KnowledgeChains
from rag.agentic.graph import build_knowledge_graph
from rag.agentic.retrieval import local_dependencies
from rag.agentic.workflow import DeepSeekWorkflow
from rag.config import RAG_TOP_K
from rag.safety import INSUFFICIENT


class TimedStream:
    def __init__(self, generator, start):
        self.generator = generator
        self.start = start
        self.first = None
        self.calls = []

    def stream(self, question, evidence):
        start = perf_counter()
        try:
            for piece in self.generator.stream(question, evidence):
                if self.first is None:
                    self.first = perf_counter() - self.start
                yield piece
        finally:
            self.calls.append({"stage": "generate", "seconds": perf_counter() - start})


def scoped_service(service, excluded):
    # Simulate missing information by excluding documents at the approval boundary.
    # Never mutate the shared service, retriever, corpus or external allowlist.
    scoped = copy.copy(service)
    scoped.approved_documents = {k: v for k, v in service.approved_documents.items()
                                 if k not in excluded}
    return scoped


def legacy(service, question, timing):
    service.generator = timing
    final = next(ev for ev in service.stream(question, public_only=True)
                 if ev["type"] in ("done", "error"))
    if final["type"] == "error":
        raise RuntimeError("Baseline failed")
    ids = [i for i in final["retrieved_doc_ids"] if i in service.approved_documents]
    return {**final, "calls": timing.calls, "rounds": [
        {"strategy": "hybrid", "seconds": final["retrieval_seconds"], "evidence_doc_ids": ids}
    ]}


def verify_only(service, question, chains):
    """V matches B's generation and verification, with no pre-generation grading."""
    deps = local_dependencies(service)
    start = perf_counter()
    hits = deps.search(question, "hybrid").documents[:RAG_TOP_K]
    duration = perf_counter() - start
    evidence = service.context_builder.build(hits, deps.approved_documents)
    status, answer, refs = "no_answer", INSUFFICIENT, []
    if evidence:
        draft = chains.generate(question, evidence)
        status, answer, refs = service.finalize(draft, evidence)
        if status == "answered" and not chains.check_support(answer, refs):
            status, answer, refs = "invalid_citation", INSUFFICIENT, []
    return {"calls": chains.calls, "answer": answer, "status": status, "citations": refs,
            "retrieval_seconds": duration, "rounds": [
                {"strategy": "hybrid", "seconds": duration,
                 "evidence_doc_ids": [e["doc_id"] for e in evidence]}
            ]}


def configure(base, arm, question):
    """B/C fix the initial strategy. R repeats the original query on retry.
    K applies the new query without changing the first-round retriever.
    """
    if arm in ("B", "C"):
        return replace(base, analyze=lambda q: replace(base.analyze(q), initial_strategy="hybrid"))
    if arm not in ("R", "K"):
        return base
    first = base.analyze(question).initial_strategy

    def counterfactual(query, method):
        if query != question and method == "hybrid":
            if arm == "R":
                query = question
            else:
                method = first
        return base.search(query, method)

    return replace(base, search=counterfactual)


def run_live(service, question, arm, *, excluded=(), narrow=False):
    if arm not in ("A", "V", "B", "C", "D", "D0", "R"):
        raise ValueError("Unknown live arm")
    if question not in service.approved_questions or service.guard.check_input(question):
        raise PermissionError("Only approved public questions can enter live evaluation")
    scoped = scoped_service(service, excluded)
    start = perf_counter()
    if arm == "A":
        timing = TimedStream(scoped.generator, start)
        result = legacy(scoped, question, timing)
    else:
        chains = KnowledgeChains()
        timing = TimedStream(chains.generator, start)
        chains.generator = timing
        if arm == "V":
            result = verify_only(scoped, question, chains)
        else:
            flow = DeepSeekWorkflow(scoped, chains_factory=lambda: chains, retry_demo=narrow)
            flow.base = configure(flow.base, arm, question)
            result = flow.run(question, public_only=True, max_rewrites=int(arm not in ("B", "D0")))
            if result["status"] == "error":
                result["calls"] = chains.calls
    result.update(first_token_seconds=timing.first, total_seconds=perf_counter() - start)
    return result


def local_graph(deps, arm, question):
    # P2 local rules and extractive output only; never attach the DeepSeek chains.
    local = configure(deps, arm, question)
    graph = build_knowledge_graph(local, max_rewrites=int(arm not in ("B", "D0")))
    start = perf_counter()
    result = graph.invoke({"question": question, "public_only": True},
                          config={"recursion_limit": 24})
    result.update(total_seconds=perf_counter() - start, calls=[])
    # K is implemented as a search adapter. Report the actual method in the log.
    if arm == "K" and len(result["rounds"]) > 1:
        result["rounds"][-1]["strategy"] = result["rounds"][0]["strategy"]
    return result
