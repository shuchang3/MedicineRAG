"""Explicitly paid comparison on the original three approved documents only."""
import argparse
from datetime import datetime
import json
import os
from time import perf_counter

from langsmith import tracing_context
from evals.p5_experiments import scoped_service, TimedStream
from evals.run_agentic_rag import APPROVED, CORPUS, RESULTS, digest, questions, record
from rag.agentic.chains import KnowledgeChains
from rag.agentic.workflow import DeepSeekWorkflow
from rag.config import (DEEPSEEK_BASE_URL, DEEPSEEK_MODEL, RAG_ENABLED, RAG_ALLOW_FREE_TEXT,
                        POSTGRES_CONFIG, RAG_METHOD, INDEX_VERSION)
from rag.service import RAGService

PROFILES = {"P5": "original", "G": "grade", "P6": "p6"}


def plan(service):
    if (set(service.approved_documents) != {"knowledge_001", "knowledge_002", "knowledge_003"}
            or service.retriever.collection != "knowledge_v1"):
        raise ValueError("Expected the original approved knowledge service")
    for i, item in enumerate(questions("live", service)):
        for scenario, arms in [("normal", ["P5", "G", "P6"]), ("withheld", ["P5", "P6"])]:
            offset = i % len(arms)
            for arm in arms[offset:] + arms[:offset]:
                yield 0, item, scenario, arm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-only", required=True, action="store_true")
    parser.parse_args()
    if not (RAG_ENABLED and not RAG_ALLOW_FREE_TEXT and RAG_METHOD == "hybrid"
            and POSTGRES_CONFIG["host"] in ("127.0.0.1", "localhost", "::1")
            and DEEPSEEK_BASE_URL.rstrip("/") in ("https://api.deepseek.com", "https://api.deepseek.com/v1")
            and os.getenv("DEEPSEEK_API_KEY")):
        parser.error("Check local DB, public-only mode and official DeepSeek endpoint/key")
    os.environ["PGOPTIONS"] = "-c default_transaction_read_only=on"
    service = RAGService()
    jobs = list(plan(service))
    start = perf_counter()
    hits = service.retriever.search(jobs[0][1]["question"], top_k=5)
    evidence = service.context_builder.build(hits, service.approved_documents)
    if {e["doc_id"] for e in evidence} != set(service.approved_documents):
        raise RuntimeError("Incomplete original index")
    meta = dict(jobs=len(jobs), repeat=1, model=DEEPSEEK_MODEL, collection="knowledge_v1",
                index=INDEX_VERSION, top_k=5, warmup_ms=round((perf_counter()-start)*1000, 3),
                corpus_sha256=digest(CORPUS), questions_sha256=digest(APPROVED))
    out = RESULTS / ("p6_live_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True)
    print(out)
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    with (out / "rows.jsonl").open("x", encoding="utf-8") as f:
        for job in jobs:
            _, item, scenario, arm = job
            excluded = item["relevant_doc_ids"] if scenario == "withheld" else ()
            scoped = scoped_service(service, excluded)
            start = perf_counter()
            chains = KnowledgeChains(profile=PROFILES[arm])
            timer = TimedStream(chains.generator, start)
            chains.generator = timer
            flow = DeepSeekWorkflow(scoped, chains_factory=lambda: chains)
            result = flow.run(item["question"], public_only=True)
            result.update(calls=chains.calls, total_seconds=perf_counter()-start,
                          first_token_seconds=timer.first)
            row = record(job, result)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(item["query_id"], scenario, arm, row["status"], row["total_ms"])
            if row["status"] == "error":
                raise RuntimeError(row["stop"])


if __name__ == "__main__":
    with tracing_context(enabled=False):
        main()
