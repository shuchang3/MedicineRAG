"""P5 reproducible local and explicitly opt-in live RAG ablations."""
import argparse
import hashlib
import json
import os
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from langsmith import tracing_context

from evals.p5_experiments import local_graph, run_live
from rag.agentic.retrieval import local_dependencies
from rag.config import (DEEPSEEK_BASE_URL, DEEPSEEK_MODEL, INDEX_VERSION, POSTGRES_CONFIG,
                        RAG_ALLOW_FREE_TEXT, RAG_ENABLED, RAG_METHOD, RAG_TOP_K)
from rag.service import RAGService, ROOT, load_jsonl

DATA = ROOT / "evals/datasets"
APPROVED = DATA / "generation_questions.jsonl"
CORPUS = DATA / "knowledge_corpus.jsonl"
LOCAL = DATA / "p5_local.jsonl"
RESULTS = ROOT / "evals/results"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def schedule(items, suite, repeat):
    for rep in range(repeat):
        for i, item in enumerate(items):
            if suite == "local":
                groups = [("local", ["B", "C", "D0", "R", "K", "D"])]
            elif suite == "smoke":
                groups = [("normal", ["A", "D"])]
            else:
                groups = [("normal", ["A", "V", "B", "C", "D"]),
                          ("withheld", ["A", "V", "B", "D"])]
                if item["query_id"] == "q_gen_001":
                    groups.append(("narrow", ["D0", "R", "D"]))
            for scenario, arms in groups:
                # Offset the order across questions and repetitions.
                offset = (i + rep) % len(arms)
                for arm in arms[offset:] + arms[:offset]:
                    yield rep, item, scenario, arm


def questions(suite, service):
    if suite == "local":
        items = load_jsonl(LOCAL)
        if not items or any(q.get("external_api_allowed") is not False for q in items):
            raise ValueError("P5 local data must be marked local-only")
    else:
        items = [q for q in load_jsonl(APPROVED) if q.get("category") == "knowledge"
                 and q.get("external_api_allowed") is True and q["question"] in service.approved_questions
                 and q["query_id"] in {"q_gen_001", "q_gen_002", "q_gen_003"}]
        if len(items) != 3:
            raise ValueError("Expected the three approved P3 questions")
        if suite == "smoke":
            items = [q for q in items if q["query_id"] == "q_gen_001"]
    if len({q["query_id"] for q in items}) != len(items):
        raise ValueError("Duplicate query ID")
    for q in items:
        if not set(q["relevant_doc_ids"]) <= service.approved_documents.keys():
            raise ValueError("Unknown gold document")
    return items


def record(job, result):
    rep, item, scenario, arm = job
    rounds = result.get("rounds", [])
    return {
        "rep": rep, "query_id": item["query_id"], "split": item["split"],
        "category": item["category"], "scenario": scenario, "arm": arm,
        "gold": [] if scenario == "withheld" else item["relevant_doc_ids"],
        "status": result["status"], "stop": result.get("stop_reason", result["status"]),
        "cited": list(dict.fromkeys(c["doc_id"] for c in result.get("citations", []))),
        "answer": result.get("answer", "") if result["status"] == "answered" else "",
        "rounds": rounds, "calls": result.get("calls", []),
        "retrieval_ms": round(result["retrieval_seconds"] * 1000, 3)
                        if "retrieval_seconds" in result else None,
        "total_ms": round(result["total_seconds"] * 1000, 3),
        "first_token_ms": round(result["first_token_seconds"] * 1000, 3)
                          if result.get("first_token_seconds") is not None else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("local", "smoke", "live"), default="local")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--public-only", action="store_true", help="Opt in to paid DeepSeek calls")
    args = parser.parse_args()
    if not 1 <= args.repeat <= 10:
        parser.error("repeat must be 1..10")
    if not RAG_ENABLED or RAG_METHOD != "hybrid" or RAG_ALLOW_FREE_TEXT:
        parser.error("Use RAG_ENABLED=1 RAG_METHOD=hybrid RAG_ALLOW_FREE_TEXT=0")
    if POSTGRES_CONFIG["host"] not in ("127.0.0.1", "localhost", "::1"):
        parser.error("Expected local pgvector")
    if args.suite != "local" and not (
        args.public_only and os.getenv("DEEPSEEK_API_KEY")
        and DEEPSEEK_BASE_URL.rstrip("/") in ("https://api.deepseek.com", "https://api.deepseek.com/v1")
    ):
        parser.error("Paid suite requires --public-only and the configured DeepSeek endpoint/key")
    os.environ["PGOPTIONS"] = "-c default_transaction_read_only=on"
    service = RAGService()
    items = questions(args.suite, service)
    jobs = list(schedule(items, args.suite, args.repeat))
    local = None
    if args.suite == "local":
        local = replace(local_dependencies(service),
                        approved_questions=frozenset(q["question"] for q in items))
    directory = RESULTS / ("p5_" + args.suite + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    directory.mkdir(parents=True)
    print("Output", directory.relative_to(ROOT), "jobs", len(jobs), flush=True)
    start = perf_counter()
    # Warm up model, keyword tokenizer and both database paths. Do not pre-call the API.
    hits = service.retriever.search("普通感冒一般会有哪些症状？", top_k=RAG_TOP_K)
    evidence = service.context_builder.build(hits, service.approved_documents)
    if {e["doc_id"] for e in evidence} != set(service.approved_documents):
        raise RuntimeError("Expected the three approved documents in the warm-up search")
    meta = {"suite": args.suite, "repeat": args.repeat, "jobs": len(jobs),
            "utc": datetime.now(timezone.utc).isoformat(), "index": INDEX_VERSION,
            "warmup_ms": round((perf_counter() - start) * 1000, 3),
            "model": DEEPSEEK_MODEL if local is None else "P2 local rules",
            "top_k": RAG_TOP_K, "collection": "knowledge_v1",
            "corpus_sha256": digest(CORPUS), "questions_sha256": digest(LOCAL if local else APPROVED),
            "code": {str(p.relative_to(ROOT)): digest(p) for p in
                     [*sorted((ROOT / "rag/agentic").glob("*.py")), ROOT / "rag/generation.py",
                      ROOT / "rag/service.py", ROOT / "rag/query_rewrite.py",
                      ROOT / "evals/p5_experiments.py", Path(__file__).resolve()]}}
    (directory / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    errors = 0
    with tracing_context(enabled=False), (directory / "rows.jsonl").open("x", encoding="utf-8") as out:
        for n, job in enumerate(jobs, 1):
            _, item, scenario, arm = job
            start = perf_counter()
            try:
                if local is not None:
                    result = local_graph(local, arm, item["question"])
                else:
                    result = run_live(service, item["question"], arm, narrow=scenario == "narrow",
                                      excluded=item["relevant_doc_ids"] if scenario == "withheld" else ())
            except Exception as exc:
                result = {"status": "error", "stop_reason": type(exc).__name__,
                          "total_seconds": perf_counter() - start}
            row = record(job, result)
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            if row["status"] == "error":
                errors += 1
            if local is None or n % 12 == 0 or row["status"] == "error":
                print(n, item["query_id"], scenario, arm, row["status"], row["stop"],
                      row["total_ms"], "ms", flush=True)
            if errors >= 3:
                raise SystemExit("Three failures; stopped. Partial rows retained.")
    if errors:
        raise SystemExit("Errors recorded. Review failed rows before interpretation.")


if __name__ == "__main__":
    main()
