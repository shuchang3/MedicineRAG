"""Measure the existing P5 rules, P6 and top-5 cross-encoder reranking."""
import argparse
import json
import os
from datetime import datetime
from time import perf_counter

from langsmith import tracing_context

from rag.agentic.p6_local import CORPUS, QUESTIONS, CHALLENGE, COLLECTION, LocalKnowledge, dataset
from rag.config import INDEX_VERSION, RAG_ENABLED
from evals.run_agentic_rag import digest, record, RESULTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ask", help="One exact local question from p6_questions.jsonl")
    parser.add_argument("--arm", choices=["P5", "P6", "P6R"], default="P6")
    parser.add_argument("--repeat", type=int, choices=range(1, 6), default=1)
    args = parser.parse_args()
    if not RAG_ENABLED:
        parser.error("Set RAG_ENABLED=1")
    os.environ["PGOPTIONS"] = "-c default_transaction_read_only=on"
    local = LocalKnowledge(challenge=True)
    if args.ask:
        if args.ask not in local.questions:
            parser.error("Select an exact P6 question")
        result = local.run(args.ask, args.arm, public_only=True)
        print(result["status"], result["answer"], result["rounds"])
        return
    _, questions = dataset(challenge=True)
    graphs = {a: local.graph(a) for a in ("P5", "P6", "P6R")}
    out = RESULTS / ("p6_local_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True)
    print(out)
    warmup = {}
    for name in ("hybrid", "rerank"):
        start = perf_counter()
        hits = local.search("呼吸道疾病", "hybrid", rerank=name == "rerank")
        if len(hits.documents) != 5:
            raise RuntimeError("Incomplete top 5")
        warmup[name] = round(1000 * (perf_counter() - start), 3)
        print("warmup", warmup)
    meta = dict(jobs=len(questions)*len(graphs)*args.repeat, repeat=args.repeat,
                corpus_sha256=digest(CORPUS), questions_sha256=digest(QUESTIONS), index=INDEX_VERSION,
                collection=COLLECTION, warmup_ms=warmup, reranker="bge-reranker-v2-m3", top_k=5,
                challenge_sha256=digest(CHALLENGE),
                code={name: digest(CORPUS.parents[2] / name) for name in (
                    "rag/agentic/p6_local.py", "rag/agentic/expanded.py", "rag/agentic/policy.py",
                    "rag/agentic/nodes.py", "rag/reranker.py", "evals/run_p6.py")})
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    with (out / "rows.jsonl").open("x", encoding="utf-8") as f:
        for rep in range(args.repeat):
            for i, q in enumerate(questions):
                order = list(graphs)
                offset = (i + rep) % len(order)
                for arm in order[offset:] + order[:offset]:
                    start = perf_counter()
                    result = graphs[arm].invoke({"question": q["question"], "public_only": True},
                                                config={"recursion_limit": 24})
                    result.update(total_seconds=perf_counter()-start, calls=[])
                    row = record((rep, q, "local", arm), result)
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
                    if row["status"] == "error":
                        raise RuntimeError(row["stop"])
                print(rep, i+1, q["query_id"], row["status"])
    print("Done", out)


if __name__ == "__main__":
    with tracing_context(enabled=False):
        main()
