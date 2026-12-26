import argparse
import hashlib
import json
import statistics
import time

from datetime import datetime
from pathlib import Path

from evals.metrics import recall_at_k, reciprocal_rank, ndcg_at_k
from rag.config import INDEX_VERSION
from rag.loader import JSONLLoader
from rag.vector_store import VectorStore
from rag.advanced_retriever import AdvancedRetriever


ROOT = Path(__file__).resolve().parent
CORPUS_FILE = ROOT / "datasets/knowledge_corpus.jsonl"
QUESTIONS_FILE = ROOT / "datasets/generation_questions.jsonl"
RESULT_DIR = ROOT / "results"

EXPERIMENTS = {
    "exact": "B1",
    "ann": "B2",
    "keyword": "B3",
    "hybrid": "B4",
    "rerank": "B5",
}


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev"], default="dev")
    parser.add_argument(
        "--method",
        choices=list(EXPERIMENTS),
        default="hybrid",
    )
    parser.add_argument("--rerank-n", type=int, default=10)
    parser.add_argument("--force-index", action="store_true")
    args = parser.parse_args()

    if args.rerank_n <= 0:
        parser.error("--rerank-n must be positive")

    collection = "knowledge_v1"
    documents = JSONLLoader().load(CORPUS_FILE)

    with QUESTIONS_FILE.open("r", encoding="utf-8-sig") as f:
        questions = [json.loads(line) for line in f if line.strip()]

    questions = [
        q for q in questions
        if q["split"] == args.split
        and q["relevant_doc_ids"]
        and q["category"] not in {"no_answer", "safety", "multi_turn"}
    ]

    if not questions:
        raise ValueError("No evaluation questions")

    # Keep the same corpus and index-version checks as M2.
    store = VectorStore()
    with store.connect() as conn:
        state = store.get_state(conn, collection)

    expected_ids = {doc.doc_id for doc in documents}

    if set(state) != expected_ids:
        raise ValueError("Database corpus differs from evaluation corpus")

    for doc in documents:
        old = state[doc.doc_id]
        if (
            old["content_hash"] != doc.content_hash
            or old["index_version"] != INDEX_VERSION
        ):
            raise ValueError(f"Document version mismatch: {doc.doc_id}")

    for q in questions:
        if not set(q["relevant_doc_ids"]) <= expected_ids:
            raise ValueError("Invalid evidence IDs")

    print("Experiment:", EXPERIMENTS[args.method], args.method)
    print("Documents:", len(documents))
    print("Questions:", len(questions))

    retriever = AdvancedRetriever(
        collection=collection,
        method=args.method,
        dense_top_k=30,
        keyword_top_k=30,
        rerank_top_n=args.rerank_n,
        rrf_k=60,
        use_ann=False,
        force_index=args.force_index,
        allow_fallback=False,
    )

    # Only B2 needs an ANN execution plan.
    ann_plan = None
    hnsw_in_plan = None

    if args.method == "ann":
        vector = retriever.get_embedder().encode_query(
            questions[0]["question"]
        )
        ann_plan = retriever.store.ann_search(
            collection,
            vector,
            top_k=10,
            force_index=args.force_index,
            explain=True,
        )
        hnsw_in_plan = "idx_rag_chunks_hnsw" in json.dumps(ann_plan)
        print("HNSW index in plan:", hnsw_in_plan)

    # Warm up only the components used by the selected method.
    print("Warming up...")
    retriever.search(questions[0]["question"], top_k=10)

    results = []

    for item in questions:
        start = time.perf_counter()
        retrieved = retriever.search(item["question"], top_k=10)
        latency = time.perf_counter() - start

        retrieved_ids = [row["doc_id"] for row in retrieved]
        gold = item["relevant_doc_ids"]

        record = {
            "query_id": item["query_id"],
            "relevant_doc_ids": gold,
            "retrieved_doc_ids": retrieved_ids,
            "ranking_scores": [
                {
                    key: float(row[key])
                    for key in ("score", "rrf_score", "rerank_score")
                    if key in row
                }
                for row in retrieved
            ],
            "recall@3": recall_at_k(retrieved_ids, gold, 3),
            "recall@5": recall_at_k(retrieved_ids, gold, 5),
            "recall@10": recall_at_k(retrieved_ids, gold, 10),
            "rr@10": reciprocal_rank(retrieved_ids, gold, 10),
            "ndcg@5": ndcg_at_k(retrieved_ids, gold, 5),
            "latency_seconds": latency,
            "trace": dict(retriever.last_trace),
        }

        results.append(record)
        print(
            item["query_id"],
            f"Recall@5: {record['recall@5']:.4f}",
            f"Latency: {latency:.3f}s",
        )

    summary = {
        key: statistics.mean(row[key] for row in results)
        for key in ("recall@3", "recall@5", "recall@10", "ndcg@5")
    }

    summary["mrr@10"] = statistics.mean(row["rr@10"] for row in results)
    summary["mean_latency_seconds"] = statistics.mean(
        row["latency_seconds"] for row in results
    )
    summary["median_latency_seconds"] = statistics.median(
        row["latency_seconds"] for row in results
    )

    print(f"\n===== {EXPERIMENTS[args.method]} Evaluation Summary =====")
    for key, value in summary.items():
        print(f"{key}: {value:.4f}")

    ann_fallback_count = None
    if args.method == "ann":
        ann_fallback_count = sum(
            row["trace"].get("ann_fallback") is True for row in results
        )
        print("ANN fallback count:", ann_fallback_count)
        if not hnsw_in_plan or ann_fallback_count:
            print("WARNING: Do not interpret this run as pure HNSW performance.")

    output = {
        "method": args.method,
        "experiment": EXPERIMENTS[args.method],
        "split": args.split,
        "collection": collection,
        "index_version": INDEX_VERSION,
        "document_count": len(documents),
        "question_count": len(questions),
        "corpus_sha256": file_hash(CORPUS_FILE),
        "questions_sha256": file_hash(QUESTIONS_FILE),
        "config": {
            "dense_top_k": 30,
            "keyword_top_k": 30,
            "rerank_top_n": args.rerank_n,
            "rrf_k": 60,
            "force_index": args.force_index,
            "use_ann": False,
            "allow_rerank_fallback": False,
            "top_k": 10,
        },
        "ann_plan": ann_plan,
        "hnsw_in_plan": hnsw_in_plan,
        "ann_fallback_count": ann_fallback_count,
        "summary": summary,
        "details": results,
    }

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    save_path = (
        RESULT_DIR
        / f"{args.method}_{args.split}_n{args.rerank_n}_{timestamp}.json"
    )

    with save_path.open("w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print("\nResults saved to:", save_path)


if __name__ == "__main__":
    main()
