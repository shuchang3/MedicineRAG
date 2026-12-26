
import argparse
import hashlib
import json
import statistics
import time

from datetime import datetime
from pathlib import Path

from evals.metrics import (
    recall_at_k,
    reciprocal_rank,
    ndcg_at_k,
)

from rag.config import INDEX_VERSION
from rag.loader import JSONLLoader
from rag.vector_store import VectorStore
from rag.retriever import PGVectorRetriever


ROOT = Path(__file__).resolve().parent

CORPUS_FILE = ROOT / "datasets/knowledge_corpus.jsonl"
QUESTIONS_FILE = ROOT / "datasets/generation_questions.jsonl"
RESULT_DIR = ROOT / "results"


def file_hash(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=["dev"],
        default="dev",
    )

    args = parser.parse_args()

    collection = "knowledge_v1"

    documents = JSONLLoader().load(CORPUS_FILE)

    with QUESTIONS_FILE.open(
        "r", encoding="utf-8-sig"
    ) as f:

        questions = [
            json.loads(line)
            for line in f
            if line.strip()
        ]

    questions = [
        q for q in questions
        if q["split"] == args.split
        and q["relevant_doc_ids"]
        and q["category"] not in {
            "no_answer", "safety", "multi_turn"
        }
    ]

    if not questions:
        raise ValueError("No evaluation questions")

    # 确保 B0 与 B1 使用同一批语料
    store = VectorStore()

    with store.connect() as conn:

        state = store.get_state(conn, collection)

    expected_ids = {doc.doc_id for doc in documents}

    if set(state) != expected_ids:
        raise ValueError(
            "Database corpus differs from evaluation corpus"
        )

    for doc in documents:

        old = state[doc.doc_id]

        if (
            old["content_hash"] != doc.content_hash
            or old["index_version"] != INDEX_VERSION
        ):
            raise ValueError(
                f"Document version mismatch: {doc.doc_id}"
            )

    for q in questions:
        if not set(q["relevant_doc_ids"]) <= expected_ids:
            raise ValueError("Invalid evidence IDs")

    print("Documents:", len(documents))
    print("Questions:", len(questions))

    retriever = PGVectorRetriever(
        collection=collection,
        store=store,
    )

    # 预热
    retriever.search(
        questions[0]["question"],
        top_k=10,
    )

    results = []

    for item in questions:

        start = time.perf_counter()

        retrieved = retriever.search(
            item["question"],
            top_k=10,
        )

        latency = time.perf_counter() - start

        retrieved_ids = [
            row["doc_id"] for row in retrieved
        ]

        gold = item["relevant_doc_ids"]

        record = {
            "query_id": item["query_id"],
            "relevant_doc_ids": gold,
            "retrieved_doc_ids": retrieved_ids,

            "retrieved_scores": [
                float(row["score"])
                for row in retrieved
            ],

            "recall@3": recall_at_k(
                retrieved_ids, gold, 3
            ),

            "recall@5": recall_at_k(
                retrieved_ids, gold, 5
            ),

            "recall@10": recall_at_k(
                retrieved_ids, gold, 10
            ),

            "rr@10": reciprocal_rank(
                retrieved_ids, gold, 10
            ),

            "ndcg@5": ndcg_at_k(
                retrieved_ids, gold, 5
            ),

            "latency_seconds": latency,
        }

        results.append(record)

        print(
            item["query_id"],
            f"Recall@5: {record['recall@5']:.4f}",
            f"Latency: {latency:.3f}s",
        )

    summary = {}

    for key in [
        "recall@3",
        "recall@5",
        "recall@10",
        "ndcg@5",
    ]:

        summary[key] = statistics.mean(
            row[key] for row in results
        )

    summary["mrr@10"] = statistics.mean(
        row["rr@10"] for row in results
    )

    summary["mean_latency_seconds"] = statistics.mean(
        row["latency_seconds"] for row in results
    )

    summary["median_latency_seconds"] = statistics.median(
        row["latency_seconds"] for row in results
    )

    print("\n===== B1 Evaluation Summary =====")

    for key, value in summary.items():
        print(f"{key}: {value:.4f}")

    output = {
        "method": "bge-m3-pgvector-exact",
        "split": args.split,
        "collection": collection,
        "index_version": INDEX_VERSION,
        "document_count": len(documents),
        "question_count": len(questions),
        "corpus_sha256": file_hash(CORPUS_FILE),
        "questions_sha256": file_hash(QUESTIONS_FILE),
        "summary": summary,
        "details": results,
    }

    RESULT_DIR.mkdir(
        parents=True, exist_ok=True
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d-%H%M%S-%f"
    )

    save_path = (
        RESULT_DIR
        / f"pgvector_{args.split}_{timestamp}.json"
    )

    with save_path.open("w", encoding="utf-8") as f:
        json.dump(
            output, f,
            ensure_ascii=False,
            indent=2,
        )

    print("\nResults saved to:", save_path)


if __name__ == "__main__":
    main()
