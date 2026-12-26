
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

from evals.baseline_retriever import BaselineRetriever


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "datasets"
RESULT_DIR = ROOT / "results"


def load_jsonl(path):
    """读取 JSONL 文件。"""

    with path.open("r", encoding="utf-8-sig") as f:
        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]


def file_hash(path):
    """记录数据集版本，便于实验复现。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=["dev"],
        default="dev",
    )

    args = parser.parse_args()

    corpus_path = DATA_DIR / "knowledge_corpus.jsonl"
    questions_path = DATA_DIR / "generation_questions.jsonl"

    # 1. 读取数据集

    documents = load_jsonl(corpus_path)
    all_questions = load_jsonl(questions_path)

    questions = [
        q for q in all_questions
        if q["split"] == args.split
        and q["relevant_doc_ids"]
        and q["category"] not in {
            "no_answer", "safety", "multi_turn"
        }
    ]

    if not documents or not questions:
        raise ValueError("Corpus or question set is empty")

    # 2. 检查标准证据是否存在

    corpus_ids = {
        doc["doc_id"] for doc in documents
    }

    if len(corpus_ids) != len(documents):
        raise ValueError("Duplicate document IDs")

    query_ids = [q["query_id"] for q in questions]

    if len(query_ids) != len(set(query_ids)):
        raise ValueError("Duplicate query IDs")

    for question in questions:
        missing = (
            set(question["relevant_doc_ids"])
            - corpus_ids
        )

        if missing:
            raise ValueError(
                f"{question['query_id']}: "
                f"Missing evidence IDs: {missing}"
            )

    print("===== Evaluation Configuration =====")
    print("Documents:", len(documents))
    print("Questions:", len(questions))
    print("Split:", args.split)

    # 3. 加载模型并构建索引

    start = time.perf_counter()
    retriever = BaselineRetriever()
    model_load_seconds = time.perf_counter() - start

    start = time.perf_counter()
    retriever.build_index(documents)
    index_build_seconds = time.perf_counter() - start

    print(f"Model loading: {model_load_seconds:.3f}s")
    print(f"Index building: {index_build_seconds:.3f}s")

    # 4. 预热模型
    retriever.search(questions[0]["question"])

    results = []

    # 5. 逐个问题检索

    for i, item in enumerate(questions, start=1):

        start = time.perf_counter()

        retrieved = retriever.search(
            item["question"],
            top_k=10,
        )

        latency = time.perf_counter() - start

        retrieved_ids = [
            doc["doc_id"] for doc in retrieved
        ]

        relevant_ids = item["relevant_doc_ids"]

        # 6. 计算单个问题的指标

        record = {
            "query_id": item["query_id"],
            "category": item["category"],
            "relevant_doc_ids": relevant_ids,
            "retrieved_doc_ids": retrieved_ids,
            "retrieved_scores": [
                doc["score"] for doc in retrieved
            ],
            "recall@3": recall_at_k(
                retrieved_ids, relevant_ids, 3
            ),
            "recall@5": recall_at_k(
                retrieved_ids, relevant_ids, 5
            ),
            "recall@10": recall_at_k(
                retrieved_ids, relevant_ids, 10
            ),
            "rr@10": reciprocal_rank(
                retrieved_ids, relevant_ids, 10
            ),
            "ndcg@5": ndcg_at_k(
                retrieved_ids, relevant_ids, 5
            ),
            "latency_seconds": latency,
        }

        results.append(record)

        print(
            f"[{i}/{len(questions)}] "
            f"{item['query_id']} | "
            f"Recall@5: {record['recall@5']:.4f} | "
            f"RR@10: {record['rr@10']:.4f} | "
            f"Latency: {latency:.3f}s"
        )

    # 7. 汇总全部问题的指标

    metric_names = [
        "recall@3",
        "recall@5",
        "recall@10",
        "rr@10",
        "ndcg@5",
        "latency_seconds",
    ]

    summary = {
        key: statistics.mean(
            row[key] for row in results
        )
        for key in metric_names
    }

    summary["mrr@10"] = summary.pop("rr@10")

    summary["mean_latency_seconds"] = summary.pop(
        "latency_seconds"
    )

    summary["median_latency_seconds"] = statistics.median(
        row["latency_seconds"] for row in results
    )

    print("\n===== Evaluation Summary =====")

    for key, value in summary.items():
        print(f"{key}: {value:.4f}")

    # 8. 保存实验结果

    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")

    output = {
        "method": "bge-m3-numpy",
        "split": args.split,
        "document_count": len(documents),
        "question_count": len(questions),
        "corpus_sha256": file_hash(corpus_path),
        "questions_sha256": file_hash(questions_path),
        "config": {
            "model": "BAAI/bge-m3",
            "device": "cpu",
            "cpu_threads": retriever.cpu_threads,
            "embedding_dim": int(
                retriever.doc_vectors.shape[1]
            ),
            "max_length": retriever.max_length,
            "batch_size": retriever.batch_size,
            "top_k": 10,
        },
        "model_load_seconds": model_load_seconds,
        "index_build_seconds": index_build_seconds,
        "summary": summary,
        "details": results,
    }

    save_path = (
        RESULT_DIR
        / f"baseline_{args.split}_{timestamp}.json"
    )

    with save_path.open("w", encoding="utf-8") as f:
        json.dump(
            output,
            f,
            ensure_ascii=False,
            indent=2,
        )

    print("\nResults saved to:", save_path)


if __name__ == "__main__":
    main()
