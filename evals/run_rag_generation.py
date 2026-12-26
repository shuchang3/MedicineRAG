
import argparse
import hashlib
import json
import time

from datetime import datetime
from pathlib import Path

from rag.service import RAGService
from rag.config import (
    RAG_METHOD,
    DEEPSEEK_MODEL,
)

from rag.generation import SYSTEM_PROMPT


ROOT = Path(__file__).resolve().parent

DATASET = (
    ROOT / "datasets/generation_questions.jsonl"
)

RESULT_DIR = ROOT / "results"


def main():
    parser = argparse.ArgumentParser(description="Paid generation evaluation")
    parser.add_argument("--public-only", action="store_true", required=True)
    parser.parse_args()

    with DATASET.open(
        "r", encoding="utf-8-sig"
    ) as f:

        questions = [
            json.loads(line)
            for line in f
            if line.strip()
        ]

    questions = [
        q for q in questions
        if q["split"] == "dev"
        and q.get("external_api_allowed") is True
        and q["category"] == "knowledge"
    ]

    if not questions:
        raise ValueError("No approved questions")

    service = RAGService()

    # 提前加载模型，减少冷启动影响
    service.retriever.get_embedder()

    RESULT_DIR.mkdir(
        parents=True, exist_ok=True
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d-%H%M%S-%f"
    )

    output = (
        RESULT_DIR
        / f"rag_generation_dev_{timestamp}.jsonl"
    )

    with output.open("w", encoding="utf-8") as f:

        for item in questions:

            start = time.perf_counter()

            first_delta_seconds = None
            final = None

            for event in service.stream(
                item["question"],
                public_only=True,
            ):

                if (
                    event["type"] == "delta"
                    and first_delta_seconds is None
                ):
                    first_delta_seconds = (
                        time.perf_counter() - start
                    )

                if event["type"] in {
                    "done", "error"
                }:
                    final = event

            if final is None:
                raise RuntimeError("Missing final event")

            gold = set(item["relevant_doc_ids"])

            cited = {
                c["doc_id"]
                for c in final.get("citations", [])
            }

            retrieved = set(
                final.get("retrieved_doc_ids", [])
            )

            record = {
                "method": "rag",
                "retrieval_method": RAG_METHOD,
                "model": DEEPSEEK_MODEL,
                "query_id": item["query_id"],
                "question": item["question"],
                "answer_points": item["answer_points"],
                "gold_doc_ids": sorted(gold),

                "retrieved_gold_recall": (
                    len(retrieved & gold) / len(gold)
                    if gold else None
                ),

                "citation_gold_precision": (
                    len(cited & gold) / len(cited)
                    if cited else None
                ),

                "citation_gold_recall": (
                    len(cited & gold) / len(gold)
                    if gold else None
                ),

                "first_delta_seconds": first_delta_seconds,

                "latency_seconds": (
                    time.perf_counter() - start
                ),

                "system_prompt": SYSTEM_PROMPT,

                "dataset_sha256": hashlib.sha256(
                    DATASET.read_bytes()
                ).hexdigest(),

                **final,
            }

            f.write(
                json.dumps(
                    record, ensure_ascii=False
                ) + "\n"
            )

            f.flush()

            print("\nQuestion:", item["question"])
            print("Answer:", final.get("answer"))
            print("Status:", final.get("status"))
            print("Citations:", sorted(cited))

    print("\nResults saved to:", output)


if __name__ == "__main__":
    main()
