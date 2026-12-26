
import os
import json
import time
import argparse
from pathlib import Path

from openai import OpenAI
from rag.config import DEEPSEEK_BASE_URL, DEEPSEEK_MODEL


ROOT = Path(__file__).resolve().parent

SYSTEM_PROMPT = (
    "你是医疗知识辅助问答助手。"
    "回答应准确、简洁，不确定时明确说明。"
    "不得替代专业医生的诊断和治疗。"
)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit", type=int, default=5
    )

    parser.add_argument(
        "--split",
        choices=["dev", "test"],
        default="dev",
    )

    parser.add_argument("--public-only", action="store_true", required=True)
    args = parser.parse_args()

    model_name = DEEPSEEK_MODEL

    client = OpenAI(
        api_key=os.environ["DEEPSEEK_API_KEY"],
        base_url=DEEPSEEK_BASE_URL,
        timeout=30,
        max_retries=1,
    )

    dataset_path = (
        ROOT / "datasets/generation_questions.jsonl"
    )

    with open(
        dataset_path, encoding="utf-8"
    ) as f:
        questions = [
            json.loads(line)
            for line in f
            if line.strip()
        ]

    # 仅发送经过人工确认可外发的公开问题
    questions = [
        q for q in questions
        if q["split"] == args.split
        and q.get("external_api_allowed") is True
        and q["category"] == "knowledge"
    ][:args.limit]

    if not questions:
        print("No approved questions for API evaluation")
        return

    result_dir = ROOT / "results"
    result_dir.mkdir(exist_ok=True)

    timestamp = time.strftime("%Y%m%d-%H%M%S")

    save_path = (
        result_dir
        / f"no_rag_{args.split}_{timestamp}.jsonl"
    )

    with open(
        save_path, "w", encoding="utf-8"
    ) as f:

        for item in questions:
            start = time.perf_counter()

            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {
                        "role": "system",
                        "content": SYSTEM_PROMPT,
                    },
                    {
                        "role": "user",
                        "content": item["question"],
                    },
                ],
                extra_body={
                    "thinking": {"type": "disabled"}
                },
                temperature=0,
                max_tokens=512,
            )

            record = {
                "query_id": item["query_id"],
                "model": model_name,
                "question": item["question"],
                "answer": response.choices[0].message.content,
                "answer_points": item["answer_points"],
                "latency_seconds": (
                    time.perf_counter() - start
                ),
            }

            f.write(
                json.dumps(
                    record, ensure_ascii=False
                ) + "\n"
            )

            f.flush()

            print("Completed:", item["query_id"])

    print("Results saved to:", save_path)


if __name__ == "__main__":
    main()
