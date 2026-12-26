"""Live, billable P3 checks. Never accept arbitrary text on this CLI."""
import argparse
import os

from rag.config import DEEPSEEK_MODEL, RAG_ENABLED
from rag.service import ROOT, RAGService, load_jsonl

from .workflow import DeepSeekWorkflow


def main():
    parser = argparse.ArgumentParser(description="P3 真实检索与 DeepSeek 校验，会产生 API 费用")
    parser.add_argument("--scenario", choices=("q_gen_001", "q_gen_002", "q_gen_003",
                                               "approved", "retry", "all"), default="q_gen_001")
    parser.add_argument("--max-rewrites", type=int, choices=(0, 1), default=1)
    parser.add_argument("--public-only", action="store_true", required=True,
                        help="确认仅使用审核题和公开知识片段调用 DeepSeek")
    args = parser.parse_args()
    if not RAG_ENABLED or not os.getenv("DEEPSEEK_API_KEY"):
        raise SystemExit("请配置 RAG_ENABLED=1 和 DEEPSEEK_API_KEY。")
    service = RAGService()
    rows = load_jsonl(ROOT / "evals/datasets/generation_questions.jsonl")
    questions = {q["query_id"]: q["question"].strip() for q in rows
                 if q.get("category") == "knowledge" and q.get("external_api_allowed") is True}
    scenarios = ["q_gen_001", "q_gen_002", "q_gen_003"]
    if args.scenario == "all":
        scenarios.append("retry")
    elif args.scenario != "approved":
        scenarios = [args.scenario]

    print(f"P3 | {DEEPSEEK_MODEL} | knowledge_v1 | 真实 API 调用")
    failed = False
    for name in scenarios:
        probe = name == "retry"
        question = questions.get("q_gen_001" if probe else name)
        if question not in service.approved_questions:
            raise SystemExit("找不到指定的已审核公开问题。")
        print(f"\n[{name}] {question}", flush=True)
        workflow = DeepSeekWorkflow(service, retry_demo=probe)
        if probe:
            print("对照实验：首轮仅用“症状”检索，后续按原题评估和改写。", flush=True)
        result = workflow.run(question, public_only=args.public_only,
                              max_rewrites=args.max_rewrites)
        for row in result.get("rounds", []):
            print(f"  第 {row['attempt']} 轮 {row['strategy']} "
                  f"{row['evidence_doc_ids']} 缺项 {row['missing_count']} "
                  f"耗时 {row['seconds']:.2f}s")
        print("  模型阶段", " → ".join(f"{c['stage']} {c['seconds']:.2f}s"
                                      for c in result["calls"]) or "无")
        print(f"  {result['status']} / {result['stop_reason']}  总耗时 {result['total_seconds']:.2f}s")
        print(" ", result["answer"])
        for item in result["citations"]:
            print(f"  [{item['citation_id']}] {item['doc_id']}  {item['source_ref']}")
        if result["status"] == "error":
            raise SystemExit(f"执行失败。HTTP 状态 {result.get('error_code') or '无'}")
        expected = "no_answer" if probe and args.max_rewrites == 0 else "answered"
        if result["status"] != expected or (probe and result["attempts"] != 1 + args.max_rewrites):
            failed = True
    print(result["disclaimer"])
    if failed:
        raise SystemExit("场景结果与预期不符，请检查证据和模型输出。")


if __name__ == "__main__":
    main()
