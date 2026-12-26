"""P2 CLI. Only fixed local examples and already approved public questions."""
import argparse
from dataclasses import replace

from langsmith import tracing_context

from rag.config import EMBEDDING_MODEL_PATH, INDEX_VERSION
from rag.safety import DISCLAIMER
from rag.service import RAGService

from .graph import build_knowledge_graph
from .retrieval import local_dependencies


# These two local retrieval probes never enter the service's external API allowlist.
PROBES = {
    "retry": "伤风通常有什么征象？",
    "insufficient": "普通感冒有哪些并发症？",
}


def demo_dependencies(service):
    deps = local_dependencies(service)
    return replace(deps, approved_questions=deps.approved_questions.union(PROBES.values()))


def show_run(graph, question):
    print(f"\n原问题  {question}", flush=True)
    for event in graph.stream(
        {"question": question, "public_only": True},
        config={"recursion_limit": 24}, stream_mode="updates",
    ):
        for node, update in event.items():
            if node == "select_strategy":
                print(f"  正在检索  {update['strategy']}", flush=True)
            if node == "assess":
                row = update["rounds"][-1]
                trace = row["trace"]
                print(f"  第 {row['attempt']} 轮  向量 {trace.get('dense_count', 0)}"
                      f"  关键词 {trace.get('keyword_count', 0)}  耗时 {row['seconds']:.3f}s")
                print("  审核后文档 ", ", ".join(row["evidence_doc_ids"]) or "无")
                print("  仍缺要点 ", "、".join(update["missing_aspects"]) or "无")
            if node == "rewrite" and "query" in update:
                print("  改写查询 ", update["query"])
            if update.get("status"):
                print(f"  结果  {update['status']}  结束原因  {update['stop_reason']}")
                print("  本地摘录 " if update["citations"] else "  提示 ", update["answer"])
                for item in update["citations"]:
                    print(f"  [{item['citation_id']}] {item['doc_id']}  {item['source_ref']}")
                if update["status"] in ("error", "external_api_blocked"):
                    raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description="P2 本地 BGE-M3 与 pgvector 检索演示")
    parser.add_argument("--scenario", choices=("all", "approved", *PROBES), default="all")
    parser.add_argument("--max-rewrites", type=int, choices=(0, 1), default=1)
    args = parser.parse_args()

    with tracing_context(enabled=False):
        service = RAGService()
        deps = demo_dependencies(service)
        if not deps.enabled:
            raise SystemExit("请设置 RAG_ENABLED=1 再运行。")
        graph = build_knowledge_graph(deps, max_rewrites=args.max_rewrites)
        print("knowledge_v1 |", INDEX_VERSION)
        print("本地模型", EMBEDDING_MODEL_PATH)
        print("本地规则评估与原文摘录，不调用外部模型。", DISCLAIMER)
        if args.scenario in ("approved", "all"):
            if not service.approved_questions:
                raise SystemExit("未找到已审核的公开题。")
            for question in sorted(service.approved_questions):
                show_run(graph, question)
        for name, question in PROBES.items():
            if args.scenario in (name, "all"):
                show_run(graph, question)


if __name__ == "__main__":
    main()
