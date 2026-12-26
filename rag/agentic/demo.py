"""Run fixed public examples locally with python -m rag.agentic.demo."""
import argparse

from langsmith import tracing_context

from .graph import build_knowledge_graph
from .state import Analysis, Assessment, KnowledgeDeps


QUESTION = "如果身体没有不舒服，是不是就说明没有高血压？"
REWRITTEN = "无明显症状能否排除高血压？"
ASPECT = "无明显症状与排除高血压的关系"
SCENARIOS = ("first", "retry", "exhausted", "duplicate", "bad-citation")


def mock_doc(doc_id, text):
    return {
        "doc_id": doc_id, "chunk_id": doc_id + ":0", "source_type": "knowledge",
        "source_ref": "mock://" + doc_id, "text": text,
    }


TARGET = mock_doc("knowledge_002", "多数高血压患者没有明显症状，仅凭身体感觉无法判断血压是否正常。")
OTHER = mock_doc("knowledge_001", "普通感冒常见表现包括鼻塞、流鼻涕。")


def mock_dependencies(scenario: str) -> KnowledgeDeps:
    if scenario not in SCENARIOS:
        raise ValueError("Unknown demo scenario")

    def analyze(question):
        return Analysis((ASPECT,), "hybrid")

    def search(query, strategy):
        if scenario in ("first", "bad-citation"):
            return [OTHER, TARGET]
        if scenario == "retry" and query == REWRITTEN and strategy == "hybrid":
            return [TARGET]
        return [OTHER]

    def assess(question, analysis, evidence):
        for item in evidence:
            if "仅凭身体感觉无法判断血压是否正常" in item["text"]:
                return Assessment({ASPECT: item["citation_id"]})
        return Assessment({})

    def rewrite(original, analysis, missing):
        if scenario == "duplicate" or ASPECT not in missing:
            return original.rstrip("？") + " ?"
        return REWRITTEN

    def generate(question, evidence):
        source = next(item for item in evidence if "高血压" in item["text"])
        citation = "S99" if scenario == "bad-citation" else source["citation_id"]
        return f"{source['text']}[{citation}]"

    return KnowledgeDeps(
        enabled=True, approved_questions=frozenset({QUESTION}),
        approved_documents={doc["doc_id"]: doc for doc in (TARGET, OTHER)},
        analyze=analyze, search=search, assess=assess, rewrite=rewrite, generate=generate,
    )


def run_demo(scenario, max_rewrites):
    graph = build_knowledge_graph(mock_dependencies(scenario), max_rewrites=max_rewrites)
    print(f"\n[{scenario}] {QUESTION}")
    events = graph.stream(
        {"question": QUESTION, "public_only": True},
        config={"recursion_limit": 24}, stream_mode="updates",
    )
    steps = []
    for event in events:
        for name, update in event.items():
            steps.append(name)
            if name == "assess":
                row = update["rounds"][-1]
                print(f"  第 {row['attempt']} 轮 {row['strategy']}，"
                      f"有效片段 {row['evidence_count']}，缺项 {row['missing_count']}")
            if name == "rewrite" and "query" in update:
                print("  改写为", update["query"])
            if update.get("status"):
                print("  路径", " → ".join(steps))
                print("  检索 / 改写 / 生成", *(steps.count(n) for n in
                      ("retrieve", "rewrite", "generate")))
                print("  结果", update["status"], "停止原因", update["stop_reason"])
                print("  答案", update["answer"])
                for citation in update["citations"]:
                    print(f"  [{citation['citation_id']}] {citation['doc_id']}")


def main():
    parser = argparse.ArgumentParser(description="P1 公开知识检索闭环（离线模拟）")
    parser.add_argument("--scenario", choices=("all", *SCENARIOS), default="all")
    parser.add_argument("--max-rewrites", type=int, choices=(0, 1), default=1)
    args = parser.parse_args()
    scenarios = SCENARIOS if args.scenario == "all" else [args.scenario]
    with tracing_context(enabled=False):
        for scenario in scenarios:
            run_demo(scenario, args.max_rewrites)


if __name__ == "__main__":
    main()
