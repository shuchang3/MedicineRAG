"""Compile a bounded LangGraph subgraph with no cross-request memory."""
from langgraph.graph import END, START, StateGraph

from .nodes import KnowledgeNodes
from .state import KnowledgeDeps, KnowledgeInput, KnowledgeOutput, KnowledgeState


def build_knowledge_graph(deps: KnowledgeDeps, *, max_rewrites: int = 1):
    if type(max_rewrites) is not int or max_rewrites not in (0, 1):
        raise ValueError("The knowledge graph supports zero or one rewrite")

    nodes = KnowledgeNodes(deps)
    graph = StateGraph(
        KnowledgeState, input_schema=KnowledgeInput, output_schema=KnowledgeOutput
    )
    for node in (
        nodes.admit, nodes.analyze, nodes.select_strategy, nodes.retrieve, nodes.assess,
        nodes.rewrite, nodes.generate, nodes.verify, nodes.abstain,
    ):
        graph.add_node(node.__name__, node)

    def after_assessment(state: KnowledgeState):
        if state["assessment"].conflict:
            return "abstain"
        if not state["missing_aspects"]:
            return "generate"
        return "rewrite" if state["attempts"] < 1 + max_rewrites else "abstain"

    graph.add_edge(START, "admit")
    graph.add_conditional_edges(
        "admit", lambda s: END if s["status"] else "analyze", [END, "analyze"]
    )
    graph.add_edge("analyze", "select_strategy")
    graph.add_edge("select_strategy", "retrieve")
    graph.add_edge("retrieve", "assess")
    graph.add_conditional_edges(
        "assess", after_assessment, ["generate", "rewrite", "abstain"]
    )
    graph.add_conditional_edges(
        "rewrite", lambda s: "abstain" if s["stop_reason"] else "select_strategy",
        ["abstain", "select_strategy"],
    )
    graph.add_edge("generate", "verify")
    graph.add_edge("verify", END)
    graph.add_edge("abstain", END)
    return graph.compile()
