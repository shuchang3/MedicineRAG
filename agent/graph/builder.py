"""Guard, route locally, run the knowledge tool and publish its validated result."""
from langchain_core.runnables import RunnableConfig
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph

from agent.contracts import ToolResult
from agent.graph.router import IntentRouter
from agent.graph.state import AgentState
from agent.tools.rag_tools import RAGTools
from rag.safety import SafetyGuard


def build_agent(*, rag_tools=None):
    guard = SafetyGuard()
    tools = rag_tools or RAGTools()
    router = IntentRouter(tools)

    def check(state: AgentState):
        raw = state.get("question")
        question = raw.strip() if isinstance(raw, str) else ""
        denial = (guard.check_input(question) if 0 < len(question) <= 1000
                  else {"status": "invalid_input", "answer": "请输入有效的问题。"})
        return {
            "question": question, "blocked": bool(denial), "citations": [],
            "tool_result": {}, "answer": denial["answer"] if denial else "",
            "trace": ["guard:" + (denial["status"] if denial else "passed")],
        }

    def route(state: AgentState):
        intent = router.route(state["question"], state.get("public_only", False))
        return {"intent": intent, "routing_method": "local", "trace": ["router:local:" + intent]}

    def knowledge(state: AgentState, config: RunnableConfig):
        writer = get_stream_writer()
        stopped = config.get("configurable", {}).get("stop_event")

        def progress(event):
            if stopped is not None and stopped.is_set():
                raise InterruptedError("Request closed")
            writer(event)

        try:
            result = tools.search_knowledge(state["question"], public_only=state["public_only"],
                                            progress=progress)
        except InterruptedError:
            raise
        except Exception:
            result = ToolResult(tool_name="search_knowledge", ok=False,
                                error_code="RAG_FAILED", error_message="医学知识检索失败。")
        return {"tool_result": result.to_dict(), "trace": ["tool:search_knowledge"]}

    def publish(state: AgentState):
        tool = state.get("tool_result") or {}
        data = tool.get("data") or {}
        citations = []
        if state.get("blocked"):
            answer = state["answer"]
        elif state["intent"] == "chat":
            answer = "你好，我是 MedicineRAG。请选择已审核的公开医学知识问题。"
        elif state["intent"] == "restricted_input":
            answer = "请确认使用公开数据，并选择已审核的知识问题。"
        elif not tool.get("ok"):
            answer = (tool.get("error") or {}).get("message") or "知识检索失败。"
        else:
            answer = data.get("answer") or "未获得可发布的回答。"
            if data.get("status") == "answered":
                citations = data.get("citations") or []
        return {"answer": answer, "citations": citations, "trace": ["formatter:done"]}

    graph = StateGraph(AgentState)
    graph.add_node("guard", check)
    graph.add_node("router", route)
    graph.add_node("knowledge", knowledge)
    graph.add_node("format", publish)
    graph.add_edge(START, "guard")
    graph.add_conditional_edges("guard", lambda s: s["blocked"], {True: "format", False: "router"})
    graph.add_conditional_edges("router", lambda s: s["intent"], {
        "search_knowledge": "knowledge", "chat": "format", "restricted_input": "format",
    })
    graph.add_edge("knowledge", "format")
    graph.add_edge("format", END)
    return graph.compile()
