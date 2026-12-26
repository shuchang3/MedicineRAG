
import time
import logging

from threading import Event
from langsmith import tracing_context
from agent.graph.builder import build_agent
from agent.tools.rag_tools import RAGTools


logger = logging.getLogger(__name__)


class AgentService:

    def __init__(self, *, rag_tools=None):

        self.tools = rag_tools or RAGTools()
        self.agent = build_agent(rag_tools=self.tools)


    def stream(self, question, public_only=False, *, stop_event=None):

        start = time.perf_counter()

        if not isinstance(question, str):
            yield {
                "type": "error",
                "message": "问题格式错误。",
            }
            return

        question = question.strip()

        if not question or len(question) > 1000:
            yield {
                "type": "error",
                "message": "请输入有效的问题。",
            }
            return

        yield {
            "type": "status",
            "message": "正在理解你的问题……",
        }

        try:

            initial_state = {
                "question": question,
                "public_only": public_only is True,
                "trace": [],
                "citations": [],
            }

            # Request state and chains are isolated. Only shared retrievers need a lock.
            with tracing_context(enabled=False):
                stopped = stop_event if stop_event is not None else Event()
                if stopped.is_set():
                    return
                updates = self.agent.stream(
                    initial_state, stream_mode=["custom", "values"],
                    config={"recursion_limit": 12, "configurable": {"stop_event": stopped}},
                )
                result = {}
                try:
                    for mode, value in updates:
                        if stopped.is_set():
                            return
                        if mode == "custom" and value.get("type") == "status":
                            yield value
                        elif mode == "values":
                            result = value
                finally:
                    if not result or not any(t.startswith("formatter") for t in result.get("trace", [])):
                        stopped.set()
                    updates.close()

            tool = result.get("tool_result") or {}
            data = tool.get("data") or {}
            trace = result.get("trace") or []

            logger.info(
                "Agent intent=%s route=%s tool=%s ok=%s",
                result.get("intent"),
                result.get("routing_method"),
                tool.get("tool_name"),
                tool.get("ok"),
            )

            logger.info(
                "Agent trace: %s",
                " -> ".join(trace),
            )

            # 检查工作流是否完整执行
            if not any(
                step.startswith("formatter")
                for step in trace
            ):
                raise RuntimeError(
                    "Response formatter was not executed"
                )

            answer = result.get("answer")

            if not isinstance(answer, str) or not answer:
                raise RuntimeError(
                    "Agent returned no valid answer"
                )

            if tool and not tool.get("ok"):

                yield {
                    "type": "error",
                    "message": answer,
                }
                return

            # 保留 RAG 的实际回答状态
            if result.get("blocked"):
                status = "blocked"

            elif result.get("intent") == "restricted_input":
                status = "external_api_blocked"
            else:
                status = data.get(
                    "status", "answered"
                )

            disclaimer = data.get("disclaimer") or ""

            # 避免前端重复展示免责声明
            if disclaimer and answer.endswith("\n\n" + disclaimer):
                answer = answer.removesuffix("\n\n" + disclaimer)
            elif disclaimer and disclaimer in answer:
                disclaimer = ""

            # 兼容原有 RAG WebSocket 消息协议
            yield {
                "type": "done",
                "status": status,
                "answer": answer,
                "citations": (
                    result.get("citations") or []
                ),
                "disclaimer": disclaimer,
                "retrieval_seconds": float(
                    data.get("retrieval_seconds", 0) or 0
                ),
                "total_seconds": (
                    time.perf_counter() - start
                ),
            }

        except Exception:

            logger.error(
                "Agent request failed",
                exc_info=False,
            )

            yield {
                "type": "error",
                "message": (
                    "当前任务执行失败，"
                    "请稍后重试或检查服务配置。"
                ),
            }
