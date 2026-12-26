"""Only reviewed questions can reach a retrieval tool. No external router call."""
from agent.tools.rag_tools import RAGTools


class IntentRouter:
    def __init__(self, tools: RAGTools):
        self.tools = tools

    def route(self, question: str, public_only: bool = False) -> str:
        if question.rstrip("。？！!?.").casefold() in {
            "你好", "您好", "hello", "hi", "谢谢", "感谢", "你是谁", "你能做什么",
        }:
            return "chat"
        if public_only is True and question in self.tools.approved_questions():
            return "search_knowledge"
        return "restricted_input"
