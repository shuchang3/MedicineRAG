import operator
from typing import Annotated, Any, TypedDict


class AgentState(TypedDict, total=False):
    question: str
    public_only: bool
    intent: str
    routing_method: str
    blocked: bool
    tool_result: dict[str, Any]
    answer: str
    citations: list[dict]
    trace: Annotated[list[str], operator.add]
