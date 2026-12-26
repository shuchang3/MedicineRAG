from dataclasses import dataclass
from typing import Any


@dataclass
class ToolResult:

    tool_name: str
    ok: bool
    data: Any = None
    error_code: str | None = None
    error_message: str | None = None
    latency_ms: float = 0.0

    def to_dict(self):
        return {
            "tool_name": self.tool_name,
            "ok": self.ok,
            "data": self.data,
            "error": {
                "code": self.error_code,
                "message": self.error_message,
            } if not self.ok else None,
            "latency_ms": self.latency_ms,
        }
