"""Allowlisted JSON access events. Avoid logging URLs, questions, prompts and exceptions."""
import json
import logging
from datetime import datetime, timezone
from time import perf_counter
from uuid import uuid4

from starlette.responses import JSONResponse

from api.schemas import Failure

log = logging.getLogger("medicinerag.api")


def configure_logging():
    if not log.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False


def record(event, **fields):
    log.info(json.dumps(dict(time=datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                             event=event, **fields), ensure_ascii=False))


class AccessLog:
    """Pure ASGI middleware keeps streaming bodies and disconnect notices intact."""
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        start = perf_counter()
        request_id = uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id
        status = 500
        started = False

        async def respond(message):
            nonlocal status, started
            if message["type"] == "http.response.start":
                started = True
                status = message["status"]
                message["headers"].append((b"x-request-id", request_id.encode()))
                message["headers"].append((b"cache-control", b"no-store"))
            await send(message)

        try:
            await self.app(scope, receive, respond)
        except Exception as exc:
            # Prevent unhandled exceptions from carrying user content into server logs.
            if started:
                raise
            record("http_error", request_id=request_id, code="internal_error",
                   exception=type(exc).__name__)
            body = Failure(code="internal_error", message="内部服务异常。", request_id=request_id)
            await JSONResponse(body.model_dump(), status_code=500)(scope, receive, respond)
        finally:
            record("http", request_id=request_id, route=getattr(scope.get("route"), "path", "unknown"),
                   method=scope["method"], status=status, elapsed_ms=round((perf_counter()-start)*1000))
