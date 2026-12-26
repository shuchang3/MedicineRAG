"""FastAPI entry point, with a single shared Agent per process."""
import csv
import os
from contextlib import asynccontextmanager
from importlib.metadata import distribution
from typing import Literal

import uvicorn
from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException
from starlette.requests import ClientDisconnect

from agent.service import AgentService
from api.observability import AccessLog, configure_logging, record
from api.runtime import Runtime, Settings
from api.schemas import (Answer, ApiError, Catalog, Document, Evaluation, Failure, Health, Question,
                         Readiness, RetrievalRequest, Retrieved, Status, invalid_input)
from api.transports import EventStream, chat_socket, result
from rag.service import ROOT, load_jsonl

ERRORS = {
    code: {"model": Failure, "description": message}
    for code, message in [(422, "参数或 JSON 格式错误"), (429, "并发已满"), (502, "检索或生成失败"),
                          (504, "推理超时"), (500, "内部错误")]
}
DESCRIPTION = """
本机医学知识检索演示。只允许已审核的公开问题。真实生成可能产生 API 费用。
使用示例问题「普通感冒一般会有哪些症状？」并将 public_only 设置为 true。
没有授权时不会外发问题。仅供技术演示。

### 实时传输

- WebSocket 连接到 `/ws/rag` 或 `/ws/chat`，Origin 必须与本机 8765 调试页或开发代理一致。
- 请求示例 `{"question":"普通感冒一般会有哪些症状？","public_only":true}`。
- 每轮先返回若干 status，最后返回一个 done 或 error。只发布校验后的回答。
- 所有事件包含 request_id。WebSocket 可顺序复用，SSE 使用 POST 流式读取。
- Swagger UI 可试调 HTTP。WebSocket 使用本机工作台，逐帧 SSE 可用 curl -N 查看。
"""


def create_app(service=None, *, settings=None):
    @asynccontextmanager
    async def lifespan(app):
        configure_logging()
        agent = service if service is not None else AgentService()
        runtime = Runtime(agent, settings or Settings.load())
        app.state.runtime = runtime
        local = agent.tools.agentic_enabled is True and agent.tools.local_mode is True
        app.state.collection = "knowledge_p6_local" if local else "knowledge_v1"
        filename = "p6_corpus.jsonl" if local else "knowledge_corpus.jsonl"
        try:
            docs = load_jsonl(ROOT / "evals/datasets" / filename)
            app.state.catalog = {d["doc_id"]: Document.model_validate(d) for d in docs
                                 if d.get("source_type") == "knowledge"}
            with (ROOT / "docs/p6/local/summary.csv").open(encoding="utf-8-sig", newline="") as csv_file:
                app.state.evaluations = [
                    Evaluation.model_validate(row) for row in csv.DictReader(csv_file)
                    if row["subset"] in ("all", "challenge")
                ]
            await runtime.start()
            yield
        finally:
            await runtime.close()
            app.state.runtime = None

    app = FastAPI(title="MedicineRAG API", version="1.0.0", description=DESCRIPTION,
                  docs_url=None, redoc_url=None, lifespan=lifespan)
    app.add_middleware(AccessLog)
    assets = distribution("swagger-ui-py").locate_file("swagger_ui/static")
    app.mount("/_swagger", StaticFiles(directory=assets), name="swagger-assets")

    @app.get("/docs", include_in_schema=False)
    async def docs():
        return get_swagger_ui_html(
            openapi_url="/openapi.json", title="MedicineRAG · API",
            swagger_js_url="/_swagger/swagger-ui-bundle.js",
            swagger_css_url="/_swagger/swagger-ui.css",
            swagger_favicon_url="/_swagger/favicon-32x32.png",
            swagger_ui_parameters={"validatorUrl": None, "displayRequestDuration": True},
        )

    @app.get("/", include_in_schema=False)
    @app.get("/rag-demo", include_in_schema=False)
    async def demo():
        return FileResponse(ROOT / "rag/demo.html")

    @app.exception_handler(ApiError)
    async def fail(request: Request, exc: ApiError):
        request_id = request.state.request_id
        headers = {"Retry-After": "1"} if exc.status == 429 else {}
        record("http_error", request_id=request_id, code=exc.code)
        return JSONResponse(exc.event(request_id).model_dump(), status_code=exc.status, headers=headers)

    @app.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        return await fail(request, invalid_input())

    @app.exception_handler(HTTPException)
    async def http_error(request, exc):
        message = {404: "请求的资源不存在。", 405: "请求方法不支持。"}.get(exc.status_code, "请求失败。")
        return await fail(request, ApiError(exc.status_code, "http_error", message))

    @app.exception_handler(ClientDisconnect)
    async def disconnected(request, exc):
        return await fail(request, ApiError(499, "disconnected", "请求已中止。"))

    @app.get("/api/health", tags=["运行状态"], summary="应用存活检查")
    async def health() -> Health:
        return Health()

    @app.get("/api/ready", tags=["运行状态"], summary="运行配置及模型加载状态")
    async def ready() -> Readiness:
        """不触发模型加载，不探测云端 API 或数据库。"""
        runtime = app.state.runtime
        return Readiness(status="ready", collection=app.state.collection, active=len(runtime.active),
                         capacity=runtime.settings.max_concurrency, **runtime.service.tools.model_state())

    @app.get("/api/knowledge", tags=["知识库"], summary="分页浏览当前集合的公开摘要",
             responses={422: ERRORS[422]})
    async def knowledge(offset: int = Query(0, ge=0), limit: int = Query(20, ge=1, le=100)) -> Catalog:
        """返回本地审核文件中的摘要，数据库索引只用于检索。"""
        items = list(app.state.catalog.values())
        return Catalog(collection=app.state.collection, total=len(items), items=items[offset:offset+limit])

    @app.get("/api/evaluations", tags=["实验评测"], summary="读取 P6 本地对照归档",
             responses={422: ERRORS[422]})
    async def evaluations(subset: Literal["all", "challenge"] = "all") -> list[Evaluation]:
        """仅返回 P5、P6 和 P6R 的历史汇总。不会启动实验或产生模型费用。"""
        return [row for row in app.state.evaluations if row.subset == subset]

    @app.get("/api/knowledge/{doc_id}", tags=["知识库"], summary="按文档编号查看摘要",
             responses={404: {"model": Failure}})
    async def document(doc_id: str) -> Document:
        """示例文档编号为 knowledge_001。"""
        if doc_id not in app.state.catalog:
            raise ApiError(404, "not_found", "未找到知识文档。")
        return app.state.catalog[doc_id]

    @app.post("/api/retrieve", tags=["知识库"], summary="只检索，不生成",
              responses={**ERRORS, 403: {"model": Failure}, 503: {"model": Failure}})
    async def retrieve(query: RetrievalRequest, request: Request) -> Retrieved:
        """本地关键词或混合检索，最多返回 5 条审核过的证据。"""
        return await result(request, query)

    @app.post("/api/chat", tags=["问答"], summary="等待完整的检索和校验结果", responses=ERRORS)
    async def chat(query: Question, request: Request) -> Answer:
        """业务拒答也会返回 done。未获准的问题不进入模型。"""
        return await result(request, query)

    @app.post("/api/chat/stream", tags=["问答"], summary="SSE 流式问答",
              response_class=StreamingResponse, responses={
                  **ERRORS, 200: {"description": "status → done 或 error。建立流后错误通过事件返回。",
                                  "content": {"text/event-stream": {"schema": {"type": "string"},
                                      "example": 'event: status\\ndata: {"type":"status","request_id":"demo","message":"正在检索"}\\n\\n'}}}})
    async def stream(query: Question, request: Request):
        """请求体与普通问答一致。响应为 UTF-8，每条消息以空行分隔。"""
        return EventStream(app.state.runtime.submit(request.state.request_id, query))

    app.add_api_websocket_route("/ws/rag", chat_socket)
    app.add_api_websocket_route("/ws/chat", chat_socket)

    # OpenAPI has no native WebSocket operation. Share the actual event schemas.
    schema = app.openapi()
    schema["components"]["schemas"]["Status"] = Status.model_json_schema()
    schema["x-websocket"] = {
        "paths": ["/ws/rag", "/ws/chat"],
        "request": {"$ref": "#/components/schemas/Question"},
        "events": [{"$ref": "#/components/schemas/" + name} for name in ("Status", "Answer", "Failure")],
    }
    return app


app = create_app()


def main():
    os.environ.setdefault("PGOPTIONS", "-c default_transaction_read_only=on")
    uvicorn.run(app, host="127.0.0.1", port=8765, ws="websockets-sansio",
                ws_max_size=8192, access_log=False)
