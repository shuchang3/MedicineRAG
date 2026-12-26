"""Adapters preserve terminal events while propagating disconnects to the worker."""
import asyncio
import json
from contextlib import suppress
from uuid import uuid4

from fastapi import Request, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse
from pydantic import ValidationError
from starlette.requests import ClientDisconnect

from api.observability import record
from api.runtime import Job, Runtime
from api.schemas import ApiError, Question, Status, invalid_input

ORIGINS = frozenset({"http://localhost:8765", "http://127.0.0.1:8765"})


async def until_disconnect(receive, work, job):
    """Own the ASGI receive channel after the body has been read."""
    async def disconnected():
        while (await receive())["type"] != "http.disconnect":
            pass

    task = asyncio.create_task(work)
    watcher = asyncio.create_task(disconnected())
    try:
        done, _ = await asyncio.wait((task, watcher), return_when=asyncio.FIRST_COMPLETED)
        if task in done:
            return task.result()
        record("disconnected", request_id=job.request_id)
        raise ClientDisconnect()
    finally:
        job.stopped.set()
        for item in (task, watcher):
            item.cancel()
        await asyncio.gather(task, watcher, return_exceptions=True)


async def result(request: Request, query: Question):
    job = request.app.state.runtime.submit(request.state.request_id, query)

    async def wait_for_result():
        while isinstance(value := await job.next(), Status):
            pass
        return value

    return await until_disconnect(request.receive, wait_for_result(), job)


class EventStream(StreamingResponse):
    """POST SSE. Send a typed terminal error even when headers already went out."""
    media_type = "text/event-stream"

    def __init__(self, job: Job):
        self.job = job
        super().__init__(self.frames(), headers={"X-Accel-Buffering": "no"})

    async def __call__(self, scope, receive, send):
        with suppress(ClientDisconnect, OSError):
            await until_disconnect(receive, self.stream_response(send), self.job)

    async def frames(self):
        while True:
            try:
                event = await self.job.next()
            except ApiError as exc:
                event = exc.event(self.job.request_id)
                record("stream_error", request_id=event.request_id, code=event.code)
            yield f"event: {event.type}\ndata: {event.model_dump_json(exclude_none=True)}\n\n"
            if not isinstance(event, Status):
                return


async def send_answer(ws: WebSocket, job: Job):
    try:
        while True:
            event = await job.next()
            await ws.send_json(event.model_dump(exclude_none=True))
            if not isinstance(event, Status):
                return
    except ApiError as exc:
        record("stream_error", request_id=job.request_id, code=exc.code)
        await ws.send_json(exc.event(job.request_id).model_dump())
    finally:
        job.stopped.set()


def decode(message):
    try:
        data = json.loads(message["text"])
        # Preserve the old WS client's fail-closed consent semantics. REST uses strict bool.
        if isinstance(data, dict):
            data["public_only"] = data.get("public_only") is True
        return Question.model_validate(data)
    except (KeyError, ValueError, ValidationError, TypeError, RecursionError):
        raise invalid_input() from None


async def chat_socket(ws: WebSocket):
    if ws.headers.get("origin") not in ORIGINS:
        await ws.close(code=1008)
        return
    await ws.accept()
    runtime: Runtime = ws.app.state.runtime
    reply = None
    incoming = asyncio.create_task(ws.receive())
    try:
        while True:
            done, _ = await asyncio.wait([incoming] + ([reply] if reply else []),
                                         return_when=asyncio.FIRST_COMPLETED)
            if reply in done:
                reply.result()
                reply = None
            if incoming not in done:
                continue
            message = incoming.result()
            if message["type"] == "websocket.disconnect":
                break
            request_id = uuid4().hex
            try:
                if reply:
                    raise ApiError(409, "in_progress", "请等待当前问题结束。")
                query = decode(message)
                job = runtime.submit(request_id, query)
                reply = asyncio.create_task(send_answer(ws, job))
            except ApiError as exc:
                record("ws_error", request_id=request_id, code=exc.code)
                await ws.send_json(exc.event(request_id).model_dump())
            incoming = asyncio.create_task(ws.receive())
    except (WebSocketDisconnect, OSError):
        pass
    finally:
        tasks = [incoming]
        if reply:
            job.stopped.set()
            tasks.append(reply)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
