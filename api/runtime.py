"""Bounded bridge from synchronous LangGraph streams to the ASGI event loop."""
import asyncio
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Event
from time import perf_counter

from pydantic import BaseModel, Field

from agent.service import AgentService
from api.observability import record
from api.schemas import (Answer, ApiError, Question, RetrievalRequest, Retrieved, Status,
                         service_error)
from rag.config import RAG_ENABLED
from rag.safety import SafetyGuard


class Settings(BaseModel):
    max_concurrency: int = Field(2, ge=1, le=16)
    timeout_seconds: float = Field(110, gt=0, le=600)
    preload: bool = False

    @classmethod
    def load(cls):
        return cls(**{key: os.environ["API_" + key.upper()] for key in cls.model_fields
                      if "API_" + key.upper() in os.environ})


class Job:
    def __init__(self, request_id, timeout):
        self.request_id = request_id
        self.loop = asyncio.get_running_loop()
        self.deadline = self.loop.time() + timeout
        self.stopped = Event()
        self.events = asyncio.Queue()

    def publish(self, value):
        if not self.stopped.is_set():
            self.loop.call_soon_threadsafe(self.events.put_nowait, value)

    async def next(self):
        try:
            async with asyncio.timeout_at(self.deadline):
                value = await self.events.get()
        except TimeoutError:
            self.stopped.set()
            raise ApiError(504, "timeout", "请求超时，请稍后重试。") from None
        if isinstance(value, ApiError):
            raise value
        return value


class Runtime:
    def __init__(self, service: AgentService, settings: Settings):
        self.service = service
        self.settings = settings
        self.pool = ThreadPoolExecutor(max_workers=settings.max_concurrency,
                                       thread_name_prefix="rag-inference")
        self.active: set[Job] = set()
        self.closing = False

    async def start(self):
        if self.settings.preload:
            await asyncio.get_running_loop().run_in_executor(self.pool, self.service.tools.warmup)
        record("startup", capacity=self.settings.max_concurrency, preload=self.settings.preload)

    async def close(self):
        self.closing = True
        for job in self.active:
            job.stopped.set()
        await asyncio.to_thread(self.pool.shutdown, wait=True, cancel_futures=True)
        self.service.tools.close()
        record("shutdown")

    def submit(self, request_id: str, query: Question):
        # Admission and completion callbacks run only on the event loop.
        if self.closing or len(self.active) >= self.settings.max_concurrency:
            raise ApiError(429, "busy", "服务繁忙，请稍后重试。")
        job = Job(request_id, self.settings.timeout_seconds)
        self.active.add(job)
        future = job.loop.run_in_executor(self.pool, self._run, job, query)
        # A cancelled client cannot release capacity while native inference is running.
        future.add_done_callback(lambda _: self.active.discard(job))
        return job

    def _run(self, job, query):
        start = perf_counter()
        outcome = "cancelled"
        try:
            if isinstance(query, RetrievalRequest):
                result = self._retrieve(job, query)
            else:
                result = self._chat(job, query)
            if job.stopped.is_set():
                return
            outcome = getattr(result, "status", "retrieved")
            job.publish(result)
        except ApiError as exc:
            outcome = exc.code
            job.publish(exc)
        except Exception as exc:
            outcome = type(exc).__name__
            job.publish(service_error())
        finally:
            record("inference", request_id=job.request_id, outcome=outcome,
                   elapsed_ms=round((perf_counter()-start)*1000))

    def _chat(self, job, query):
        stream = self.service.stream(query.question, public_only=query.public_only,
                                     stop_event=job.stopped)
        with closing(stream):
            # The graph has one rewrite and a fixed number of stages. Bound output even
            # if a future tool accidentally produces an endless progress stream.
            for i, raw in enumerate(stream):
                if job.stopped.is_set():
                    return
                if i >= 64:
                    raise service_error()
                if raw["type"] == "status":
                    job.publish(Status(**raw, request_id=job.request_id))
                elif raw["type"] == "done":
                    return Answer(**raw, request_id=job.request_id)
                else:
                    raise service_error()
        if not job.stopped.is_set():
            raise service_error()

    def _retrieve(self, job, query):
        tools = self.service.tools
        if not RAG_ENABLED:
            raise ApiError(503, "disabled", "知识检索尚未启用。")
        if (not query.public_only or SafetyGuard().check_input(query.question)
                or query.question not in tools.approved_questions()):
            raise ApiError(403, "not_approved", "请确认仅使用已审核的公开问题。")
        data = tools.retrieve(query.question, query.strategy, query.top_k)
        return Retrieved(request_id=job.request_id, strategy=query.strategy, evidence=data)
