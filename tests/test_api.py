"""P10 transport, admission, cancellation and lifecycle tests."""
import json
import os
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from agent.service import AgentService
from agent.contracts import ToolResult
from agent.tools.rag_tools import RAGTools
from api.observability import log
from api.runtime import Settings
from api.server import create_app
from test_server import running, client as ws_client

QUESTION = {"question": "普通感冒一般会有哪些症状？", "public_only": True}


def sse(lines):
    name = None
    for line in lines:
        if line.startswith("event: "):
            name = line[7:]
        if line.startswith("data: "):
            data = json.loads(line[6:])
            if name != data["type"]:
                raise AssertionError("SSE type mismatch")
            yield data


class Probe:
    """A synchronous model stand-in; its work cannot be forcibly interrupted."""
    def __init__(self):
        self.tools = RAGTools()
        self.entered = threading.Event()
        self.release = threading.Event()
        self.stop = None
        self.finished = threading.Event()

    def stream(self, question, public_only, *, stop_event):
        self.stop = stop_event
        self.entered.set()
        yield {"type": "status", "stage": "retrieve", "message": "检索中", "attempt": 1}
        try:
            if question == "slow":
                self.release.wait(timeout=6)
            if question == "fail":
                raise RuntimeError("DO_NOT_LOG_ME")
            if question == "draft":
                yield {"type": "delta", "text": "DO_NOT_PUBLISH"}
            yield {"type": "done", "status": "answered", "answer": question, "citations": [],
                   "total_seconds": 0.1, "retrieval_seconds": 0.02, "disclaimer": ""}
        finally:
            self.finished.set()


def open_client(case, service=None, **overrides):
    app = create_app(service, settings=Settings(**overrides))
    return case.enterContext(TestClient(app))


class Contracts(unittest.TestCase):
    def test_catalog_and_swagger(self):
        c = open_client(self)
        self.assertEqual(c.get("/docs").status_code, 200)
        self.assertEqual(c.get("/_swagger/swagger-ui-bundle.js").status_code, 200)
        schema = c.get("/openapi.json").json()
        self.assertIn("/ws/rag", schema["x-websocket"]["paths"])
        content = schema["paths"]["/api/chat/stream"]["post"]["responses"]["200"]["content"]
        self.assertIn("text/event-stream", content)
        self.assertIn("Question", schema["components"]["schemas"])
        self.assertEqual(c.get("/api/ready").json()["embedding_loaded"], False)
        page = c.get("/api/knowledge?limit=1").json()
        self.assertEqual((page["total"], len(page["items"])), (3, 1))
        self.assertEqual(c.get("/api/knowledge/knowledge_001").json(), page["items"][0])
        self.assertEqual(c.get("/api/knowledge/unknown").json()["code"], "not_found")
        self.assertEqual(c.get("/api/knowledge?limit=0").status_code, 422)
        self.assertEqual(c.get("/api/chat").status_code, 405)
        rows = c.get("/api/evaluations?subset=challenge").json()
        self.assertEqual([r["correct"] for r in rows], [3, 5, 5])
        self.assertEqual(c.get("/api/evaluations?subset=invalid").status_code, 422)

    def test_unhandled_error_redaction(self):
        service = AgentService()
        c = open_client(self, service)
        with self.assertLogs(log, "INFO") as logs, patch.object(
                service.tools, "model_state", side_effect=RuntimeError("PRIVATE_TEXT")):
            r = c.get("/api/ready")
        self.assertEqual(r.status_code, 500)
        self.assertEqual(r.json()["request_id"], r.headers["x-request-id"])
        self.assertNotIn("PRIVATE_TEXT", r.text + str(logs.output))

    def test_validation_is_strict_and_redacted(self):
        c = open_client(self)
        for payload in [{}, {"question": "  "}, {"question": "x"*1001},
                        {"question": "sensitive", "public_only": "true"},
                        {"question": "sensitive", "prompt": "override"}]:
            r = c.post("/api/chat", json=payload)
            self.assertEqual(r.status_code, 422)
            self.assertEqual(r.json()["request_id"], r.headers["x-request-id"])
            self.assertNotIn("sensitive", r.text)
        self.assertEqual(c.post("/api/retrieve", json={**QUESTION, "top_k": 6}).status_code, 422)
        self.assertEqual(c.post("/api/chat/stream", content=b"{", headers={
            "Content-Type": "application/json"}).status_code, 422)

    def test_retrieval_checks_consent(self):
        service = AgentService()
        c = open_client(self, service)
        with patch("api.runtime.RAG_ENABLED", True), patch.object(service.tools, "retrieve", return_value=[]) as retrieve:
            for query in [{"question": QUESTION["question"]}, {"question": "unknown", "public_only": True}]:
                self.assertEqual(c.post("/api/retrieve", json=query).status_code, 403)
            retrieve.assert_not_called()
            response = c.post("/api/retrieve", json={**QUESTION, "strategy": "keyword"})
            self.assertEqual(response.json()["evidence"], [])
            retrieve.assert_called_once_with(QUESTION["question"], "keyword", 3)

    def test_rest_and_sse_business_denial(self):
        c = open_client(self)
        query = {"question": "未审核问题", "public_only": True}
        end = c.post("/api/chat", json=query).json()
        self.assertEqual(end["status"], "external_api_blocked")
        r = c.post("/api/chat/stream", json=query)
        self.assertTrue(r.headers["content-type"].startswith("text/event-stream"))
        events = list(sse(r.iter_lines()))
        self.assertEqual([e["type"] for e in events], ["status", "done"])
        self.assertEqual(events[-1]["status"], end["status"])
        self.assertEqual({e["request_id"] for e in events}, {r.headers["x-request-id"]})
        self.assertNotEqual(end["request_id"], events[0]["request_id"])

    def test_no_draft_or_exception_details(self):
        c = open_client(self, Probe())
        with self.assertLogs(log, "INFO") as logs:
            for question in ("draft", "fail"):
                r = c.post("/api/chat", json={"question": question})
                self.assertEqual((r.status_code, r.json()["code"]), (502, "inference_failed"))
                stream = c.post("/api/chat/stream", json={"question": question})
                self.assertEqual([e["type"] for e in sse(stream.iter_lines())], ["status", "error"])
                self.assertNotIn("DO_NOT_", stream.text + r.text)
            reply = c.post("/api/chat", json={"question": "private-user-question"})
        fields = [json.loads(r.getMessage()) for r in logs.records]
        self.assertTrue(any(f.get("request_id") == reply.headers["x-request-id"] for f in fields))
        self.assertNotIn("DO_NOT_", str(fields))
        self.assertNotIn("private-user-question", str(fields))

    def test_preload_once_and_release(self):
        service = AgentService()
        with patch("rag.embedding.EmbeddingService") as model:
            with TestClient(create_app(service, settings=Settings(preload=True))) as c:
                for _ in range(2):
                    self.assertTrue(c.get("/api/ready").json()["embedding_loaded"])
                model.assert_called_once()
            self.assertFalse(service.tools.model_state()["embedding_loaded"])


class Concurrency(unittest.TestCase):
    def test_shared_graph_isolates_concurrent_answers(self):
        rendezvous = threading.Barrier(2, timeout=4)
        tools = RAGTools()

        def search(question, public_only, progress):
            progress({"type": "status", "message": question, "stage": "retrieve"})
            rendezvous.wait()
            return ToolResult("search_knowledge", True, {"answer": question, "status": "answered"})

        with patch.object(tools, "approved_questions", return_value={"甲", "乙"}), \
                patch.object(tools, "search_knowledge", side_effect=search), \
                TestClient(create_app(AgentService(rag_tools=tools), settings=Settings(max_concurrency=2))) as c:
            def request(q):
                return c.post("/api/chat", json={"question": q, "public_only": True}).raise_for_status().json()
            with ThreadPoolExecutor(2) as pool:
                a, b = pool.map(request, ["甲", "乙"])
            self.assertEqual((a["answer"], b["answer"]), ("甲", "乙"))
            self.assertNotEqual(a["request_id"], b["request_id"])

    def test_sse_terminal_timeout(self):
        service = Probe()
        c = open_client(self, service, timeout_seconds=0.25)
        try:
            r = c.post("/api/chat/stream", json={"question": "slow"})
            events = list(sse(r.iter_lines()))
            self.assertEqual([e["type"] for e in events], ["status", "error"])
            self.assertEqual(events[-1]["code"], "timeout")
        finally:
            service.release.set()

    def test_parallel_admission_and_fast_rejection(self):
        service = Probe()
        c = open_client(self, service, max_concurrency=2)
        with ThreadPoolExecutor(1) as pool:
            waiting = pool.submit(c.post, "/api/chat", json={"question": "slow"})
            try:
                self.assertTrue(service.entered.wait(3))
                self.assertEqual(c.get("/api/ready").json()["active"], 1)
                self.assertEqual(c.post("/api/chat", json={"question": "quick"}).json()["answer"], "quick")
                self.assertFalse(waiting.done())
            finally:
                service.release.set()
            self.assertEqual(waiting.result(3).json()["answer"], "slow")

    def test_timeout_keeps_slot_until_worker_exits(self):
        service = Probe()
        c = open_client(self, service, max_concurrency=1, timeout_seconds=0.2)
        try:
            self.assertEqual(c.post("/api/chat", json={"question": "slow"}).status_code, 504)
            self.assertTrue(service.stop.is_set())
            busy = c.post("/api/chat/stream", json=QUESTION)
            self.assertEqual(busy.status_code, 429)
            self.assertEqual(busy.json()["code"], "busy")
            self.assertEqual(busy.headers["retry-after"], "1")
        finally:
            service.release.set()
        self.assertTrue(service.finished.wait(2))
        for _ in range(40):
            if c.get("/api/ready").json()["active"] == 0:
                break
            time.sleep(.02)
        self.assertEqual(c.post("/api/chat", json={"question": "quick"}).status_code, 200)

    def test_sse_is_incremental_and_disconnect_stops_worker(self):
        service = Probe()
        with running(service) as url:
            endpoint = url.replace("ws://", "http://").replace("/ws/rag", "/api/chat/stream")
            try:
                with httpx.stream("POST", endpoint, json={"question": "slow"}, trust_env=False, timeout=3) as r:
                    self.assertEqual(next(sse(r.iter_lines()))["type"], "status")
                    self.assertFalse(service.finished.is_set())
                self.assertTrue(service.stop.wait(2))
            finally:
                service.release.set()

    def test_ws_disconnect_stops_worker(self):
        service = Probe()
        with running(service) as url:
            try:
                with ws_client(url.replace("/ws/rag", "/ws/chat")) as socket:
                    socket.send(json.dumps({"question": "slow"}))
                    self.assertEqual(json.loads(socket.recv(timeout=3))["type"], "status")
                self.assertTrue(service.stop.wait(2))
            finally:
                service.release.set()


@unittest.skipUnless(os.getenv("RUN_API_LOCAL") == "1", "Requires P6 and local BGE-M3")
class LocalApi(unittest.TestCase):
    def test_real_local_apis(self):
        self.assertEqual(os.getenv("RAG_P6_LOCAL"), "1")
        self.assertFalse(os.getenv("DEEPSEEK_API_KEY"))
        self.assertIn("default_transaction_read_only=on", os.getenv("PGOPTIONS", ""))
        service = AgentService()
        with running(service, settings=Settings(timeout_seconds=150)) as url:
            host = url.replace("ws://", "http://").removesuffix("/ws/rag")
            with httpx.Client(base_url=host, timeout=165, trust_env=False) as c:
                self.assertEqual(c.get("/api/knowledge").json()["total"], 21)
                retrieval = c.post("/api/retrieve", json=QUESTION).raise_for_status().json()
                self.assertIn("knowledge_001", [d["doc_id"] for d in retrieval["evidence"]])
                self.assertTrue(c.get("/api/ready").json()["embedding_loaded"])
                question = {"question": "哮喘的表现及常见诱因有哪些？", "public_only": True}
                end = c.post("/api/chat", json=question).raise_for_status().json()
                self.assertEqual(end["status"], "answered")
                self.assertEqual({item["doc_id"] for item in end["citations"]}, {"p6_02", "p6_03"})
                with c.stream("POST", "/api/chat/stream", json=question) as r:
                    events = list(sse(r.iter_lines()))
                self.assertEqual(events[-1]["answer"], end["answer"])
                self.assertIn("verify", [e.get("stage") for e in events[:-1]])
                print("P6 shared service", len(events), "events", len(end["citations"]), "citations")
        self.assertFalse(service.tools.model_state()["embedding_loaded"])
