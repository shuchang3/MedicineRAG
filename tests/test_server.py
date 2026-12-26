"""HTTP/WS transport tests, plus an opt-in live Agent round trip."""
import json
import os
import socket
import threading
import time
import unittest
from contextlib import contextmanager
from unittest.mock import Mock

from websockets.sync.client import connect
import uvicorn
from fastapi.testclient import TestClient

from api.server import create_app
from agent.service import AgentService
from agent.tools.rag_tools import RAGTools


@contextmanager
def running(service, **kwargs):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        config = uvicorn.Config(create_app(service, **kwargs), ws="websockets-sansio",
                                log_config=None, access_log=False, ws_max_size=8192)
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 10
            while not server.started:
                if not thread.is_alive() or time.monotonic() > deadline:
                    raise RuntimeError("ASGI startup failed")
                time.sleep(0.01)
            yield f"ws://127.0.0.1:{port}/ws/rag"
        finally:
            server.should_exit = True
            thread.join(timeout=10)
            if thread.is_alive():
                raise RuntimeError("ASGI shutdown failed")


def client(url, origin="http://127.0.0.1:8765"):
    return connect(url, origin=origin, proxy=None, close_timeout=2)


def submit(ws, question, consent=True):
    ws.send(json.dumps({"question": question, "public_only": consent}))
    events = []
    for _ in range(32):
        event = json.loads(ws.recv(timeout=150))
        events.append(event)
        if event["type"] in ("error", "done"):
            return events
    raise AssertionError("Missing terminal event")


class ServerTests(unittest.TestCase):
    def test_health(self):
        with TestClient(create_app()) as client:
            self.assertEqual(client.get("/api/health").json()["status"], "ok")

    def test_origin(self):
        from websockets.exceptions import InvalidStatus
        service = Mock()
        with running(service) as url:
            with self.assertRaises(InvalidStatus) as err:
                client(url, "https://example.org")
            self.assertEqual(err.exception.response.status_code, 403)
        service.stream.assert_not_called()

    def test_consent_and_session_isolation(self):
        tools = Mock()
        tools.approved_questions.return_value = {"公开问题"}
        with running(AgentService(rag_tools=tools)) as url, client(url) as ws:
            ws.send("[]")
            self.assertEqual(json.loads(ws.recv(timeout=3))["type"], "error")
            for consent in [False, "true", 1]:
                end = submit(ws, "公开问题", consent)[-1]
                self.assertEqual(end["status"], "external_api_blocked")
            for question in ["未审核题", "查找类似病例", "预测疾病", "帮我统计各疾病的病例数量"]:
                events = submit(ws, question)
                self.assertEqual(events[-1]["status"], "external_api_blocked")
                self.assertEqual(events[-1]["citations"], [])
            self.assertEqual(submit(ws, "病历号：测试")[-1]["status"], "blocked")
            self.assertEqual(submit(ws, "你好")[-1]["status"], "answered")
            self.assertEqual(submit(ws, None)[-1]["type"], "error")
        tools.search_knowledge.assert_not_called()


@unittest.skipUnless(os.getenv("RUN_AGENT_LIVE") == "1", "Requires approved paid DeepSeek calls")
class LiveAgentTest(unittest.TestCase):
    def test_reviewed_retry(self):
        from rag.config import DEEPSEEK_BASE_URL, POSTGRES_CONFIG
        self.assertIn(POSTGRES_CONFIG["host"], ("127.0.0.1", "::1", "localhost"))
        self.assertIn(DEEPSEEK_BASE_URL.rstrip("/"), ("https://api.deepseek.com", "https://api.deepseek.com/v1"))
        self.assertTrue(os.environ.get("DEEPSEEK_API_KEY"), "Missing DEEPSEEK_API_KEY")
        self.assertIn("default_transaction_read_only=on", os.getenv("PGOPTIONS", ""))
        tools = RAGTools()
        self.assertTrue(tools.agentic_enabled and tools.retry_demo and not tools.local_mode)
        # Observe only the public result and counters. Use the unchanged production tool.
        results = []
        search = tools.search_knowledge

        def record(*args, **kwargs):
            result = search(*args, **kwargs)
            results.append(result.data)
            return result

        tools.search_knowledge = record
        with running(AgentService(rag_tools=tools)) as url, client(url) as ws:
            events = submit(ws, "普通感冒一般会有哪些症状？")
        for event in events[:-1]:
            self.assertEqual(event["type"], "status")
            self.assertNotIn("answer", event)
            print(event["message"], flush=True)
        end = events[-1]
        self.assertEqual(end["type"], "done", end.get("message"))
        self.assertEqual(end["status"], "answered")
        self.assertEqual([c["doc_id"] for c in end["citations"]], ["knowledge_001"])
        self.assertIn("[S1]", end["answer"])
        self.assertEqual(len(results), 1)
        data = results[0]
        first, second = data["rounds"]
        self.assertEqual((first["strategy"], second["strategy"]), ("keyword", "hybrid"))
        self.assertGreater(first["missing_count"], 0)
        self.assertEqual(second["missing_count"], 0)
        for key in ("embedding_seconds", "dense_count", "keyword_count", "fusion_seconds"):
            self.assertGreater(second["trace"][key], 0)
        calls = [item["stage"] for item in data["calls"]]
        self.assertEqual(calls, ["grade", "grade", "generate", "verify"])
        print("verified", calls, "dense", second["trace"]["dense_count"],
              "keyword", second["trace"]["keyword_count"], "total_seconds", round(end["total_seconds"], 2))
