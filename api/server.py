"""Local-only Flask-Sock adapter shared by the Vue dev proxy and smoke tests."""
import json
from contextlib import closing
from pathlib import Path

from flask import Flask, abort, request, send_file
from flask_sock import Sock
from simple_websocket import ConnectionClosed

from agent.service import AgentService

ORIGINS = frozenset({"http://localhost:8765", "http://127.0.0.1:8765"})


def create_app(service=None):
    app = Flask(__name__)
    app.config["SOCK_SERVER_OPTIONS"] = {"ping_interval": 25, "max_message_size": 8192}
    sock = Sock(app)
    agent = service if service is not None else AgentService()

    @app.get("/api/health")
    def health():
        return {"status": "ok", "service": "MedicineRAG"}

    @app.get("/")
    @app.get("/rag-demo")
    def demo():
        return send_file(Path(__file__).resolve().parents[1] / "rag/demo.html")

    @app.before_request
    def validate_origin():
        if request.path == "/ws/rag" and request.headers.get("Origin") not in ORIGINS:
            abort(403)

    @sock.route("/ws/rag")
    def rag_socket(ws):
        try:
            while (raw := ws.receive()) is not None:
                try:
                    payload = json.loads(raw)
                    if not isinstance(payload, dict):
                        raise ValueError
                except (ValueError, TypeError, RecursionError):
                    ws.send(json.dumps({"type": "error", "message": "Invalid JSON"}))
                    continue
                with closing(agent.stream(payload.get("question"),
                                          public_only=payload.get("public_only") is True)) as events:
                    for event in events:
                        ws.send(json.dumps(event, ensure_ascii=False))
        except ConnectionClosed:
            return

    return app


def main():
    create_app().run(host="127.0.0.1", port=8765, debug=False, use_reloader=False, threaded=True)
