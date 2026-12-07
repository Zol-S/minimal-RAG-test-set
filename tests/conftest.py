import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


class _Handler(BaseHTTPRequestHandler):
    calls = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        q = body["question"]
        type(self).calls.append(q)
        if "boom" in q:
            self.send_response(500)
            self.end_headers()
            self.wfile.write(b"server exploded")
            return
        payload = {
            "answer": f"answer to {q}",
            "chunks": [
                {"chunk_id": 1, "score": 0.9, "text": "paris is the capital of france"},
                {"chunk_id": 2, "score": None, "text": "unrelated text"},
            ],
            "llm_calls": 2,
            "latency_s": 0.5,
            "steps": [
                {"type": "llm", "latency_ms": 10},
                {"type": "tool_call", "name": "search", "args": {"query": q}, "chunks": [], "latency_ms": 5},
                {"type": "final_answer", "text": "step answer"},
            ],
        }
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


@pytest.fixture
def stub_agent():
    _Handler.calls = []
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/agent", _Handler.calls
    server.shutdown()
