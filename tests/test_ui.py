"""Smoke tests for Repo 1 interactive Web UI endpoints."""

from __future__ import annotations

import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

from src.ui.app import FinetuneUIHandler


def test_finetune_ui_endpoints() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), FinetuneUIHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health") as resp:
            assert resp.status == 200
            assert json.loads(resp.read())["status"] == "ok"

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/extract",
            data=json.dumps({"text": "SoundPulse Headphones (SKU: SOU-123) paid $99 - great sound, late shipping", "backend": "mock"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read())
            assert data["schema_valid"] is True
            assert "USD" in data["formatted"]
    finally:
        server.shutdown()
        server.server_close()
