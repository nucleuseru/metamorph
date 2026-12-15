"""Tests for OS fd-level container log forwarding to apps/api."""

from __future__ import annotations

import json
from typing import Any

import httpx
from metamorph_engine.server.log_forwarder import EngineLogForwarder, sign_log_batch


def test_log_forwarder_signs_and_ships_raw_lines_without_stripping() -> None:
    """EngineLogForwarder preserves raw lines, signs with HMAC-SHA256, and drains on stop()."""
    received: list[tuple[str, dict[str, Any]]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        sig = request.headers.get("x-metamorph-signature", "")
        body = request.content
        assert sig == sign_log_batch(body, "test-log-secret")
        received.append((str(request.url), json.loads(body.decode("utf-8"))))
        return httpx.Response(200, json={"ok": True})

    forwarder = EngineLogForwarder(
        logs_url="https://api.example.com/internal/webhooks/engine/sess-1/logs",
        secret="test-log-secret",
        instance_id="sess-1",
        modalities=["video", "voice"],
        flush_interval_s=0.05,
        max_batch_size=10,
        http_transport=httpx.MockTransport(_handler),
    )
    forwarder.start(capture_fds=False)
    try:
        forwarder.enqueue_line("stdout", "#####[STREAM] chunk=1 in_frames=8 out_frames=8")
        forwarder.enqueue_line("stderr", "\rFetching 15 files:  50%|█████     |")
        forwarder.enqueue_line("stderr", "non-existing PPS 0 referenced")
    finally:
        forwarder.stop(timeout=2.0)

    assert len(received) >= 1
    url, first_payload = received[0]
    assert url == "https://api.example.com/internal/webhooks/engine/sess-1/logs"
    assert first_payload["instance_id"] == "sess-1"
    assert first_payload["modalities"] == ["video", "voice"]

    all_entries = [entry for _, payload in received for entry in payload["entries"]]
    assert [(e["stream"], e["line"]) for e in all_entries] == [
        ("stdout", "#####[STREAM] chunk=1 in_frames=8 out_frames=8"),
        ("stderr", "\rFetching 15 files:  50%|█████     |"),
        ("stderr", "non-existing PPS 0 referenced"),
    ]
