"""Tests for dedicated instance lifecycle, timeouts, single-user takeover, and webhooks."""

from __future__ import annotations

import asyncio
import threading
import time

import httpx
import pytest
from _testing import WebhookRecorder, mint_jwt
from conftest import build_engine_test_settings, create_mock_engine_app
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from fastapi.testclient import TestClient
from metamorph_engine.server.lifecycle import LifecycleState
from starlette.websockets import WebSocketDisconnect


def test_readiness_and_startup_idle_shutdown_fires_signed_webhook() -> None:
    recorder = WebhookRecorder(secret="webhook-secret")
    shutdown_called = False

    def _on_shutdown() -> None:
        nonlocal shutdown_called
        shutdown_called = True

    settings = build_engine_test_settings(
        startup_idle_timeout_s=0.25,
        disconnect_timeout_s=0.25,
        lifecycle_webhook_url="https://api.example.com/webhooks/engine",
        lifecycle_webhook_secret="webhook-secret",
    )
    app = create_mock_engine_app(
        settings,
        shutdown_callback=_on_shutdown,
        webhook_transport=recorder,
    )

    client_no_lifespan = TestClient(app)
    assert client_no_lifespan.get("/health").status_code == 200
    assert client_no_lifespan.get("/ready").status_code == 503

    with TestClient(app) as client:
        ready = client.get("/ready")
        assert ready.status_code == 200
        assert ready.json()["status"] == "ready"
        assert ready.json()["lifecycle_state"] == LifecycleState.READY_IDLE

        deadline = time.monotonic() + 2.0
        while not shutdown_called and time.monotonic() < deadline:
            time.sleep(0.05)

        assert shutdown_called is True
        assert client.get("/ready").status_code == 503

    event_names = [e.payload["event"] for e in recorder.events]
    assert event_names == ["ready", "shutting_down"]
    assert recorder.events[1].payload["reason"] == "startup_idle_timeout"


def test_disconnect_grace_timeout_and_reconnect_cancellation(
    jwks_signer: Ed25519PrivateKey,
) -> None:
    recorder = WebhookRecorder(secret="hook-secret")
    shutdown_called = False

    def _on_shutdown() -> None:
        nonlocal shutdown_called
        shutdown_called = True

    settings = build_engine_test_settings(
        startup_idle_timeout_s=5.0,
        disconnect_timeout_s=0.35,
        lifecycle_webhook_url="https://api.example.com/hooks",
        lifecycle_webhook_secret="hook-secret",
    )
    app = create_mock_engine_app(
        settings,
        shutdown_callback=_on_shutdown,
        webhook_transport=recorder,
    )
    token = mint_jwt(jwks_signer, modalities=["voice"])

    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws1:
            ws1.send_json({"type": "auth", "token": token})
            assert ws1.receive_json()["type"] == "auth_ok"

        time.sleep(0.10)
        assert shutdown_called is False

        with client.websocket_connect("/ws/session") as ws2:
            ws2.send_json({"type": "auth", "token": token})
            assert ws2.receive_json()["type"] == "auth_ok"
            time.sleep(0.35)
            assert shutdown_called is False

        deadline = time.monotonic() + 2.0
        while not shutdown_called and time.monotonic() < deadline:
            time.sleep(0.05)

        assert shutdown_called is True

    events = [e.payload["event"] for e in recorder.events]
    assert "ready" in events
    assert "connected" in events
    assert "disconnected" in events
    assert events[-1] == "shutting_down"


def test_single_user_takeover_closes_stale_socket_without_disconnect_countdown(
    jwks_signer: Ed25519PrivateKey,
) -> None:
    recorder = WebhookRecorder(secret="takeover-secret")
    settings = build_engine_test_settings(
        disconnect_timeout_s=0.25,
        lifecycle_webhook_url="https://api.example.com/hooks",
        lifecycle_webhook_secret="takeover-secret",
    )
    app = create_mock_engine_app(settings, webhook_transport=recorder)
    token = mint_jwt(jwks_signer, modalities=["voice"])

    with (
        TestClient(app) as client,
        client.websocket_connect("/ws/session") as ws1,
    ):
        ws1.send_json({"type": "auth", "token": token})
        assert ws1.receive_json()["type"] == "auth_ok"

        with client.websocket_connect("/ws/session") as ws2:
            ws2.send_json({"type": "auth", "token": token})
            assert ws2.receive_json()["type"] == "auth_ok"

            superseded = ws1.receive_json()
            assert superseded["type"] == "session_superseded"
            with pytest.raises(WebSocketDisconnect) as exc_info:
                ws1.receive_text()
            assert exc_info.value.code == 4009

            time.sleep(0.35)
            ws2.send_json({"type": "ping", "t": 123})
            pong = ws2.receive_json()
            assert pong["type"] == "pong"
            assert pong["t"] == 123

            status = client.get(
                "/session/status",
                headers={"Authorization": f"Bearer {token}"},
            ).json()
            assert status["connected"] is True
            assert status["lifecycle_state"] == LifecycleState.ACTIVE
        time.sleep(0.05)

    disconnected_events = [e for e in recorder.events if e.payload["event"] == "disconnected"]
    assert len(disconnected_events) == 1


def test_explicit_http_shutdown_triggers_teardown(
    jwks_signer: Ed25519PrivateKey,
) -> None:
    recorder = WebhookRecorder(secret="shutdown-secret")
    shutdown_called = False

    def _on_shutdown() -> None:
        nonlocal shutdown_called
        shutdown_called = True

    settings = build_engine_test_settings(
        lifecycle_webhook_url="https://api.example.com/hooks",
        lifecycle_webhook_secret="shutdown-secret",
    )
    app = create_mock_engine_app(
        settings,
        shutdown_callback=_on_shutdown,
        webhook_transport=recorder,
    )
    token = mint_jwt(jwks_signer)

    with TestClient(app) as client:
        resp = client.post("/session/shutdown", headers={"Authorization": f"Bearer {token}"})
        assert resp.status_code == 200
        assert resp.json()["status"] == "shutting_down"

        deadline = time.monotonic() + 2.0
        while not shutdown_called and time.monotonic() < deadline:
            time.sleep(0.05)

        assert shutdown_called is True


def test_async_startup_serves_health_and_503_ready_while_warming(
    monkeypatch: pytest.MonkeyPatch,
    jwks_signer: Ed25519PrivateKey,
) -> None:
    recorder = WebhookRecorder(secret="async-secret")
    gate = threading.Event()

    settings = build_engine_test_settings(
        async_startup=True,
        lifecycle_webhook_url="https://api.example.com/hooks",
        lifecycle_webhook_secret="async-secret",
    )
    app = create_mock_engine_app(settings, webhook_transport=recorder)
    orig_load = app.state.session_manager.load_and_warmup

    async def _gated_load() -> None:
        await asyncio.to_thread(gate.wait, 5.0)
        await orig_load()

    monkeypatch.setattr(app.state.session_manager, "load_and_warmup", _gated_load)
    token = mint_jwt(jwks_signer)

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        r_warming = client.get("/ready")
        assert r_warming.status_code == 503
        assert r_warming.json()["status"] == "warming"

        assert (
            client.post(
                "/session/config",
                headers={"Authorization": f"Bearer {token}"},
                json={"prompt": "test"},
            ).status_code
            == 503
        )

        with client.websocket_connect("/ws/session") as ws:
            ws.send_json({"type": "auth", "token": token})
            err = ws.receive_json()
            assert err["type"] == "error"
            assert err["code"] == "warming"
            with pytest.raises(WebSocketDisconnect) as exc_info:
                ws.receive_text()
            assert exc_info.value.code == 1013

        gate.set()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            r_ready = client.get("/ready")
            if r_ready.status_code == 200:
                break
            time.sleep(0.02)
        assert client.get("/ready").status_code == 200
        assert [e.payload["event"] for e in recorder.events] == ["ready"]


def test_async_startup_failure_triggers_shutdown_webhook(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder = WebhookRecorder(secret="fail-secret")
    shutdown_called = False

    def _on_shutdown() -> None:
        nonlocal shutdown_called
        shutdown_called = True

    settings = build_engine_test_settings(
        async_startup=True,
        lifecycle_webhook_url="https://api.example.com/hooks",
        lifecycle_webhook_secret="fail-secret",
    )
    app = create_mock_engine_app(
        settings,
        shutdown_callback=_on_shutdown,
        webhook_transport=recorder,
    )

    async def _boom() -> None:
        raise RuntimeError("missing weights")

    monkeypatch.setattr(app.state.session_manager, "load_and_warmup", _boom)

    with TestClient(app) as client:
        deadline = time.monotonic() + 2.0
        while not shutdown_called and time.monotonic() < deadline:
            time.sleep(0.02)

        assert shutdown_called is True
        r = client.get("/ready")
        assert r.status_code == 503
        assert r.json()["status"] == "shutting_down"

    events = [e.payload["event"] for e in recorder.events]
    assert events == ["shutting_down"]
    assert "startup_failed: missing weights" in recorder.events[0].payload["reason"]


def test_ready_webhook_retries_after_transient_5xx_and_delivers() -> None:
    attempts = 0
    delivered: list[str] = []

    class _FlakyWebhookTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                return httpx.Response(503, text="temporarily unavailable")
            delivered.append(request.headers["x-metamorph-signature"])
            return httpx.Response(200, json={"ok": True})

    settings = build_engine_test_settings(
        lifecycle_webhook_url="https://api.example.com/webhooks/engine",
        lifecycle_webhook_secret="retry-secret",
    )
    app = create_mock_engine_app(settings, webhook_transport=_FlakyWebhookTransport())

    with TestClient(app) as client:
        assert client.get("/ready").status_code == 200

    assert attempts >= 2
    assert len(delivered) >= 1
