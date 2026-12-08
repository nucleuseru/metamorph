"""Tests for EdDSA JWKS JWT verification, HTTP auth, WS handshake, and auth refresh."""

from __future__ import annotations

import asyncio
import time
import types
from typing import Any, cast

import jwt
import pytest
from _testing import generate_ed25519_keypair, mint_jwt
from conftest import build_engine_test_settings, create_mock_engine_app
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect


def test_http_auth_enforces_eddsa_claims_and_modalities(
    jwks_signer: Ed25519PrivateKey,
) -> None:
    other_priv, _ = generate_ed25519_keypair()
    settings = build_engine_test_settings(
        enable_voice=True,
        enable_video=False,
        jwt_issuer="metamorph-api",
        jwt_audience="inst-1",
    )
    app = create_mock_engine_app(settings)

    with TestClient(app) as client:
        assert client.get("/session/status").status_code == 401

        bad_sig = mint_jwt(other_priv, iss="metamorph-api")
        bad_resp = client.get(
            "/session/status",
            headers={"Authorization": f"Bearer {bad_sig}"},
        )
        assert bad_resp.status_code == 401

        wrong_user = mint_jwt(jwks_signer, sub="user-999", iss="metamorph-api")
        wrong_user_resp = client.get(
            "/session/status",
            headers={"Authorization": f"Bearer {wrong_user}"},
        )
        assert wrong_user_resp.status_code == 403

        wrong_aud = mint_jwt(jwks_signer, aud="inst-other", iss="metamorph-api")
        wrong_aud_resp = client.get(
            "/session/status",
            headers={"Authorization": f"Bearer {wrong_aud}"},
        )
        assert wrong_aud_resp.status_code == 401

        expired = mint_jwt(jwks_signer, exp_offset_s=-60, iss="metamorph-api")
        expired_resp = client.get(
            "/session/status",
            headers={"Authorization": f"Bearer {expired}"},
        )
        assert expired_resp.status_code == 401

        voice_only = mint_jwt(jwks_signer, modalities=["voice"], iss="metamorph-api")
        resp = client.post(
            "/session/config",
            headers={"Authorization": f"Bearer {voice_only}"},
            json={"prompt": "turn into a knight"},
        )
        assert resp.status_code == 403

        wrong_modality = mint_jwt(jwks_signer, modalities=["video"], iss="metamorph-api")
        wrong_mod_resp = client.get(
            "/session/status",
            headers={"Authorization": f"Bearer {wrong_modality}"},
        )
        assert wrong_mod_resp.status_code == 403

        valid = mint_jwt(jwks_signer, modalities=["voice"], iss="metamorph-api")
        ok_resp = client.get(
            "/session/status",
            headers={"Authorization": f"Bearer {valid}"},
        )
        assert ok_resp.status_code == 200
        assert ok_resp.json()["user_id"] == "user-1"


def test_ws_first_message_auth_and_refresh(jwks_signer: Ed25519PrivateKey) -> None:
    settings = build_engine_test_settings(
        enable_voice=True, enable_video=False, ws_auth_timeout_s=0.3
    )
    app = create_mock_engine_app(settings)

    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws:
            msg = ws.receive_json()
            assert msg["type"] == "error"
            assert msg["code"] == "auth_timeout"
            with pytest.raises(WebSocketDisconnect) as exc_info:
                ws.receive_text()
            assert exc_info.value.code == 4001

        with client.websocket_connect("/ws/session") as ws:
            ws.send_bytes(b"\x01\x11\x00\x00\x00\x00\x00\x01" + b"\x00" * 8)
            msg = ws.receive_json()
            assert msg["code"] == "auth_required"

        token1 = mint_jwt(jwks_signer, modalities=["voice"])
        token2 = mint_jwt(jwks_signer, modalities=["voice"])
        with client.websocket_connect("/ws/session") as ws:
            ws.send_json({"type": "auth", "token": token1})
            auth_ok = ws.receive_json()
            assert auth_ok["type"] == "auth_ok"
            assert auth_ok["enabled_modalities"] == ["voice"]
            assert auth_ok["authorized_modalities"] == ["voice"]

            ws.send_json({"type": "auth_refresh", "token": token2})
            refreshed = ws.receive_json()
            assert refreshed["type"] == "auth_ok"
            assert refreshed["enabled_modalities"] == ["voice"]
            assert refreshed["authorized_modalities"] == ["voice"]


def test_ws_bearer_header_auth(jwks_signer: Ed25519PrivateKey) -> None:
    settings = build_engine_test_settings(enable_voice=False, enable_video=True)
    app = create_mock_engine_app(settings)
    token = mint_jwt(jwks_signer, modalities=["video"])

    with (
        TestClient(app) as client,
        client.websocket_connect(
            "/ws/session",
            headers={"Authorization": f"Bearer {token}"},
        ) as ws,
    ):
        auth_ok = ws.receive_json()
        assert auth_ok["type"] == "auth_ok"
        assert auth_ok["enabled_modalities"] == ["video"]
        assert auth_ok["authorized_modalities"] == ["video"]


JWKS_URL = "https://api.example.test/api/auth/jwks"
BA_ISSUER = "https://api.example.test"


def _better_auth_token(
    private_key: Ed25519PrivateKey,
    *,
    kid: str = "key-1",
    sub: str = "user-1",
    aud: str = BA_ISSUER,
    iss: str = BA_ISSUER,
    exp_offset_s: int = 300,
) -> str:
    now = int(time.time())
    payload = {"sub": sub, "iss": iss, "aud": aud, "iat": now, "exp": now + exp_offset_s}
    return jwt.encode(payload, private_key, algorithm="EdDSA", headers={"kid": kid})


def _jwks_app() -> Any:
    settings = build_engine_test_settings(
        enable_voice=True,
        enable_video=False,
        jwt_jwks_url=JWKS_URL,
        jwt_issuer=BA_ISSUER,
        jwt_audience=BA_ISSUER,
    )
    return create_mock_engine_app(settings)


def test_http_auth_via_jwks(jwks_signer: Ed25519PrivateKey) -> None:
    other_priv, _ = generate_ed25519_keypair()
    with TestClient(_jwks_app()) as client:
        ok = client.get(
            "/session/status",
            headers={"Authorization": f"Bearer {_better_auth_token(jwks_signer)}"},
        )
        assert ok.status_code == 200
        assert ok.json()["user_id"] == "user-1"

        def status(token: str) -> int:
            return client.get(
                "/session/status", headers={"Authorization": f"Bearer {token}"}
            ).status_code

        assert status(_better_auth_token(other_priv)) == 401
        assert status(_better_auth_token(jwks_signer, kid="unknown")) == 401
        assert status(_better_auth_token(jwks_signer, aud="https://evil.test")) == 401
        assert status(_better_auth_token(jwks_signer, iss="https://evil.test")) == 401
        assert status(_better_auth_token(jwks_signer, exp_offset_s=-60)) == 401
        assert status(_better_auth_token(jwks_signer, sub="user-999")) == 403


def test_ws_auth_via_jwks_defaults_to_engine_modality(
    jwks_signer: Ed25519PrivateKey,
) -> None:
    with (
        TestClient(_jwks_app()) as client,
        client.websocket_connect("/ws/session") as ws,
    ):
        ws.send_json({"type": "auth", "token": _better_auth_token(jwks_signer)})
        auth_ok = ws.receive_json()
        assert auth_ok["type"] == "auth_ok"
        assert auth_ok["enabled_modalities"] == ["voice"]
        assert auth_ok["authorized_modalities"] == ["voice"]


def test_no_verification_key_configured_rejects_tokens() -> None:
    priv, _ = generate_ed25519_keypair()
    app = create_mock_engine_app(build_engine_test_settings(jwt_jwks_url=None))
    with TestClient(app) as client:
        resp = client.get(
            "/session/status",
            headers={"Authorization": f"Bearer {mint_jwt(priv)}"},
        )
        assert resp.status_code == 401


def test_ws_token_expiry_watchdog_closes_idle_connection(
    jwks_signer: Ed25519PrivateKey,
) -> None:
    """Mid-session JWT expiry must trigger token_expired + 4001 close even when idle."""
    settings = build_engine_test_settings(jwt_leeway_s=0)
    app = create_mock_engine_app(settings)
    short_lived = mint_jwt(jwks_signer, modalities=["voice"], exp_offset_s=1)

    with (
        TestClient(app) as client,
        client.websocket_connect("/ws/session") as ws,
    ):
        ws.send_json({"type": "auth", "token": short_lived})
        assert ws.receive_json()["type"] == "auth_ok"
        expired_msg = ws.receive_json()
        assert expired_msg["type"] == "error"
        assert expired_msg["code"] == "token_expired"
        with pytest.raises(WebSocketDisconnect) as exc_info:
            ws.receive_text()
        assert exc_info.value.code == 4001


@pytest.mark.asyncio
async def test_ws_expiry_watchdog_unblocks_stuck_receive_and_releases_lease(
    jwks_signer: Ed25519PrivateKey,
) -> None:
    """Half-open client stuck inside websocket.receive() must still unwind cleanly on expiry."""
    from metamorph_engine.server.auth import JWTAuthenticator
    from metamorph_engine.server.lifecycle import LifecycleState
    from metamorph_engine.server.routes.ws import ws_session

    settings = build_engine_test_settings(jwt_leeway_s=0)
    authenticator = JWTAuthenticator(settings)
    short_lived = mint_jwt(jwks_signer, modalities=["voice"], exp_offset_s=1)

    events: list[str] = []
    sent_json: list[dict[str, Any]] = []
    closed_codes: list[int] = []
    stuck_receive: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()

    class _FakeLifecycle:
        state = LifecycleState.READY_IDLE

        async def register_connection(self, sub: str, supersede_cb: Any) -> str:
            del sub, supersede_cb
            events.append("registered")
            return "lease-1"

        async def release_connection(self, lease_id: str) -> None:
            events.append(f"released:{lease_id}")

    class _FakeManager:
        def get_bootstrap_status(self) -> Any:
            return types.SimpleNamespace(model_dump=lambda: {})

    app = types.SimpleNamespace(
        state=types.SimpleNamespace(
            settings=settings,
            authenticator=authenticator,
            lifecycle=_FakeLifecycle(),
            session_manager=_FakeManager(),
        )
    )

    class _HalfOpenWs:
        def __init__(self) -> None:
            self.app = app
            self.headers = {"authorization": f"Bearer {short_lived}"}

        async def accept(self) -> None:
            pass

        async def send_json(self, payload: dict[str, Any]) -> None:
            sent_json.append(payload)

        async def send_bytes(self, data: bytes) -> None:
            del data

        async def close(self, code: int = 1000, reason: str = "") -> None:
            del reason
            closed_codes.append(code)

        async def receive(self) -> dict[str, Any]:
            return await stuck_receive

    await asyncio.wait_for(ws_session(cast(Any, _HalfOpenWs())), timeout=3.0)
    assert closed_codes == [4001]
    assert any(m.get("code") == "token_expired" for m in sent_json)
    assert events == ["registered", "released:lease-1"]


def test_http_auth_binds_first_user_when_user_id_unset(
    jwks_signer: Ed25519PrivateKey,
) -> None:
    settings = build_engine_test_settings(user_id=None, enable_voice=True, enable_video=False)
    app = create_mock_engine_app(settings)

    alice = mint_jwt(jwks_signer, sub="alice", modalities=["voice"])
    bob = mint_jwt(jwks_signer, sub="bob", modalities=["voice"])

    with TestClient(app) as client:
        ok = client.get("/session/status", headers={"Authorization": f"Bearer {alice}"})
        assert ok.status_code == 200
        assert ok.json()["user_id"] == "alice"

        rejected = client.get("/session/status", headers={"Authorization": f"Bearer {bob}"})
        assert rejected.status_code == 403


def test_ws_auth_refresh_extends_expiry_past_initial_ttl(
    jwks_signer: Ed25519PrivateKey,
) -> None:
    settings = build_engine_test_settings(jwt_leeway_s=0)
    app = create_mock_engine_app(settings)
    short_lived = mint_jwt(jwks_signer, modalities=["voice"], exp_offset_s=1)
    longer_lived = mint_jwt(jwks_signer, modalities=["voice"], exp_offset_s=300)

    with (
        TestClient(app) as client,
        client.websocket_connect("/ws/session") as ws,
    ):
        ws.send_json({"type": "auth", "token": short_lived})
        assert ws.receive_json()["type"] == "auth_ok"

        ws.send_json({"type": "auth_refresh", "token": longer_lived})
        assert ws.receive_json()["type"] == "auth_ok"

        time.sleep(1.25)
        ws.send_json({"type": "ping", "t": 42})
        pong = ws.receive_json()
        assert pong["type"] == "pong"
        assert pong["t"] == 42
