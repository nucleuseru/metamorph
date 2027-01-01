"""Tests for EdDSA JWKS JWT verification, HTTP WebRTC auth, and DataChannel auth refresh."""

from __future__ import annotations

import time
from typing import Any

import jwt
import pytest
from _testing import SAMPLE_OFFER_SDP, generate_ed25519_keypair, mint_jwt
from conftest import build_engine_test_settings, create_mock_engine_app
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from fastapi.testclient import TestClient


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
        assert client.post("/webrtc/offer", json={"sdp": SAMPLE_OFFER_SDP}).status_code == 401

        bad_sig = mint_jwt(other_priv, iss="metamorph-api")
        assert (
            client.get(
                "/session/status", headers={"Authorization": f"Bearer {bad_sig}"}
            ).status_code
            == 401
        )

        wrong_user = mint_jwt(jwks_signer, sub="user-999", iss="metamorph-api")
        assert (
            client.get(
                "/session/status", headers={"Authorization": f"Bearer {wrong_user}"}
            ).status_code
            == 403
        )

        wrong_aud = mint_jwt(jwks_signer, aud="inst-other", iss="metamorph-api")
        assert (
            client.get(
                "/session/status", headers={"Authorization": f"Bearer {wrong_aud}"}
            ).status_code
            == 401
        )

        expired = mint_jwt(jwks_signer, exp_offset_s=-60, iss="metamorph-api")
        assert (
            client.get(
                "/session/status", headers={"Authorization": f"Bearer {expired}"}
            ).status_code
            == 401
        )

        voice_only = mint_jwt(jwks_signer, modalities=["voice"], iss="metamorph-api")
        resp = client.post(
            "/session/config",
            headers={"Authorization": f"Bearer {voice_only}"},
            json={"prompt": "turn into a knight"},
        )
        assert resp.status_code == 403

        wrong_modality = mint_jwt(jwks_signer, modalities=["video"], iss="metamorph-api")
        assert (
            client.get(
                "/session/status", headers={"Authorization": f"Bearer {wrong_modality}"}
            ).status_code
            == 403
        )

        valid = mint_jwt(jwks_signer, modalities=["voice"], iss="metamorph-api")
        ok_resp = client.get(
            "/session/status",
            headers={"Authorization": f"Bearer {valid}"},
        )
        assert ok_resp.status_code == 200
        assert ok_resp.json()["user_id"] == "user-1"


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


def test_no_verification_key_configured_rejects_tokens() -> None:
    priv, _ = generate_ed25519_keypair()
    app = create_mock_engine_app(build_engine_test_settings(jwt_jwks_url=None))
    with TestClient(app) as client:
        resp = client.get(
            "/session/status",
            headers={"Authorization": f"Bearer {mint_jwt(priv)}"},
        )
        assert resp.status_code == 401


def test_webrtc_token_expiry_watchdog_closes_peer(
    jwks_signer: Ed25519PrivateKey,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mid-session JWT expiry must emit token_expired over DataChannel and tear down peer."""
    monkeypatch.setattr("metamorph_engine.server.auth.JWT_LEEWAY_S", 0)
    monkeypatch.setattr("metamorph_engine.webrtc.manager.JWT_LEEWAY_S", 0)
    settings = build_engine_test_settings()
    app = create_mock_engine_app(settings)
    short_lived = mint_jwt(jwks_signer, modalities=["voice"], exp_offset_s=1)

    with TestClient(app) as client:
        resp = client.post(
            "/webrtc/offer",
            headers={"Authorization": f"Bearer {short_lived}"},
            json={"sdp": SAMPLE_OFFER_SDP},
        )
        assert resp.status_code == 201
        peer = app.state.test_webrtc_hub.latest

        deadline = time.monotonic() + 3.0
        while not peer.closed and time.monotonic() < deadline:
            time.sleep(0.05)

        assert peer.closed is True
        assert any(m.get("code") == "token_expired" for m in peer.control_out)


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


def test_datachannel_auth_refresh_extends_expiry_past_initial_ttl(
    jwks_signer: Ed25519PrivateKey,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("metamorph_engine.server.auth.JWT_LEEWAY_S", 0)
    monkeypatch.setattr("metamorph_engine.webrtc.manager.JWT_LEEWAY_S", 0)
    settings = build_engine_test_settings()
    app = create_mock_engine_app(settings)
    short_lived = mint_jwt(jwks_signer, modalities=["voice"], exp_offset_s=1)
    longer_lived = mint_jwt(jwks_signer, modalities=["voice"], exp_offset_s=300)

    with TestClient(app) as client:
        resp = client.post(
            "/webrtc/offer",
            headers={"Authorization": f"Bearer {short_lived}"},
            json={"sdp": SAMPLE_OFFER_SDP},
        )
        assert resp.status_code == 201
        peer = app.state.test_webrtc_hub.latest

        peer.inject_control({"type": "auth_refresh", "token": longer_lived})
        assert any(m.get("type") == "auth_ok" for m in peer.control_out)

        time.sleep(1.25)
        assert peer.closed is False
        peer.inject_control({"type": "ping", "t": 42})
        assert any(m.get("type") == "pong" and m.get("t") == 42 for m in peer.control_out)
