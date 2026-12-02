"""Shared pytest fixtures and dummy app helpers for metamorph-shared tests."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from fastapi import FastAPI
from metamorph_shared.app_factory import create_engine_app
from metamorph_shared.assets import BaseAssetLoader
from metamorph_shared.config import BaseEngineSettings
from metamorph_shared.protocol import (
    BootstrapStatus,
    ConfigUpdateResponse,
    FrameFlags,
    Modality,
    SessionConfigPatch,
    SyncTelemetry,
    Track,
)
from metamorph_shared.session import ModalityForbiddenError, zero_sync_telemetry
from metamorph_shared.testing import jwks_for


@pytest.fixture
def jwks_signer(monkeypatch: pytest.MonkeyPatch) -> Ed25519PrivateKey:
    """Generate an Ed25519 keypair and serve its public JWK via PyJWKClient."""
    from metamorph_shared.testing import generate_ed25519_keypair

    private_key, _ = generate_ed25519_keypair()
    jwks = jwks_for(private_key, "key-1")
    monkeypatch.setattr(jwt.PyJWKClient, "fetch_data", lambda self: jwks)
    return private_key


class DummySettings(BaseEngineSettings):
    """Minimal concrete settings for testing shared auth/lifecycle/routes."""

    test_modalities: tuple[Modality, ...] = ("voice", "video")

    @property
    def enabled_modalities(self) -> tuple[Modality, ...]:
        return self.test_modalities


class _DummyStream:
    def __init__(self, session_id: str = "sess-1") -> None:
        self.session_id = session_id

    def started_payload(self, assets: BootstrapStatus) -> dict[str, Any]:
        return {"type": "started", "session_id": self.session_id, "assets": assets.model_dump()}

    async def submit_binary_frame(
        self,
        *,
        track: Track,
        codec: int,
        flags: FrameFlags,
        seq: int,
        pts_us: int,
        payload: memoryview,
    ) -> None:
        return None


class _DummySessionManager:
    def __init__(self, settings: DummySettings, _asset_loader: BaseAssetLoader) -> None:
        self._settings = settings
        self.active_stream: _DummyStream | None = None

    async def load_and_warmup(self) -> None:
        return None

    async def bootstrap_assets(self) -> None:
        return None

    def get_bootstrap_status(self) -> BootstrapStatus:
        return BootstrapStatus(
            has_prompt=False,
            prompt_preview=None,
            has_ref_image=False,
            has_ref_audio=False,
            voice_ready="voice" in self._settings.enabled_modalities,
            video_ready="video" in self._settings.enabled_modalities,
        )

    def get_sync_telemetry(self) -> SyncTelemetry:
        return zero_sync_telemetry()

    async def apply_config_patch(
        self,
        patch: SessionConfigPatch,
        *,
        authorized_modalities: tuple[Modality, ...],
        ref_image_bytes: bytes | None = None,
        ref_audio_bytes: bytes | None = None,
        hot_swap_active: bool = True,
    ) -> ConfigUpdateResponse:
        if patch.prompt is not None and "video" not in authorized_modalities:
            raise ModalityForbiddenError("Video modality not authorized.")
        return ConfigUpdateResponse(
            ok=True,
            hot_swapped=False,
            assets=self.get_bootstrap_status(),
        )

    async def start_stream(
        self,
        *,
        patch: SessionConfigPatch,
        authorized_modalities: tuple[Modality, ...],
        send_bytes_cb: Callable[[bytes], Awaitable[None]],
        send_json_cb: Callable[[dict[str, Any]], Awaitable[None]],
        session_id: str | None = None,
    ) -> _DummyStream:
        self.active_stream = _DummyStream(session_id or "sess-1")
        return self.active_stream

    async def stop_stream(self, stream: Any = None) -> None:
        self.active_stream = None

    async def shutdown_pipelines(self) -> None:
        self.active_stream = None


def build_shared_test_settings(**overrides: Any) -> DummySettings:
    """Build fast mock settings for shared unit & integration tests."""
    defaults: dict[str, Any] = {
        "async_startup": False,
        "instance_id": "inst-1",
        "user_id": "user-1",
        "jwt_jwks_url": "https://api.example.test/.well-known/engine-jwks.json",
        "startup_idle_timeout_s": 10.0,
        "disconnect_timeout_s": 5.0,
        "ws_auth_timeout_s": 1.0,
    }
    defaults.update(overrides)
    return DummySettings(**defaults)


def create_shared_test_app(
    settings: DummySettings | None = None,
    *,
    shutdown_callback: Callable[[], None] | None = None,
    webhook_transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    cfg = settings or build_shared_test_settings()
    return create_engine_app(
        title="metamorph-shared-test",
        settings=cfg,
        asset_loader_factory=lambda s, t: BaseAssetLoader(s, http_transport=t),
        session_manager_factory=lambda s, a: _DummySessionManager(s, a),
        shutdown_callback=shutdown_callback,
        webhook_transport=webhook_transport,
    )
