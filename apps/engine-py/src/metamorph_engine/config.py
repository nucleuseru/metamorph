"""Runtime configuration for metamorph-engine."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from metamorph_engine.server.protocol import Modality

VIDEO_LANDSCAPE_WIDTH = 1248
VIDEO_LANDSCAPE_HEIGHT = 720
VIDEO_FPS = 16


def default_vendor_dir() -> Path:
    """Resolve the repository vendor/ directory relative to this package."""
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "vendor"
        if candidate.is_dir():
            return candidate
    return Path.cwd() / "vendor"


class EngineSettings(BaseSettings):
    """Minimal environment-driven settings for unified Seed-VC + JoyAI-Video-Edit instances."""

    model_config = SettingsConfigDict(
        env_prefix="ENGINE_",
        env_file=".env",
        extra="ignore",
    )

    # Server
    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1, le=65535)
    log_level: str = "info"
    cors_origins: str = "*"

    # Instance identity & auth (EdDSA / Ed25519 JWT via JWKS)
    instance_id: str = "local-instance"
    user_id: str | None = None
    jwt_jwks_url: str | None = None
    jwt_audience: str | None = None
    jwt_issuer: str | None = None

    # Lifecycle & webhooks
    startup_idle_timeout_s: float = Field(default=120.0, gt=0.0)
    disconnect_timeout_s: float = Field(default=30.0, gt=0.0)
    lifecycle_webhook_url: str | None = None
    lifecycle_webhook_secret: str | None = None

    # Runtime & modalities (720p @ 16 FPS on RTX PRO 6000 for video; Ampere+ GPU for voice-only)
    backend: Literal["gpu", "mock"] = "gpu"
    enable_voice: bool = True
    enable_video: bool = True
    video_orientation: Literal["landscape", "portrait"] = "landscape"
    warmup_on_startup: bool = True
    async_startup: bool = True
    vendor_dir: str | None = None

    # Model & compile-cache paths / S3 URLs
    voice_model_dir: str = "/models"
    video_model_dir: str = "/models/checkpoints"
    video_cache_dir: str = "/tmp/metamorph-cache"
    video_compile_cache_url: str | None = None
    video_compile_cache_upload_url: str | None = None

    # Reference asset bootstrap & allowlist
    allowed_asset_hosts: str = ""
    initial_prompt: str | None = None
    initial_ref_image_url: str | None = None
    initial_ref_audio_url: str | None = None

    @property
    def enabled_modalities(self) -> tuple[Modality, ...]:
        """Return the modalities enabled on this engine instance."""
        mods: list[Modality] = []
        if self.enable_voice:
            mods.append("voice")
        if self.enable_video:
            mods.append("video")
        return tuple(mods)

    @property
    def video_width(self) -> int:
        """Return locked 720p video width for the configured orientation."""
        return (
            VIDEO_LANDSCAPE_HEIGHT
            if self.video_orientation == "portrait"
            else VIDEO_LANDSCAPE_WIDTH
        )

    @property
    def video_height(self) -> int:
        """Return locked 720p video height for the configured orientation."""
        return (
            VIDEO_LANDSCAPE_WIDTH
            if self.video_orientation == "portrait"
            else VIDEO_LANDSCAPE_HEIGHT
        )

    @property
    def video_fps(self) -> int:
        """Return locked video frame rate (16 FPS)."""
        return VIDEO_FPS

    @property
    def cors_origins_list(self) -> list[str]:
        """Parse comma-separated CORS origins."""
        items = [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]
        return items or ["*"]

    @property
    def allowed_asset_hosts_set(self) -> set[str]:
        """Parse comma-separated asset host allowlist."""
        return {
            host.strip().lower() for host in self.allowed_asset_hosts.split(",") if host.strip()
        }

    @property
    def resolved_vendor_dir(self) -> Path:
        """Return vendor directory Path."""
        return Path(self.vendor_dir).resolve() if self.vendor_dir else default_vendor_dir()

    @property
    def use_async_startup(self) -> bool:
        """Return True when warmup runs in the background after HTTP port bind."""
        return self.async_startup


@lru_cache(maxsize=1)
def get_settings() -> EngineSettings:
    """Return cached engine settings instance to avoid repeated env parsing."""
    return EngineSettings()
