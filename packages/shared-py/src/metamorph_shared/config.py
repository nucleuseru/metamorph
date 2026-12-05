"""Shared runtime configuration base for metamorph inference engines."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from metamorph_shared.protocol import Modality


def default_vendor_dir() -> Path:
    """Resolve the repository vendor/ directory relative to this package."""
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "vendor"
        if candidate.is_dir():
            return candidate
    return Path.cwd() / "vendor"


class BaseEngineSettings(BaseSettings):
    """Environment-driven base settings shared by single-modality GPU inference engines."""

    model_config = SettingsConfigDict(
        env_prefix="ENGINE_",
        env_file=".env",
        extra="ignore",
    )

    # Server
    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1, le=65535)
    access_log: bool = False
    log_level: str = "info"
    cors_origins: str = "*"
    ws_max_size_bytes: int = Field(default=32 * 1024 * 1024, ge=65536)

    # Instance identity
    instance_id: str = "local-instance"
    user_id: str | None = None

    # Authentication (EdDSA / Ed25519 JWT via JWKS)
    jwt_jwks_url: str | None = None
    jwt_jwks_cache_ttl_s: int = Field(default=300, ge=1)
    jwt_audience: str | None = None
    jwt_issuer: str | None = None
    jwt_leeway_s: int = Field(default=10, ge=0)
    ws_auth_timeout_s: float = Field(default=5.0, gt=0.0)
    enforce_token_expiry: bool = True

    # Lifecycle & shutdown
    startup_idle_timeout_s: float = Field(default=120.0, gt=0.0)
    disconnect_timeout_s: float = Field(default=30.0, gt=0.0)
    shutdown_grace_s: float = Field(default=5.0, gt=0.0)
    lifecycle_webhook_url: str | None = None
    lifecycle_webhook_secret: str | None = None
    lifecycle_webhook_timeout_s: float = Field(default=5.0, gt=0.0)

    # Asset download & allowlist limits
    asset_download_timeout_s: float = Field(default=15.0, gt=0.0)
    allowed_asset_hosts: str = ""

    # GPU / runtime defaults
    backend: Literal["gpu", "mock"] = "gpu"
    device: str = "cuda"
    dtype: str = "bfloat16"
    warmup_on_startup: bool = True
    async_startup: bool = True
    vendor_dir: str | None = None

    # Telemetry interval
    stats_interval_s: float = Field(default=1.0, gt=0.1, le=60.0)

    @property
    def modality(self) -> Modality:
        """Return the single modality served by this engine instance."""
        raise NotImplementedError("Engine settings must define `modality`.")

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
        """Return True when warmup runs in the background after HTTP/WS port bind."""
        return self.async_startup
