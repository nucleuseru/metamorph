"""Runtime configuration for metamorph-engine."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from metamorph_engine.server.protocol import Modality


def default_vendor_dir() -> Path:
    """Resolve the repository vendor/ directory relative to this package."""
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "vendor"
        if candidate.is_dir():
            return candidate
    return Path.cwd() / "vendor"


class EngineSettings(BaseSettings):
    """Environment-driven settings for unified Seed-VC + JoyAI-Video-Edit instances."""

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

    # Instance identity
    instance_id: str = "local-instance"
    user_id: str | None = None

    # Authentication (EdDSA / Ed25519 JWT via JWKS)
    jwt_jwks_url: str | None = None
    jwt_jwks_cache_ttl_s: int = Field(default=300, ge=1)
    jwt_audience: str | None = None
    jwt_issuer: str | None = None
    jwt_leeway_s: int = Field(default=10, ge=0)
    enforce_token_expiry: bool = True

    # Lifecycle & shutdown
    startup_idle_timeout_s: float = Field(default=120.0, gt=0.0)
    disconnect_timeout_s: float = Field(default=30.0, gt=0.0)
    shutdown_grace_s: float = Field(default=5.0, gt=0.0)
    lifecycle_webhook_url: str | None = None
    lifecycle_webhook_secret: str | None = None
    lifecycle_webhook_timeout_s: float = Field(default=5.0, gt=0.0)

    # WebRTC & GStreamer transport
    webrtc_ice_gather_timeout_s: float = Field(default=1.5, gt=0.0, le=30.0)
    webrtc_disconnect_grace_s: float = Field(default=10.0, gt=0.0, le=60.0)
    webrtc_heartbeat_timeout_s: float = Field(default=20.0, gt=0.0, le=120.0)
    webrtc_ice_transport_policy: Literal["all", "relay"] = "all"
    webrtc_audio_bitrate: int = Field(default=128_000, ge=16_000, le=256_000)
    webrtc_jitter_buffer_ms: int = Field(default=40, ge=10, le=500)
    webrtc_opus_frame_size_ms: Literal[10, 20] = 10
    webrtc_opus_fec_loss_pct: int = Field(default=10, ge=0, le=50)
    webrtc_abr_enabled: bool = True
    webrtc_min_video_bitrate: int = Field(default=1_500_000, ge=250_000, le=10_000_000)
    webrtc_abr_poll_interval_s: float = Field(default=1.0, gt=0.2, le=10.0)

    # Engine-side A/V latency alignment
    av_sync_enabled: bool = True
    av_sync_safety_margin_ms: float = Field(default=20.0, ge=0.0, le=500.0)
    av_sync_max_hold_ms: float = Field(default=1_500.0, ge=0.0, le=5_000.0)

    # Asset download & allowlist limits
    asset_download_timeout_s: float = Field(default=15.0, gt=0.0)
    allowed_asset_hosts: str = ""

    # GPU / runtime defaults
    backend: Literal["gpu", "mock"] = "gpu"
    enable_voice: bool = True
    enable_video: bool = True
    device: str = "cuda"
    dtype: str = "bfloat16"
    warmup_on_startup: bool = True
    async_startup: bool = True
    vendor_dir: str | None = None

    # Telemetry interval
    stats_interval_s: float = Field(default=1.0, gt=0.1, le=60.0)

    # Reference asset bootstrap & limits
    initial_prompt: str | None = None
    initial_ref_image_url: str | None = None
    initial_ref_audio_url: str | None = None
    max_ref_image_bytes: int = Field(default=15 * 1024 * 1024, ge=1024)
    max_ref_audio_bytes: int = Field(default=25 * 1024 * 1024, ge=1024)

    # Voice pipeline (Seed-VC v1 real-time + LavaSR v2 48 kHz BWE & vocal DSP)
    voice_sample_rate: int = Field(default=22050, ge=8000, le=96000)
    voice_output_sample_rate: int = Field(default=48000, ge=8000, le=96000)
    voice_enhance: bool = True
    voice_lavasr_cutoff_hz: int = Field(default=8000, ge=2000, le=20000)
    voice_denoise_reference: bool = False
    voice_dsp_enabled: bool = True
    voice_dsp_mode: Literal["light", "studio"] = "light"
    voice_diffusion_steps: int = Field(default=15, ge=1, le=50)
    voice_block_time_s: float = Field(default=0.2, gt=0.04, le=1.0)
    voice_max_prompt_length_s: float = Field(default=5.0, ge=1.0, le=15.0)
    voice_extra_context_left_s: float = Field(default=3.0, ge=1.0, le=10.0)
    voice_cfg_rate: float = Field(default=0.7, ge=0.0, le=2.0)
    voice_vad_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    voice_model_dir: str = "/models"

    # Video pipeline (JoyAI-Video-Edit RV2V/V2V)
    video_width: int = Field(default=1248, ge=64, le=4096)
    video_height: int = Field(default=720, ge=64, le=4096)
    video_fps: int = Field(default=16, ge=1, le=120)
    video_upscale: bool = True
    video_output_width: int = Field(default=1280, ge=64, le=4096)
    video_output_height: int = Field(default=720, ge=64, le=4096)
    video_upscaler_temporal_stabilize: bool = True
    video_upscaler_seam_smooth: bool = True
    video_upscaler_cas_strength: float = Field(default=0.55, ge=0.0, le=1.0)
    video_upscaler_grain_sigma: float = Field(default=0.6, ge=0.0, le=5.0)
    video_num_inference_steps: int = Field(default=2, ge=1, le=50)
    video_scheduler_shift: float = Field(default=5.159, gt=0.0, le=20.0)
    video_settle_frames: int = Field(default=12, ge=0, le=120)
    video_seed: int = 42
    video_output_quality: int = Field(default=75, ge=1, le=100)
    video_output_bitrate: int = Field(default=6_000_000, ge=500_000, le=50_000_000)
    video_model_dir: str = "/models/checkpoints"
    video_cache_dir: str = "/tmp/metamorph-cache"
    video_compile_cache_url: str | None = None
    video_compile_cache_upload_url: str | None = None
    video_compile_mode: Literal[
        "auto",
        "default",
        "reduce-overhead",
        "max-autotune-no-cudagraphs",
        "none",
    ] = "auto"
    video_use_nvenc: bool = True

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
