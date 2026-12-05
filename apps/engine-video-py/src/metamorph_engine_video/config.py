"""Runtime configuration for metamorph-engine-video."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from metamorph_shared.config import BaseEngineSettings
from metamorph_shared.protocol import Modality
from pydantic import Field


class VideoEngineSettings(BaseEngineSettings):
    """Environment-driven settings tuned for single-user JoyAI-Video-Edit instances."""

    ws_max_size_bytes: int = Field(default=32 * 1024 * 1024, ge=65536)

    # Video reference asset bootstrap & limits
    initial_prompt: str | None = None
    initial_ref_image_url: str | None = None
    max_ref_image_bytes: int = Field(default=15 * 1024 * 1024, ge=1024)

    # Video pipeline (JoyAI-Video-Edit RV2V/V2V)
    video_width: int = Field(default=840, ge=64, le=4096)
    video_height: int = Field(default=480, ge=64, le=4096)
    video_fps: int = Field(default=24, ge=1, le=120)
    video_num_inference_steps: int = Field(default=2, ge=1, le=50)
    video_seed: int = 42
    video_output_quality: int = Field(default=55, ge=1, le=100)
    video_profile_timings: bool = False
    video_max_inflight_chunks: int = Field(default=4, ge=0, le=16)
    video_freeze_kv_on_static: bool = True
    video_static_diff_thresh: float = Field(default=0.5, ge=0.0)
    video_max_temporal_ids: int | None = Field(default=8, ge=1)
    video_dit_ckpt: str | None = None
    video_vae_ckpt: str | None = None
    video_text_encoder_ckpt: str | None = None
    video_model_dir: str = "/models/checkpoints"
    video_cache_dir: str = "/tmp/metamorph-cache"
    video_compile_cache_url: str | None = None
    prewarm_api_url: str | None = None
    prewarm_secret: str | None = None
    video_compile_mode: Literal[
        "auto",
        "default",
        "reduce-overhead",
        "max-autotune-no-cudagraphs",
        "none",
    ] = "auto"
    video_warmup_both_orientations: bool = False
    video_skip_ref_image_compile: bool = True
    video_use_nvenc: bool = True
    video_use_nvjpeg_decode: bool = True
    video_split_vae_instances: bool = True
    video_session_close_timeout_s: float = Field(default=5.0, gt=0.0)

    @property
    def modality(self) -> Modality:
        """Return video modality."""
        return "video"


@lru_cache(maxsize=1)
def get_settings() -> VideoEngineSettings:
    """Return cached video settings instance to avoid repeated env parsing."""
    return VideoEngineSettings()
