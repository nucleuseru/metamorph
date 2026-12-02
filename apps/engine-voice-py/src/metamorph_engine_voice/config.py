"""Runtime configuration for metamorph-engine-voice."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from metamorph_shared.config import BaseEngineSettings
from metamorph_shared.protocol import Modality
from pydantic import Field


class VoiceEngineSettings(BaseEngineSettings):
    """Environment-driven settings tuned for single-user Seed-VC voice cloning instances."""

    ws_max_size_bytes: int = Field(default=4 * 1024 * 1024, ge=65536)

    # Voice reference asset bootstrap & limits
    initial_ref_audio_url: str | None = None
    max_ref_audio_bytes: int = Field(default=25 * 1024 * 1024, ge=1024)

    # Voice pipeline (Seed-VC v1 real-time — balanced 25-step profile for speed + clarity)
    voice_sample_rate: int = Field(default=22050, ge=8000, le=96000)
    voice_block_time_s: float = Field(default=0.32, gt=0.02, le=2.0)
    voice_crossfade_s: float = Field(default=0.08, gt=0.0, le=0.5)
    voice_extra_context_left_s: float = Field(default=3.0, ge=0.1, le=15.0)
    voice_extra_dit_context_left_s: float = Field(default=1.5, ge=0.05, le=10.0)
    voice_extra_context_right_s: float = Field(default=0.12, ge=0.0, le=2.0)
    voice_diffusion_steps: int = Field(default=25, ge=1, le=50)
    voice_warmup_diffusion_steps: int = Field(default=2, ge=1, le=50)
    voice_cfg_rate: float = Field(default=0.7, ge=0.0, le=2.0)
    voice_max_prompt_length_s: float = Field(default=8.0, ge=0.5, le=30.0)
    voice_dtype: Literal["auto", "float16", "bfloat16", "float32"] = "auto"
    voice_vad_backend: Literal["rms", "none"] = "rms"
    voice_vad_threshold_db: float = Field(default=-42.0, ge=-90.0, le=0.0)
    voice_vad_hangover_s: float = Field(default=0.5, ge=0.0, le=5.0)
    voice_vad_adaptive_noise_floor: bool = True
    voice_vad_noise_margin_db: float = Field(default=10.0, ge=0.0, le=40.0)
    voice_model_dir: str = "/models"
    voice_use_cuda_graphs: bool = True
    voice_hift_mixed_precision: bool = False
    voice_hift_left_context_s: float = Field(default=0.6, ge=0.05, le=2.0)

    @property
    def enabled_modalities(self) -> tuple[Modality, ...]:
        """Return voice-only modality tuple."""
        return ("voice",)


@lru_cache(maxsize=1)
def get_settings() -> VoiceEngineSettings:
    """Return cached voice settings instance to avoid repeated env parsing."""
    return VoiceEngineSettings()
