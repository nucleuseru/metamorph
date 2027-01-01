"""Real-time Seed-VC voice cloning pipeline package."""

from __future__ import annotations

import logging

from metamorph_engine.voice.seedvc.loader import (
    VOICE_CROSSFADE_S,
    VOICE_EXTRA_CONTEXT_RIGHT_S,
    VOICE_EXTRA_DIT_CONTEXT_LEFT_S,
    VOICE_HIFT_LEFT_CONTEXT_S,
    VOICE_VAD_HANGOVER_S,
    VOICE_VAD_RELEASE_MARGIN,
    VOICE_WARMUP_DIFFUSION_STEPS,
    VOICE_XLSR_NORM_STD_FLOOR,
    _cast_state_to_float32,
    _ensure_dac_importable,
    _ensure_librosa_importable,
    _file_size_or_none,
    _from_pretrained_offline,
    _has_local_hf_weights,
    _load_seedvc_checkpoint,
    _load_seedvc_state_dict,
    _load_xlsr_model,
    _LoadedSeedVC,
    _make_shim_module,
    _normalize_xlsr_wave,
    _slaney_mel_filterbank,
    _to_device_float32,
    _torch_load_compat,
)
from metamorph_engine.voice.seedvc.pipeline import SeedVCVoicePipeline
from metamorph_engine.voice.seedvc.session import SeedVCVoiceSession

logger = logging.getLogger("metamorph_engine.voice.seedvc")

__all__ = [
    "VOICE_CROSSFADE_S",
    "VOICE_EXTRA_CONTEXT_RIGHT_S",
    "VOICE_EXTRA_DIT_CONTEXT_LEFT_S",
    "VOICE_HIFT_LEFT_CONTEXT_S",
    "VOICE_VAD_HANGOVER_S",
    "VOICE_VAD_RELEASE_MARGIN",
    "VOICE_WARMUP_DIFFUSION_STEPS",
    "VOICE_XLSR_NORM_STD_FLOOR",
    "SeedVCVoicePipeline",
    "SeedVCVoiceSession",
    "_LoadedSeedVC",
    "_cast_state_to_float32",
    "_ensure_dac_importable",
    "_ensure_librosa_importable",
    "_file_size_or_none",
    "_from_pretrained_offline",
    "_has_local_hf_weights",
    "_load_seedvc_checkpoint",
    "_load_seedvc_state_dict",
    "_load_xlsr_model",
    "_make_shim_module",
    "_normalize_xlsr_wave",
    "_slaney_mel_filterbank",
    "_to_device_float32",
    "_torch_load_compat",
    "logger",
]
