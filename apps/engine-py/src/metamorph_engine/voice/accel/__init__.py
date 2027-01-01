"""Zero-quality-loss GPU acceleration helpers for Seed-VC voice conversion."""

from __future__ import annotations

import logging

from metamorph_engine.voice.accel.cuda_graphs import (
    CfmGraphCache,
    HiftGraphCache,
    XlsrGraphCache,
    _BaseCudaGraphCache,
)
from metamorph_engine.voice.accel.dit_cfm import (
    _is_real_seedvc_model,
    fast_length_regulate,
    patch_seedvc_dit_and_cfm,
    solve_euler_fast,
)
from metamorph_engine.voice.accel.hift import (
    _is_real_hift_generator,
    _set_nonpersistent_buffer,
    compute_needed_hift_mel_frames,
    configure_torch_cuda_backends,
    fold_all_weight_norms,
    patch_hift_generator,
)

logger = logging.getLogger("metamorph_engine.voice.accel")

__all__ = [
    "CfmGraphCache",
    "HiftGraphCache",
    "XlsrGraphCache",
    "_BaseCudaGraphCache",
    "_is_real_hift_generator",
    "_is_real_seedvc_model",
    "_set_nonpersistent_buffer",
    "compute_needed_hift_mel_frames",
    "configure_torch_cuda_backends",
    "fast_length_regulate",
    "fold_all_weight_norms",
    "patch_hift_generator",
    "patch_seedvc_dit_and_cfm",
    "solve_euler_fast",
]
