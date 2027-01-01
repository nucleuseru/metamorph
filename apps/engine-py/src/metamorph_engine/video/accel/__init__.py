"""Runtime acceleration hooks for JoyAI-Video-Edit (without modifying `vendor/`)."""

from __future__ import annotations

import importlib
import logging
import threading

from metamorph_engine.video.accel.dit_hooks import (
    _block_uses_gelu_tanh,
    _embed_time_only,
    _patch_dit_hot_loops,
)
from metamorph_engine.video.accel.fused_ops import (
    _CpuI420Chunk,
    _patch_fp8_gelu_fusion,
    _patch_sgl_fused_ops,
    _probe_broadcast_norm_result,
    _Yuv420Frame,
    verify_upstream_hook_target,
)
from metamorph_engine.video.accel.graph_runner import (
    _patch_graph_runner,
    _patch_pipeline_latent_stats,
    _patch_vae_rng_guard,
)
from metamorph_engine.video.accel.loader import _load_pth_dit_low_ram, _patch_load_dit
from metamorph_engine.video.accel.streaming_session import _patch_streaming_session

logger = logging.getLogger("metamorph_engine.video.accel")
_HOOK_LOCK = threading.Lock()


def install_joyai_runtime_hooks() -> None:
    """Install all zero-quality-loss JoyAI acceleration hooks idempotently."""
    with _HOOK_LOCK:
        try:
            torch_mod = importlib.import_module("torch")
        except Exception:
            return

        _patch_sgl_fused_ops(torch_mod)
        _patch_fp8_gelu_fusion(torch_mod)
        _patch_dit_hot_loops(torch_mod)
        _patch_graph_runner(torch_mod)
        _patch_pipeline_latent_stats(torch_mod)
        _patch_vae_rng_guard(torch_mod)
        _patch_load_dit(torch_mod)
        _patch_streaming_session(torch_mod)


__all__ = [
    "_CpuI420Chunk",
    "_Yuv420Frame",
    "_block_uses_gelu_tanh",
    "_embed_time_only",
    "_load_pth_dit_low_ram",
    "_patch_dit_hot_loops",
    "_patch_fp8_gelu_fusion",
    "_patch_graph_runner",
    "_patch_load_dit",
    "_patch_pipeline_latent_stats",
    "_patch_sgl_fused_ops",
    "_patch_streaming_session",
    "_patch_vae_rng_guard",
    "_probe_broadcast_norm_result",
    "install_joyai_runtime_hooks",
    "verify_upstream_hook_target",
]
