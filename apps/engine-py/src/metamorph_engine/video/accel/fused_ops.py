"""Fused GPU ops, FP8 GELU fusion, and frame container helpers for JoyAI."""

from __future__ import annotations

import importlib
import logging
from dataclasses import dataclass
from typing import Any

import numpy as np

logger = logging.getLogger("metamorph_engine.video.accel")

_BROADCAST_NORM_OK: bool | None = None


def verify_upstream_hook_target(module: Any, attr: str, module_name: str) -> Any:
    """Verify an upstream `xvideo` hook target exists, logging a loud warning on drift."""
    target = getattr(module, attr, None)
    if target is None:
        logger.warning(
            "Upstream JoyAI hook target '%s.%s' is missing; verify vendor/JoyAI compatibility",
            module_name,
            attr,
        )
    return target


@dataclass(slots=True)
class _CpuI420Chunk:
    """CPU I420 frame slice pre-converted on GPU (1.5 B/px) for GStreamer encoding."""

    planes: np.ndarray  # uint8 (H * 3 // 2, W)
    width: int
    height: int


@dataclass(slots=True)
class _Yuv420Frame:
    """CPU I420 decoded ingress frame waiting for GPU BT.709->RGB conversion."""

    i420: np.ndarray  # uint8 (H * 3 // 2, W)
    width: int
    height: int


def _probe_broadcast_norm_result() -> bool | None:
    return _BROADCAST_NORM_OK


def _patch_sgl_fused_ops(torch_mod: Any) -> None:
    """Hook `xvideo.models.dit.sgl_fused_ops` for [1, D] broadcast norm & zero-copy RoPE."""
    try:
        sgl_mod: Any = importlib.import_module("xvideo.models.dit.sgl_fused_ops")
    except Exception:
        return

    if getattr(sgl_mod, "_metamorph_patched", False) or not hasattr(
        sgl_mod, "fused_layernorm_modulate"
    ):
        return

    orig_qk_norm_rope = sgl_mod.fused_qk_norm_rope_3d

    def _fast_fused_layernorm_modulate(
        x: Any,
        shift: Any,
        scale: Any,
        *,
        weight: Any = None,
        bias: Any = None,
        eps: float = 1e-6,
    ) -> Any:
        global _BROADCAST_NORM_OK
        if not sgl_mod._try_import():
            raise RuntimeError("joyomni_ops not available")
        bsz, seq_len, dim = x.shape
        x_2d = x.reshape(-1, dim)
        if hasattr(x_2d, "stride") and x_2d.stride(-1) != 1:
            x_2d = x_2d.contiguous()

        is_single_mod = (
            bsz == 1
            and seq_len > 1
            and scale.shape == shift.shape
            and (scale.dim() == 2 or (scale.dim() == 3 and scale.shape[1] == 1))
        )
        if is_single_mod and _BROADCAST_NORM_OK is not False:
            scale_1d = scale.reshape(1, dim).contiguous()
            shift_1d = shift.reshape(1, dim).contiguous()
            try:
                out = sgl_mod._FUSED_NORM_SCALE_SHIFT(
                    x_2d, weight, bias, scale_1d, shift_1d, "layer", eps
                )
                _BROADCAST_NORM_OK = True
                return out.reshape(bsz, seq_len, dim)
            except RuntimeError:
                _BROADCAST_NORM_OK = False

        if scale.dim() == 2:
            scale = scale.unsqueeze(1)
            shift = shift.unsqueeze(1)
        if scale.shape[1] == 1 and seq_len != 1:
            scale = scale.expand(bsz, seq_len, dim)
            shift = shift.expand(bsz, seq_len, dim)
        scale_2d = scale.reshape(-1, dim).contiguous()
        shift_2d = shift.reshape(-1, dim).contiguous()
        out = sgl_mod._FUSED_NORM_SCALE_SHIFT(x_2d, weight, bias, scale_2d, shift_2d, "layer", eps)
        return out.reshape(bsz, seq_len, dim)

    def _fast_fused_qk_norm_rope_3d(
        q: Any,
        k: Any,
        q_norm_weight: Any,
        k_norm_weight: Any,
        freqs_cis: tuple[Any, Any],
        *,
        eps: float = 1e-6,
    ) -> tuple[Any, Any]:
        if not sgl_mod._try_import():
            raise RuntimeError("joyomni_ops not available")
        cos, sin = freqs_cis
        bsz, seq_len, heads, head_dim = q.shape
        bf16 = torch_mod.bfloat16
        if (
            q.dtype == bf16
            and k.dtype == bf16
            and cos.dim() == 2
            and sin.dim() == 2
            and cos.shape[0] == seq_len
            and sin.shape[0] == seq_len
            and cos.shape[-1] == head_dim // 2
            and sin.shape[-1] == head_dim // 2
            and cos.device == q.device
            and sin.device == q.device
            and cos.dtype == bf16
            and sin.dtype == bf16
            and cos.is_contiguous()
            and sin.is_contiguous()
        ):
            q = q.contiguous()
            k = k.contiguous()
            qw = q_norm_weight if q_norm_weight.dtype == bf16 else q_norm_weight.to(bf16)
            kw = k_norm_weight if k_norm_weight.dtype == bf16 else k_norm_weight.to(bf16)
            sgl_mod._FUSED_QK_NORM_ROPE_3D(
                q.view(bsz, seq_len * heads, head_dim),
                k.view(bsz, seq_len * heads, head_dim),
                seq_len,
                heads,
                eps,
                qw,
                kw,
                cos,
                sin,
            )
            return q, k
        return orig_qk_norm_rope(
            q,
            k,
            q_norm_weight,
            k_norm_weight,
            freqs_cis,
            eps=eps,
        )

    sgl_mod.fused_layernorm_modulate = _fast_fused_layernorm_modulate
    sgl_mod.fused_qk_norm_rope_3d = _fast_fused_qk_norm_rope_3d
    sgl_mod._metamorph_patched = True


def _patch_fp8_gelu_fusion(torch_mod: Any) -> None:
    """Attach `forward_gelu` helper onto `Fp8Linear` for standard FP8 GEMMs."""
    try:
        fp8_mod: Any = importlib.import_module("xvideo.models.dit.fp8_linear")
    except Exception:
        return

    fp8_cls = getattr(fp8_mod, "Fp8Linear", None)
    if fp8_cls is None or hasattr(fp8_cls, "forward_gelu"):
        return

    def _fallback_gelu(self: Any, x: Any) -> Any:
        return self.forward(torch_mod.nn.functional.gelu(x, approximate="tanh"))

    fp8_cls.forward_gelu = _fallback_gelu
