"""Runtime acceleration hooks for JoyAI-Video-Edit (without modifying `vendor/`)."""

from __future__ import annotations

import contextlib
import functools
import gc
import importlib
import importlib.util
import json
import logging
import os
import queue
import struct
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from metamorph_engine.cuda_guard import (
    cuda_graph_capture_guard,
    cuda_rng_guard,
    no_inference_mode,
)

logger = logging.getLogger("metamorph_engine.video.accel")

_BROADCAST_NORM_OK: bool | None = None
_HOOK_LOCK = threading.Lock()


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
    """Attach fused Triton GELU-tanh + FP8 per-token quantization onto `Fp8Linear`."""
    try:
        fp8_mod: Any = importlib.import_module("xvideo.models.dit.fp8_linear")
    except Exception:
        return

    fp8_cls = getattr(fp8_mod, "Fp8Linear", None)
    if fp8_cls is None or hasattr(fp8_cls, "forward_gelu"):
        return

    if getattr(fp8_mod, "_FAST_ACCUM", False):
        try:
            triton = importlib.import_module("triton")
            tl = importlib.import_module("triton.language")

            @triton.jit
            def _fa_gelu_quant_kernel(
                x_ptr,
                xq_ptr,
                xs_ptr,
                m_dim,
                k_dim,
                sxm,
                sxk,
                BLOCK: tl.constexpr,
                QMAX: tl.constexpr,
            ):
                row = tl.program_id(0)
                offs = tl.arange(0, BLOCK)
                amax_acc = tl.zeros((BLOCK,), dtype=tl.float32)
                for k0 in range(0, tl.cdiv(k_dim, BLOCK)):
                    idx = k0 * BLOCK + offs
                    x = tl.load(x_ptr + row * sxm + idx * sxk, mask=idx < k_dim, other=0.0).to(
                        tl.float32
                    )
                    u = 0.7978845608028654 * (x + 0.044715 * x * x * x)
                    tanh_u = 2.0 * tl.sigmoid(2.0 * u) - 1.0
                    g = 0.5 * x * (1.0 + tanh_u)
                    amax_acc = tl.maximum(amax_acc, tl.abs(g))
                amax = tl.max(amax_acc, axis=0)
                scale = tl.maximum(amax, 1e-8) / QMAX
                tl.store(xs_ptr + row, scale)
                inv = 1.0 / scale
                for k0 in range(0, tl.cdiv(k_dim, BLOCK)):
                    idx = k0 * BLOCK + offs
                    x = tl.load(x_ptr + row * sxm + idx * sxk, mask=idx < k_dim, other=0.0).to(
                        tl.float32
                    )
                    u = 0.7978845608028654 * (x + 0.044715 * x * x * x)
                    tanh_u = 2.0 * tl.sigmoid(2.0 * u) - 1.0
                    g = 0.5 * x * (1.0 + tanh_u)
                    q = (g * inv).to(tl.float8e4nv)
                    tl.store(xq_ptr + row * k_dim + idx, q, mask=idx < k_dim)

            fp8_mod._fa_gelu_quant_kernel = _fa_gelu_quant_kernel

            def _forward_gelu(self: Any, x: Any) -> Any:
                orig_shape = x.shape
                x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
                m_dim, k_dim = x_2d.shape
                assert k_dim == self.in_features, (
                    f"in features mismatch {k_dim} vs {self.in_features}"
                )
                x_q = torch_mod.empty((m_dim, k_dim), device=x_2d.device, dtype=fp8_mod.FP8_DTYPE)
                x_scale = torch_mod.empty((m_dim, 1), device=x_2d.device, dtype=torch_mod.float32)
                _fa_gelu_quant_kernel[(m_dim,)](
                    x_2d,
                    x_q,
                    x_scale,
                    m_dim,
                    k_dim,
                    x_2d.stride(0),
                    x_2d.stride(1),
                    BLOCK=1024,
                    QMAX=fp8_mod._FA_QMAX_A,
                    num_warps=4,
                )
                n_dim = self.out_features
                y = torch_mod.empty((m_dim, n_dim), device=x_2d.device, dtype=self.out_dtype)
                xs_eff = x_scale.view(-1)
                bm, bn, warps, stages = fp8_mod._fa_pick_config(m_dim, n_dim, k_dim)
                grid = (triton.cdiv(m_dim, bm) * triton.cdiv(n_dim, bn),)
                fp8_mod._fa_mm_kernel[grid](
                    x_q,
                    self.weight_fp8,
                    y,
                    xs_eff,
                    self.weight_scale,
                    self.bias if self.bias is not None else y,
                    m_dim,
                    n_dim,
                    k_dim,
                    x_q.stride(0),
                    x_q.stride(1),
                    self.weight_fp8.stride(0),
                    self.weight_fp8.stride(1),
                    y.stride(0),
                    y.stride(1),
                    HAS_BIAS=self.bias is not None,
                    BM=bm,
                    BN=bn,
                    BK=128,
                    GROUP=8,
                    PROMOTE=fp8_mod._FA_PROMOTE,
                    num_warps=warps,
                    num_stages=stages,
                )
                return y.reshape(*orig_shape[:-1], n_dim)

            fp8_cls.forward_gelu = _forward_gelu
            return
        except Exception as exc:
            logger.debug("Fused Triton GELU+FP8 quant unavailable, falling back: %s", exc)

    def _fallback_gelu(self: Any, x: Any) -> Any:
        return self.forward(torch_mod.nn.functional.gelu(x, approximate="tanh"))

    fp8_cls.forward_gelu = _fallback_gelu


def _embed_time_only(condition_embedder: Any, timestep: Any, target_dtype: Any) -> Any:
    """Compute timestep modulation embeddings while skipping text_embedder projection."""
    t_shape = timestep.shape
    is_seq = timestep.ndim > 1
    if is_seq:
        timestep = timestep.flatten()
    t_proj = condition_embedder.timesteps_proj(timestep)
    te_dtype = next(iter(condition_embedder.time_embedder.parameters())).dtype
    if (
        t_proj.dtype != te_dtype
        and te_dtype != getattr(condition_embedder.time_embedder, "_int8_sentinel", None)
        and str(te_dtype) != "torch.int8"
    ):
        t_proj = t_proj.to(te_dtype)
    temb = condition_embedder.time_embedder(t_proj).to(dtype=target_dtype)
    timestep_proj = condition_embedder.time_proj(condition_embedder.act_fn(temb))
    if is_seq:
        timestep_proj = timestep_proj.reshape(*t_shape, timestep_proj.shape[-1])
    return timestep_proj


def _block_uses_gelu_tanh(mlp: Any) -> bool:
    net = getattr(mlp, "net", None)
    if net is None or len(net) == 0:
        return False
    return getattr(net[0], "approximate", None) == "tanh"


def _patch_dit_hot_loops(torch_mod: Any) -> None:
    """Optimize `MMDoubleStreamBlock` & `Transformer3DModel` without changing numerics."""
    try:
        dit_mod: Any = importlib.import_module("xvideo.models.dit.dit")
    except Exception:
        return

    block_cls = getattr(dit_mod, "MMDoubleStreamBlock", None)
    tf_cls = getattr(dit_mod, "Transformer3DModel", None)
    if block_cls is None or tf_cls is None or getattr(dit_mod, "_metamorph_patched", False):
        return

    sgl = dit_mod._sgl_fused

    def _fast_block_forward(
        self: Any,
        img: Any,
        txt: Any,
        vec: Any,
        vis_freqs_cis: Any = None,
        kv_cache_reader: Any = None,
        kv_cache_writer: Any = None,
        kv_cache_assembler: Any = None,
        layer_idx: int | None = None,
        skip_text_stream: bool = False,
        kv_cache_pre_rope: bool = False,
        cached_freqs_cis: Any = None,
        stop_after_kv_write: bool = False,
    ) -> tuple[Any, Any]:
        dit_mod._maybe_install_fp8_stream(self, "img")
        fp8_on = dit_mod._fp8_stream_enabled(self, "img")
        if not skip_text_stream:
            dit_mod._maybe_install_fp8_stream(self, "txt")
        fp8_txt_on = (not skip_text_stream) and dit_mod._fp8_stream_enabled(self, "txt")

        (
            img_mod1_shift,
            img_mod1_scale,
            img_mod1_gate,
            img_mod2_shift,
            img_mod2_scale,
            img_mod2_gate,
        ) = self.img_mod(vec)

        if not skip_text_stream:
            (
                txt_mod1_shift,
                txt_mod1_scale,
                txt_mod1_gate,
                txt_mod2_shift,
                txt_mod2_scale,
                txt_mod2_gate,
            ) = self.txt_mod(vec)

        img_modulated = sgl.fused_layernorm_modulate(
            img,
            shift=img_mod1_shift,
            scale=img_mod1_scale,
            weight=self.img_norm1.weight if self.img_norm1.elementwise_affine else None,
            bias=self.img_norm1.bias if self.img_norm1.elementwise_affine else None,
            eps=self.img_norm1.eps,
        )
        img_qkv = (
            self._fp8_img_attn_qkv(img_modulated) if fp8_on else self.img_attn_qkv(img_modulated)
        )
        iv = img_qkv.view(img_qkv.shape[0], img_qkv.shape[1], 3, self.heads_num, -1)
        img_q, img_k, img_v = iv[:, :, 0], iv[:, :, 1], iv[:, :, 2]

        img_k_for_cache = None
        if kv_cache_writer is not None and kv_cache_pre_rope:
            img_k_for_cache = sgl.rmsnorm_qk_bf16(
                img_k, self.img_attn_k_norm.weight, eps=self.img_attn_k_norm.eps
            )

        if stop_after_kv_write and kv_cache_writer is not None and kv_cache_pre_rope:
            kv_cache_writer(layer_idx, img_k_for_cache, img_v)
            return img, txt

        img_q, img_k = sgl.fused_qk_norm_rope_3d(
            img_q,
            img_k,
            q_norm_weight=self.img_attn_q_norm.weight,
            k_norm_weight=self.img_attn_k_norm.weight,
            freqs_cis=vis_freqs_cis,
            eps=self.img_attn_q_norm.eps,
        )
        if kv_cache_writer is not None and not kv_cache_pre_rope:
            img_k_for_cache = img_k

        if kv_cache_writer is not None:
            kv_cache_writer(layer_idx, img_k_for_cache, img_v)
            if stop_after_kv_write:
                return img, txt

        if skip_text_stream:
            q, k, v = img_q, img_k, img_v
        else:
            txt_modulated = sgl.fused_layernorm_modulate(
                txt,
                shift=txt_mod1_shift,
                scale=txt_mod1_scale,
                weight=self.txt_norm1.weight if self.txt_norm1.elementwise_affine else None,
                bias=self.txt_norm1.bias if self.txt_norm1.elementwise_affine else None,
                eps=self.txt_norm1.eps,
            )
            txt_qkv = (
                self._fp8_txt_attn_qkv(txt_modulated)
                if fp8_txt_on
                else self.txt_attn_qkv(txt_modulated)
            )
            tv = txt_qkv.view(txt_qkv.shape[0], txt_qkv.shape[1], 3, self.heads_num, -1)
            txt_q, txt_k, txt_v = tv[:, :, 0], tv[:, :, 1], tv[:, :, 2]
            if txt_q.dtype == torch_mod.bfloat16 and sgl.available():
                txt_q = sgl.rmsnorm_qk_bf16(
                    txt_q, self.txt_attn_q_norm.weight, eps=self.txt_attn_q_norm.eps
                )
                txt_k = sgl.rmsnorm_qk_bf16(
                    txt_k, self.txt_attn_k_norm.weight, eps=self.txt_attn_k_norm.eps
                )
            else:
                txt_q = self.txt_attn_q_norm(txt_q).to(txt_v.dtype)
                txt_k = self.txt_attn_k_norm(txt_k).to(txt_v.dtype)
            q = torch_mod.cat((img_q, txt_q), dim=1)
            k = torch_mod.cat((img_k, txt_k), dim=1)
            v = torch_mod.cat((img_v, txt_v), dim=1)

        if kv_cache_assembler is not None:
            cached_key, cached_value = kv_cache_assembler(
                layer_idx,
                device=q.device,
                dtype=q.dtype,
                cached_freqs_cis=cached_freqs_cis if kv_cache_pre_rope else None,
            )
        elif kv_cache_reader is not None:
            cached_key, cached_value = dit_mod._concat_kv_entries(
                kv_cache_reader(layer_idx),
                device=q.device,
                dtype=q.dtype,
                cached_freqs_cis=cached_freqs_cis if kv_cache_pre_rope else None,
            )
        else:
            cached_key = cached_value = None

        if cached_key is not None:
            k = torch_mod.cat([cached_key, k], dim=1)
            v = torch_mod.cat([cached_value, v], dim=1)

        attn = dit_mod._flash_attention4(q, k, v).flatten(2, 3)
        if skip_text_stream:
            img_attn = attn
        else:
            img_attn, txt_attn = attn[:, : img.shape[1]], attn[:, img.shape[1] :]

        img_proj_out = self._fp8_img_attn_proj(img_attn) if fp8_on else self.img_attn_proj(img_attn)
        img = sgl.fused_add_gate(img, img_proj_out, img_mod1_gate)
        img_mod2 = sgl.fused_layernorm_modulate(
            img,
            shift=img_mod2_shift,
            scale=img_mod2_scale,
            weight=self.img_norm2.weight if self.img_norm2.elementwise_affine else None,
            bias=self.img_norm2.bias if self.img_norm2.elementwise_affine else None,
            eps=self.img_norm2.eps,
        )
        if fp8_on:
            h_img = self._fp8_img_mlp_up(img_mod2)
            if hasattr(self._fp8_img_mlp_down, "forward_gelu") and _block_uses_gelu_tanh(
                self.img_mlp
            ):
                img_mlp_out = self._fp8_img_mlp_down.forward_gelu(h_img)
            else:
                img_mlp_out = self._fp8_img_mlp_down(self._img_mlp_act(h_img))
        else:
            img_mlp_out = self.img_mlp(img_mod2)
        img = sgl.fused_add_gate(img, img_mlp_out, img_mod2_gate)

        if not skip_text_stream:
            txt_proj_out = (
                self._fp8_txt_attn_proj(txt_attn) if fp8_txt_on else self.txt_attn_proj(txt_attn)
            )
            txt = sgl.fused_add_gate(txt, txt_proj_out, txt_mod1_gate)
            txt_mod2 = sgl.fused_layernorm_modulate(
                txt,
                shift=txt_mod2_shift,
                scale=txt_mod2_scale,
                weight=self.txt_norm2.weight if self.txt_norm2.elementwise_affine else None,
                bias=self.txt_norm2.bias if self.txt_norm2.elementwise_affine else None,
                eps=self.txt_norm2.eps,
            )
            if fp8_txt_on:
                h_txt = self._fp8_txt_mlp_up(txt_mod2)
                if hasattr(self._fp8_txt_mlp_down, "forward_gelu") and _block_uses_gelu_tanh(
                    self.txt_mlp
                ):
                    txt_mlp_out = self._fp8_txt_mlp_down.forward_gelu(h_txt)
                else:
                    txt_mlp_out = self._fp8_txt_mlp_down(self._txt_mlp_act(h_txt))
            else:
                txt_mlp_out = self.txt_mlp(txt_mod2)
            txt = sgl.fused_add_gate(txt, txt_mlp_out, txt_mod2_gate)

        return img, txt

    def _fast_transformer_forward(
        self: Any,
        hidden_states: Any,
        timestep: Any,
        encoder_hidden_states: Any,
        ref_video_latent: Any = None,
        current_temporal_ids: Any = None,
        cached_temporal_ids: Any = None,
        kv_cache_mode: str | None = None,
        kv_cache_scope: str | None = None,
        kv_cache_chunk_id: int | None = None,
        kv_cache_selected_chunk_ids: list[int] | None = None,
        kv_cache_pre_rope: bool = False,
        self_attn_input_mode: str | None = None,
        skip_text_stream: bool = False,
    ) -> tuple[Any, Any]:
        import math

        self._ensure_kv_cache_state()
        self.configure_inference_kv_cache(
            scope=kv_cache_scope,
            mode=kv_cache_mode,
            chunk_id=kv_cache_chunk_id,
            selected_chunk_ids=kv_cache_selected_chunk_ids,
            pre_rope=kv_cache_pre_rope,
        )

        batch_size = hidden_states.shape[0]
        patch_size = tuple(self.patch_size)
        current_patch_shape = self._get_patch_shape(hidden_states, patch_size)
        current_seq_len = math.prod(current_patch_shape)
        device = hidden_states.device

        hidden_tokens = self.img_in(hidden_states).flatten(2).transpose(1, 2)
        temporal_ids = None
        if current_temporal_ids is not None:
            current_temporal_ids = torch_mod.as_tensor(
                current_temporal_ids, device=device, dtype=torch_mod.long
            )
            assert current_temporal_ids.shape == (batch_size, current_patch_shape[0]), (
                f"`current_temporal_ids` must have shape {(batch_size, current_patch_shape[0])}, "
                f"got {tuple(current_temporal_ids.shape)}."
            )
            temporal_ids = current_temporal_ids[0]

        src_val = (
            dit_mod.SOURCE_ID_EXTRA_REF_IMAGE
            if self_attn_input_mode == dit_mod.SELF_ATTN_MODE_REF_IMAGE_CACHE
            else dit_mod.SOURCE_ID_TARGET
        )
        current_source_id = torch_mod.full(
            (current_seq_len,), src_val, device=device, dtype=torch_mod.float32
        )
        current_frame_ids = self._get_token_frame_ids(
            current_patch_shape, device, temporal_ids=temporal_ids
        )
        current_rotary = self.get_rotary_pos_embed_from_ids(
            frame_ids=current_frame_ids,
            spatial_shape=(current_patch_shape[1], current_patch_shape[2]),
        )

        latent_segments = [hidden_tokens]
        rotary_segments = [current_rotary]
        source_id_segments = [current_source_id]

        if ref_video_latent is not None:
            if ref_video_latent.shape[0] != batch_size:
                raise ValueError(
                    f"Ref video latent batch size {ref_video_latent.shape[0]} "
                    f"does not match hidden states batch size {batch_size}."
                )
            ref_video_patch_shape = self._get_patch_shape(ref_video_latent, patch_size)
            if ref_video_patch_shape[1:] != current_patch_shape[1:]:
                raise ValueError(
                    "Ref video latent spatial patch shape must match noisy latent "
                    f"spatial patch shape: {ref_video_patch_shape[1:]} != "
                    f"{current_patch_shape[1:]}."
                )
            ref_video_tokens = self.img_in(ref_video_latent).flatten(2).transpose(1, 2)
            video_frame_ids = self._get_token_frame_ids(
                ref_video_patch_shape, device, temporal_ids=temporal_ids
            )
            latent_segments.append(ref_video_tokens)
            rotary_segments.append(
                self.get_rotary_pos_embed_from_ids(
                    frame_ids=video_frame_ids,
                    spatial_shape=(ref_video_patch_shape[1], ref_video_patch_shape[2]),
                )
            )
            source_id_segments.append(
                torch_mod.full(
                    (ref_video_tokens.shape[1],),
                    dit_mod.SOURCE_ID_EDIT_CONDITION,
                    device=device,
                    dtype=torch_mod.float32,
                )
            )

        img = (
            torch_mod.cat(latent_segments, dim=1)
            if len(latent_segments) > 1
            else hidden_tokens.contiguous()
        )
        visual_source_id = torch_mod.cat(source_id_segments, dim=0).unsqueeze(0)
        cos_3d = (
            torch_mod.cat([rot[0] for rot in rotary_segments], dim=0).unsqueeze(0)
            if len(rotary_segments) > 1
            else current_rotary[0].unsqueeze(0)
        )
        sin_3d = (
            torch_mod.cat([rot[1] for rot in rotary_segments], dim=0).unsqueeze(0)
            if len(rotary_segments) > 1
            else current_rotary[1].unsqueeze(0)
        )

        head_dim = self.hidden_size // self.heads_num
        cos_role, sin_role = self.generate_source_id_rope(
            source_id=visual_source_id,
            head_dim=head_dim,
            device=cos_3d.device,
            dtype=cos_3d.dtype,
        )
        new_cos = cos_3d * cos_role - sin_3d * sin_role
        new_sin = sin_3d * cos_role + cos_3d * sin_role
        # Pre-halve and cast vis_freqs_cis once per forward instead of slicing per block.
        if img.dtype == torch_mod.bfloat16 and new_cos.shape[0] == 1:
            vis_freqs_cis = (
                new_cos.squeeze(0)[..., ::2].to(torch_mod.bfloat16).contiguous(),
                new_sin.squeeze(0)[..., ::2].to(torch_mod.bfloat16).contiguous(),
            )
        else:
            vis_freqs_cis = (new_cos, new_sin)

        precomputed_txt = getattr(self, "_metamorph_precomputed_txt", None)
        target_dtype = (
            encoder_hidden_states.dtype if encoder_hidden_states is not None else img.dtype
        )
        if skip_text_stream:
            vec = _embed_time_only(self.condition_embedder, timestep, target_dtype)
            txt = None
        elif precomputed_txt is not None:
            vec = _embed_time_only(self.condition_embedder, timestep, target_dtype)
            txt = precomputed_txt
        else:
            vec, txt = self.condition_embedder(timestep, encoder_hidden_states)
        vec = vec.unflatten(-1, (dit_mod.NUM_MODULATION_CHUNKS, -1))

        use_memo = bool(
            kv_cache_pre_rope
            and cached_temporal_ids is not None
            and kv_cache_mode in {"reuse", "reuse_store"}
        )
        assembly_stamp = None
        if use_memo:
            cached_ids_src = torch_mod.as_tensor(cached_temporal_ids, dtype=torch_mod.long)
            temporal_sig = (
                tuple(cached_ids_src.shape),
                tuple(cached_ids_src.reshape(-1).tolist()),
            )
            assembly_stamp = (
                self._kv_cache_scope,
                tuple(self._kv_cache_selected_chunk_ids or ()),
                bool(self._kv_cache_pre_rope),
                temporal_sig,
                self._kv_cache_generation,
            )

        cached_freqs_cis = None
        if use_memo and assembly_stamp == self._kv_assembly_version:
            cached_freqs_cis = self._kv_assembly_freqs
        elif kv_cache_pre_rope and cached_temporal_ids is not None:
            cached_ids_tensor = torch_mod.as_tensor(
                cached_temporal_ids, device=device, dtype=torch_mod.long
            )
            cached_frame_ids = self._get_token_frame_ids(
                (cached_ids_tensor.shape[1], current_patch_shape[1], current_patch_shape[2]),
                device,
                temporal_ids=cached_ids_tensor[0],
            )
            cached_vis_freqs = self.get_rotary_pos_embed_from_ids(
                frame_ids=cached_frame_ids,
                spatial_shape=(current_patch_shape[1], current_patch_shape[2]),
            )
            cached_freqs_cis = (
                cached_vis_freqs[0].unsqueeze(0),
                cached_vis_freqs[1].unsqueeze(0),
            )
            if use_memo:
                self._kv_assembly_version = assembly_stamp
                self._kv_assembly_freqs = cached_freqs_cis
                self._kv_assembly_cache = {}

        graph_assembler = getattr(self, "_graph_kv_assembler", None)
        graph_writer = getattr(self, "_graph_kv_writer", None)
        kv_reader_fn = (
            self._read_layer_kv_cache if kv_cache_mode in {"reuse", "reuse_store"} else None
        )
        kv_writer_fn = (
            graph_writer
            if graph_writer is not None
            else (self._write_layer_kv_cache if kv_cache_mode in {"store", "reuse_store"} else None)
        )
        kv_assembler_fn = (
            graph_assembler
            if graph_assembler is not None
            else (self._assemble_layer_kv_cache_cached if use_memo else None)
        )

        store_only_no_out = bool(
            skip_text_stream and kv_cache_mode == "store" and kv_writer_fn is not None
        )
        last_layer = len(self.double_blocks) - 1
        for layer_idx, block in enumerate(self.double_blocks):
            img, txt = block(
                img,
                txt,
                vec,
                vis_freqs_cis,
                layer_idx=layer_idx,
                kv_cache_reader=None if graph_assembler is not None else kv_reader_fn,
                kv_cache_writer=kv_writer_fn,
                kv_cache_assembler=kv_assembler_fn,
                skip_text_stream=skip_text_stream,
                kv_cache_pre_rope=kv_cache_pre_rope,
                cached_freqs_cis=cached_freqs_cis,
                stop_after_kv_write=(store_only_no_out and layer_idx == last_layer),
            )

        if store_only_no_out:
            return hidden_states, txt

        img = img[:, :current_seq_len]
        img = self.proj_out(self.norm_out(img))
        img = self.unpatchify(
            img, current_patch_shape[0], current_patch_shape[1], current_patch_shape[2]
        )
        return (img, txt)

    block_cls.forward = _fast_block_forward
    tf_cls.forward = _fast_transformer_forward
    dit_mod._metamorph_patched = True


def _patch_graph_runner(torch_mod: Any) -> None:
    """Hoist per-chunk text projection in CUDA graph & add `seed_prev1_only` helper."""
    try:
        gr_mod: Any = importlib.import_module("xvideo.serving.graph_runner")
    except Exception:
        return

    runner_cls = getattr(gr_mod, "StreamingGraphRunner", None)
    if runner_cls is None or getattr(gr_mod, "_metamorph_patched", False):
        return

    orig_bind = runner_cls.bind_session
    orig_seed = runner_cls.seed_from_cache

    def _bind_session(self: Any, token: int, prompt_embeds: Any) -> None:
        orig_bind(self, token, prompt_embeds)
        self._metamorph_last_prev1_id = None

    def _detach_pub_alias(
        runner: Any,
        scope_store: dict[Any, Any],
        mem_id: Any,
    ) -> dict[Any, Any] | None:
        store = scope_store.get(mem_id)
        if store is None:
            return None
        # Detach frozen anchor entries if they alias the 2-slot pub_k/pub_v ring buffer.
        sample_k = store[0]["key"] if 0 in store and isinstance(store[0], dict) else None
        pub_k = getattr(runner, "pub_k", None)
        if (
            sample_k is not None
            and pub_k is not None
            and hasattr(sample_k, "untyped_storage")
            and hasattr(pub_k, "untyped_storage")
            and sample_k.untyped_storage().data_ptr() == pub_k.untyped_storage().data_ptr()
        ):
            detached = {
                li: {
                    "key": entry["key"].clone(),
                    "value": entry["value"].clone(),
                    "pre_rope": entry.get("pre_rope", True),
                }
                for li, entry in store.items()
            }
            scope_store[mem_id] = detached
            return detached
        return store

    def _seed_from_cache(
        self: Any,
        scope_store: dict[Any, Any],
        *,
        sink_mem_id: int,
        prev1_mem_id: int,
        prev1_pos: int,
        ref_mem_id: int | None,
    ) -> None:
        _detach_pub_alias(self, scope_store, sink_mem_id)
        _detach_pub_alias(self, scope_store, prev1_mem_id)
        orig_seed(
            self,
            scope_store,
            sink_mem_id=sink_mem_id,
            prev1_mem_id=prev1_mem_id,
            prev1_pos=prev1_pos,
            ref_mem_id=ref_mem_id,
        )
        self._metamorph_last_prev1_id = prev1_mem_id

    def _seed_prev1_only(
        self: Any,
        scope_store: dict[Any, Any],
        *,
        prev1_mem_id: int,
        prev1_pos: int,
    ) -> None:
        store = _detach_pub_alias(self, scope_store, prev1_mem_id)
        if store is None:
            raise RuntimeError(f"graph seed_prev1_only: python cache missing mem_id={prev1_mem_id}")
        self._seed_segment(store, self.prev1_off, self.chunk_tokens, self._pos_freqs(prev1_pos))
        self.pool_dirty = False
        self._metamorph_last_prev1_id = prev1_mem_id

    def _capture_hoisted_txt(self: Any, *, timesteps: Any, sigmas: Any) -> None:
        tf = self.transformer
        mem_pool = torch_mod.cuda.graph_pool_handle()
        torch_mod.cuda.synchronize(self.device)

        def run_denoise() -> Any:
            with self.autocast_ctx(), tf.cache_context("cond"):
                return tf(
                    hidden_states=self.in_latent,
                    timestep=self.in_timestep,
                    encoder_hidden_states=self.in_prompt,
                    ref_video_latent=self.in_ref_latent,
                    current_temporal_ids=self.in_current_ids,
                    cached_temporal_ids=None,
                    kv_cache_mode="reuse",
                    kv_cache_scope="cond",
                    kv_cache_chunk_id=None,
                    kv_cache_selected_chunk_ids=[],
                    kv_cache_pre_rope=True,
                )[0]

        def run_store() -> None:
            with self.autocast_ctx(), tf.cache_context("cond"):
                tf(
                    hidden_states=self.in_store_latent,
                    timestep=self.in_store_timestep,
                    encoder_hidden_states=self.in_prompt,
                    current_temporal_ids=self.in_current_ids,
                    cached_temporal_ids=None,
                    kv_cache_mode="store",
                    kv_cache_scope="cond",
                    kv_cache_chunk_id=None,
                    kv_cache_selected_chunk_ids=[],
                    kv_cache_pre_rope=True,
                    skip_text_stream=True,
                )

        def run_commit() -> None:
            seg = slice(self.prev1_off, self.prev1_off + self.chunk_tokens)
            for li in range(self.num_layers):
                roped = gr_mod.apply_rotary_emb(
                    self.stage_k[li], (self.commit_cos, self.commit_sin)
                )
                self.pool_k[li, :, seg].copy_(roped)
                self.pool_v[li, :, seg].copy_(self.stage_v[li])

        ts_vals = [float(t) for t in timesteps]
        dt_vals = [float(sigmas[i + 1] - sigmas[i]) for i in range(len(ts_vals))]

        class _CompositeCudaGraph:
            """Backwards-compatible `full_graph` proxy replaying denoise then KV store/commit."""

            __slots__ = ("_denoise", "_store_commit")

            def __init__(self, denoise_graph: Any, store_commit_graph: Any) -> None:
                self._denoise = denoise_graph
                self._store_commit = store_commit_graph

            def replay(self) -> None:
                self._denoise.replay()
                self._store_commit.replay()

        def run_denoise_phase() -> Any:
            lat32 = self.in_noise.to(torch_mod.float32)
            tf._graph_kv_assembler = self._pool_assembler
            tf._graph_kv_writer = None
            has_text_embedder = hasattr(getattr(tf, "condition_embedder", None), "text_embedder")
            if has_text_embedder:
                with self.autocast_ctx():
                    tf._metamorph_precomputed_txt = tf.condition_embedder.text_embedder(
                        self.in_prompt
                    )
            try:
                for t_val, dt in zip(ts_vals, dt_vals, strict=True):
                    self.in_latent.copy_(lat32.to(self.dtype))
                    self.in_timestep.fill_(t_val)
                    pred = run_denoise()
                    lat32 = lat32 + pred.to(torch_mod.float32) * dt
            finally:
                tf._metamorph_precomputed_txt = None
                tf._graph_kv_assembler = None
            self.in_store_latent.copy_(lat32.to(self.dtype))
            return lat32

        def run_store_commit_phase() -> None:
            tf._graph_kv_assembler = None
            tf._graph_kv_writer = self._stage_writer
            try:
                run_store()
            finally:
                tf._graph_kv_writer = None
            run_commit()

        try:
            with cuda_graph_capture_guard(), no_inference_mode(torch_mod):
                run_denoise_phase()
                run_store_commit_phase()
                torch_mod.cuda.synchronize(self.device)

                g_denoise = torch_mod.cuda.CUDAGraph()
                with torch_mod.cuda.graph(
                    g_denoise, pool=mem_pool, capture_error_mode="thread_local"
                ):
                    self.out_latents = run_denoise_phase()

                g_store = torch_mod.cuda.CUDAGraph()
                with torch_mod.cuda.graph(
                    g_store, pool=mem_pool, capture_error_mode="thread_local"
                ):
                    run_store_commit_phase()

                self.denoise_graph = g_denoise
                self.store_commit_graph = g_store
                self.full_graph = _CompositeCudaGraph(g_denoise, g_store)
                torch_mod.cuda.synchronize(self.device)
        finally:
            tf._graph_kv_assembler = None
            tf._graph_kv_writer = None
            tf._metamorph_precomputed_txt = None

        self.ready = True

    runner_cls.bind_session = _bind_session
    runner_cls.seed_from_cache = _seed_from_cache
    runner_cls.seed_prev1_only = _seed_prev1_only
    runner_cls.capture = _capture_hoisted_txt
    gr_mod._metamorph_patched = True


def _patch_pipeline_latent_stats(torch_mod: Any) -> None:
    """Cache `latents_mean` / `latents_std` GPU tensors per `(device, dtype)` on `Pipeline`."""
    try:
        pipe_mod: Any = importlib.import_module("xvideo.models.pipeline")
    except Exception:
        return

    pipe_cls = getattr(pipe_mod, "Pipeline", None)
    if pipe_cls is None or getattr(pipe_mod, "_metamorph_patched", False):
        return

    def _get_stats(self: Any, device: Any, dtype: Any) -> tuple[Any, Any]:
        cache = getattr(self, "_metamorph_latent_stats_cache", None)
        if cache is None:
            cache = {}
            self._metamorph_latent_stats_cache = cache
        key = (str(device), str(dtype))
        pair = cache.get(key)
        if pair is None:
            mean = torch_mod.tensor(self.vae.config.latents_mean, device=device, dtype=dtype).view(
                1, -1, 1, 1, 1
            )
            std = torch_mod.tensor(self.vae.config.latents_std, device=device, dtype=dtype).view(
                1, -1, 1, 1, 1
            )
            pair = (mean, std)
            cache[key] = pair
        return pair

    def _normalize_latents(self: Any, latent: Any) -> Any:
        mean, std = _get_stats(self, latent.device, latent.dtype)
        return (latent - mean) / std

    def _denormalize_latents(self: Any, latent: Any) -> Any:
        mean, std = _get_stats(self, latent.device, latent.dtype)
        return latent * std + mean

    pipe_cls.normalize_latents = _normalize_latents
    pipe_cls.denormalize_latents = _denormalize_latents
    pipe_mod._metamorph_patched = True


def _patch_streaming_session(
    torch_mod: Any,
    *,
    upscaler: Any = None,
) -> None:
    """Hook `JoyOmniV2VStreamingSession` for static CUDA graphs, GPU YUV, and zero-PIL ingress."""
    try:
        stream_mod: Any = importlib.import_module("xvideo.serving.joyomni_streaming")
    except Exception:
        return

    sess_cls = getattr(stream_mod, "JoyOmniV2VStreamingSession", None)
    if sess_cls is None:
        return
    sess_cls._metamorph_upscaler = upscaler
    if getattr(stream_mod, "_metamorph_patched", False):
        return

    f_mod = torch_mod.nn.functional

    def _graph_runner_for_chunk(
        self: Any,
        *,
        chunk_idx: int,
        selected_chunk_ids: list[int],
        gather_chunk_ids: list[int],
    ) -> Any:
        mti = self.settings.max_temporal_ids
        mti = stream_mod.GRAPH_WINDOW_CHUNKS - 1 if mti is None else mti
        if not stream_mod.graph_env_enabled() or self.settings.num_inference_steps < 1:
            return None
        if (
            self.chunk_size != 1
            or len(selected_chunk_ids) != stream_mod.GRAPH_WINDOW_CHUNKS
            or not self.settings.store_clean_self_only
        ):
            return None
        if gather_chunk_ids != [0, chunk_idx - 1, chunk_idx]:
            return None
        # Allow both [0, k-1, k] and static-frozen [0, anchor_id, k] windows on the graph!
        if selected_chunk_ids[0] != 0 or selected_chunk_ids[-1] != chunk_idx:
            return None

        runner = self.runtime.graph_runners.get(self._graph_key())
        if runner is None or not getattr(runner, "ready", False):
            return None

        if runner.bound_token != self._session_serial:
            runner.bind_session(self._session_serial, self.streaming_cond_embeds)

        prev1_id = selected_chunk_ids[1]
        prev1_pos = min(chunk_idx - 1, int(mti) - 1)
        scope_store = self.pipeline.transformer._inference_kv_cache["cond"]
        sink_mem_id = self.pipeline._kv_cache_memory_id("clean", 0)
        prev1_mem_id = self.pipeline._kv_cache_memory_id("clean", prev1_id)
        ref_mem_id = (
            self.pipeline._kv_cache_memory_id("ref_image") if self.ref_image_kv_prefilled else None
        )

        if runner.pool_dirty or runner.last_graph_chunk != chunk_idx - 1:
            needed = [sink_mem_id, prev1_mem_id] + ([ref_mem_id] if ref_mem_id is not None else [])
            if any(mem_id not in scope_store for mem_id in needed):
                return None
            runner.seed_from_cache(
                scope_store,
                sink_mem_id=sink_mem_id,
                prev1_mem_id=prev1_mem_id,
                prev1_pos=prev1_pos,
                ref_mem_id=ref_mem_id,
            )
        elif prev1_id != chunk_idx - 1:
            if hasattr(runner, "seed_prev1_only"):
                if prev1_mem_id not in scope_store:
                    return None
                runner.seed_prev1_only(
                    scope_store,
                    prev1_mem_id=prev1_mem_id,
                    prev1_pos=prev1_pos,
                )
            else:
                needed = [sink_mem_id, prev1_mem_id] + (
                    [ref_mem_id] if ref_mem_id is not None else []
                )
                if any(mem_id not in scope_store for mem_id in needed):
                    return None
                runner.seed_from_cache(
                    scope_store,
                    sink_mem_id=sink_mem_id,
                    prev1_mem_id=prev1_mem_id,
                    prev1_pos=prev1_pos,
                    ref_mem_id=ref_mem_id,
                )

        runner.set_positions(chunk_idx)
        return runner

    def _is_stop_requested(self: Any) -> bool:
        stop_ev = getattr(self, "_stop_event", None)
        if stop_ev is not None and callable(getattr(stop_ev, "is_set", None)) and stop_ev.is_set():
            return True
        return bool(getattr(self, "_stop_requested", False))

    def _pack_h264_decoded(
        self: Any,
        decoded_pixels: Any,
        *,
        is_chunk_start: bool = False,
    ) -> list[Any]:
        post_device = self.postprocess_device
        dev_type = getattr(torch_mod.device(post_device), "type", "cpu")
        x = decoded_pixels.to(device=post_device)
        upscaler = getattr(sess_cls, "_metamorph_upscaler", None)
        if dev_type == "cuda":
            upscaler_dtype = getattr(upscaler, "dtype", None) if upscaler is not None else None
            if upscaler_dtype is not None:
                target_dtype = upscaler_dtype
            elif x.dtype in (torch_mod.float16, getattr(torch_mod, "bfloat16", torch_mod.float16)):
                target_dtype = x.dtype
            else:
                target_dtype = torch_mod.float16
            if x.dtype != target_dtype:
                x = x.to(target_dtype)
        elif x.dtype != torch_mod.float32:
            x = x.to(torch_mod.float32)

        rgb_01 = x[0].mul(0.5).add_(0.5).clamp_(0.0, 1.0).permute(1, 0, 2, 3)
        if upscaler is not None:
            try:
                rgb_01 = upscaler.upscale(rgb_01, is_chunk_start=is_chunk_start)
            except TypeError:
                rgb_01 = upscaler.upscale(rgb_01)
        rgb_f = rgb_01.mul_(255.0).clamp_(0.0, 255.0)
        t_frames, _, height, width = rgb_f.shape
        rgb_calc = rgb_f if dev_type == "cuda" else rgb_f.float()
        r, g, b = rgb_calc[:, 0], rgb_calc[:, 1], rgb_calc[:, 2]
        # ITU-R BT.709 limited-range (Studio Swing: Y in [16, 235], Cb/Cr in [16, 240])
        # matching ingress `_yuv_chunk_to_rgb` and GStreamer `colorimetry=bt709`.
        y_plane = (
            (0.182586 * r + 0.614231 * g + 0.062007 * b + 16.0)
            .round()
            .clamp(16, 235)
            .to(torch_mod.uint8)
        )
        if dev_type == "cuda":
            try:
                rgb_half = f_mod.avg_pool2d(rgb_calc, kernel_size=2, stride=2)
            except (TypeError, RuntimeError):
                rgb_half = f_mod.avg_pool2d(rgb_calc.float(), kernel_size=2, stride=2)
        else:
            rgb_half = f_mod.avg_pool2d(rgb_calc.float(), kernel_size=2, stride=2)
        r2, g2, b2 = rgb_half[:, 0], rgb_half[:, 1], rgb_half[:, 2]
        u_plane = (
            (-0.100644 * r2 - 0.338572 * g2 + 0.439216 * b2 + 128.0)
            .round()
            .clamp(16, 240)
            .to(torch_mod.uint8)
        )
        v_plane = (
            (0.439216 * r2 - 0.398942 * g2 - 0.040274 * b2 + 128.0)
            .round()
            .clamp(16, 240)
            .to(torch_mod.uint8)
        )

        y_flat = y_plane.reshape(t_frames, height * width)
        u_flat = u_plane.reshape(t_frames, (height // 2) * (width // 2))
        v_flat = v_plane.reshape(t_frames, (height // 2) * (width // 2))
        i420_gpu = torch_mod.cat([y_flat, u_flat, v_flat], dim=1).reshape(
            t_frames, height + height // 2, width
        )
        i420_cpu: np.ndarray
        if dev_type == "cuda":
            pin_shape = tuple(i420_gpu.shape)
            pin_cache = getattr(self, "_metamorph_egress_pinned", None)
            if pin_cache is None:
                pin_cache = {}
                self._metamorph_egress_pinned = pin_cache
            pinned = pin_cache.get(pin_shape)
            if pinned is None:
                with contextlib.suppress(RuntimeError, TypeError):
                    pinned = torch_mod.empty(pin_shape, dtype=torch_mod.uint8, pin_memory=True)
                    pin_cache[pin_shape] = pinned
            if pinned is not None:
                pinned.copy_(i420_gpu)
                i420_cpu = pinned.numpy().copy()
            else:
                i420_cpu = i420_gpu.cpu().numpy()
        else:
            i420_cpu = i420_gpu.cpu().numpy()
        return [
            _CpuI420Chunk(planes=i420_cpu[t], width=width, height=height) for t in range(t_frames)
        ]

    def _pack_decoded_pixels(
        self: Any,
        decoded_pixels: Any,
        *,
        profile: dict[str, Any] | None = None,
        chunk_idx: int,
    ) -> list[Any]:
        no_grad_ctx = (
            torch_mod.no_grad() if hasattr(torch_mod, "no_grad") else contextlib.nullcontext()
        )
        with no_grad_ctx:
            if not self.runtime.lossless_output and self.settings.output_codec == "h264":
                return _pack_h264_decoded(self, decoded_pixels, is_chunk_start=True)

            post_device = self.postprocess_device
            dev_type = getattr(torch_mod.device(post_device), "type", "cpu")
            x = decoded_pixels.to(device=post_device)
            if x.dtype != torch_mod.float16 and dev_type == "cuda":
                x = x.to(torch_mod.float16)
            elif dev_type != "cuda":
                x = x.to(torch_mod.float32)

            if self.runtime.lossless_output:
                # (1, 3, T, H, W) -> (T, 3, H, W) uint8 RGB in [0, 255]
                rgb_f = x[0].mul(127.5).add_(127.5).clamp_(0.0, 255.0).permute(1, 0, 2, 3)
                frames_hwc = rgb_f.round().to(torch_mod.uint8).permute(0, 2, 3, 1).contiguous()
                return list(frames_hwc.cpu().numpy())

            rgb_f = x[0].mul(127.5).add_(127.5).clamp_(0.0, 255.0).permute(1, 0, 2, 3)
            quality = max(1, min(100, int(self.runtime.output_quality)))
            chw_u8 = rgb_f.round().to(torch_mod.uint8).contiguous()
            if getattr(stream_mod, "_NVJPEG_OK", False) and chw_u8.device.type == "cuda":
                started = time.perf_counter()
                try:
                    cur_stream = torch_mod.cuda.current_stream(chw_u8.device)
                    cur_stream.synchronize()
                    encoded = stream_mod._tv_encode_jpeg(list(chw_u8.unbind(0)), quality=quality)
                    torch_mod.cuda.synchronize(chw_u8.device)
                    jpegs = [bytes(e.cpu().numpy()) for e in encoded]
                    if profile is not None:
                        profile["jpeg_encode_s"] = float(profile.get("jpeg_encode_s", 0.0)) + (
                            time.perf_counter() - started
                        )
                    return jpegs
                except Exception as exc:
                    stream_mod._NVJPEG_OK = False
                    print(
                        f"#####[STREAM] nvJPEG encode failed, falling back to cv2: {exc!r}",
                        flush=True,
                    )

            cv2: Any = importlib.import_module("cv2")

            arr_hwc = chw_u8.permute(0, 2, 3, 1).contiguous().cpu().numpy()
            started = time.perf_counter()
            enc_params = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
            jpegs = []
            for t in range(arr_hwc.shape[0]):
                bgr = cv2.cvtColor(arr_hwc[t], cv2.COLOR_RGB2BGR)
                ok, buf = cv2.imencode(".jpg", bgr, enc_params)
                if not ok:
                    raise RuntimeError(f"cv2.imencode failed for frame {t} of chunk {chunk_idx}")
                jpegs.append(buf.tobytes())
            if profile is not None:
                profile["jpeg_encode_s"] = float(profile.get("jpeg_encode_s", 0.0)) + (
                    time.perf_counter() - started
                )
            return jpegs

    def _get_critical_event(self: Any, job: Any) -> threading.Event:
        events = getattr(self, "_metamorph_critical_events", None)
        if events is None:
            events = {}
            self._metamorph_critical_events = events
        key = id(job)
        ev = events.get(key)
        if ev is None:
            ev = threading.Event()
            events[key] = ev
            while len(events) > 64:
                oldest_key = next(iter(events))
                if oldest_key == key:
                    break
                old_ev = events.pop(oldest_key, None)
                if old_ev is not None:
                    old_ev.set()
        return ev

    def _release_critical_event(self: Any, job: Any) -> None:
        events = getattr(self, "_metamorph_critical_events", None)
        if events is None:
            return
        ev = events.get(id(job))
        if ev is not None:
            ev.set()

    def _cleanup_critical_event(self: Any, job: Any) -> None:
        _release_critical_event(self, job)

    orig_denoise_chunk_graph = getattr(sess_cls, "_denoise_chunk_graph", None)
    orig_request_stop = getattr(sess_cls, "request_stop", None)

    def _denoise_chunk_graph_deferred(
        self: Any,
        runner: Any,
        ref_chunk_latent: Any,
        current_chunk_latents: Any,
        *,
        profile: dict[str, Any],
        history_chunk_ids: list[int],
        active_chunk_id: int,
    ) -> Any:
        denoise_g = getattr(runner, "denoise_graph", None)
        store_g = getattr(runner, "store_commit_graph", None)
        if not getattr(self, "_metamorph_defer_store_commit", False) or (
            denoise_g is None or store_g is None
        ):
            if orig_denoise_chunk_graph is not None:
                return orig_denoise_chunk_graph(
                    self,
                    runner,
                    ref_chunk_latent,
                    current_chunk_latents,
                    profile=profile,
                    history_chunk_ids=history_chunk_ids,
                    active_chunk_id=active_chunk_id,
                )
            raise RuntimeError("Missing upstream _denoise_chunk_graph implementation.")

        no_grad_ctx = (
            torch_mod.no_grad() if hasattr(torch_mod, "no_grad") else contextlib.nullcontext()
        )
        with no_grad_ctx:
            profile["graph_path"] = 1
            runner.in_ref_latent.copy_(ref_chunk_latent.to(self.target_dtype))
            started = self._timer_start(self.device)
            runner.in_noise.copy_(current_chunk_latents.to(self.target_dtype))
            denoise_g.replay()
            self._timer_record(profile, "dit_forward_cond_s", started)
            out_latents = runner.out_latents.clone()

            keep_before_store = {
                self.pipeline._kv_cache_memory_id("clean", cid) for cid in history_chunk_ids
            }
            if self.ref_image_kv_prefilled:
                keep_before_store.add(self.pipeline._kv_cache_memory_id("ref_image"))
            active_mem_id = self.pipeline._kv_cache_memory_id("clean", active_chunk_id)

            def _commit_store() -> None:
                with no_grad_ctx:
                    st = self._timer_start(self.device)
                    store_g.replay()
                    self.pipeline.transformer.evict_kv_cache_chunks(keep_before_store)
                    scope_store = self.pipeline.transformer._inference_kv_cache["cond"]
                    runner.publish_to_cache(scope_store, active_mem_id)
                    runner.last_graph_chunk = active_chunk_id
                    self._timer_record(profile, "kv_store_forward_s", st)

            self._metamorph_pending_store_commit = _commit_store
            return out_latents

    def _dit_worker_deferred(self: Any) -> None:
        assert self._dit_queue is not None
        assert self._decode_queue is not None
        while True:
            self._set_debug_state("dit-denoise", "wait_dit_queue")
            q_started = time.perf_counter()
            encoded = self._queue_get(self._dit_queue)
            if encoded is None:
                self._set_debug_state("dit-denoise", "stop")
                return
            self._record_queue_wait(encoded.job.profile, "q_wait_dit_s", q_started)
            critical_ev = _get_critical_event(self, encoded.job)
            try:
                with self.runtime.dit_lock:
                    self._set_debug_state("dit-denoise", "denoise", encoded.job.chunk_idx)
                    dit_stream_ctx = (
                        torch_mod.cuda.stream(self._dit_stream)
                        if self._dit_stream is not None
                        else contextlib.nullcontext()
                    )
                    self._metamorph_pending_store_commit = None
                    self._metamorph_defer_store_commit = True
                    try:
                        with dit_stream_ctx:
                            stream_mod._consume_on_current_stream(
                                encoded.ready_event, encoded.ref_chunk_latent
                            )
                            current_chunk_latents = self._denoise_chunk(
                                encoded.ref_chunk_latent,
                                profile=encoded.job.profile,
                                chunk_idx=encoded.job.chunk_idx,
                                frozen_anchor_id=encoded.job.frozen_anchor_id,
                            )
                            self.runtime._log_dit_precision()
                            pending_commit = self._metamorph_pending_store_commit
                            self._metamorph_pending_store_commit = None
                            if pending_commit is None:
                                self._evict_after_store(
                                    encoded.job.chunk_idx,
                                    frozen_anchor_id=encoded.job.frozen_anchor_id,
                                )
                            dit_ready = stream_mod._record_ready_event()
                    finally:
                        self._metamorph_defer_store_commit = False

                    self._set_debug_state("dit-denoise", "put_decode_queue", encoded.job.chunk_idx)
                    self._queue_put(
                        self._decode_queue,
                        stream_mod._DenoisedChunk(
                            job=encoded.job,
                            current_chunk_latents=current_chunk_latents,
                            ready_event=dit_ready,
                        ),
                    )
                    self._inc_debug_counter("denoised_chunks")

                    if pending_commit is not None:
                        # Yield GPU SMs to VAE decode + frame-0 SPAN when no next chunk is waiting
                        if self._dit_queue.empty() and not _is_stop_requested(self):
                            critical_ev.wait(timeout=0.08)
                        with dit_stream_ctx:
                            pending_commit()
                            self._evict_after_store(
                                encoded.job.chunk_idx,
                                frozen_anchor_id=encoded.job.frozen_anchor_id,
                            )
            except BaseException as exc:
                _release_critical_event(self, encoded.job)
                self._set_debug_state("dit-denoise", "error", encoded.job.chunk_idx)
                self._set_worker_error(exc)
                return

    def _decode_worker_prioritized(self: Any) -> None:
        assert self._decode_queue is not None
        assert self._pseudo_queue is not None
        assert self._postprocess_queue is not None
        while True:
            self._set_debug_state("vae-decode", "wait_decode_queue")
            q_started = time.perf_counter()
            denoised = self._queue_get(self._decode_queue)
            if denoised is None:
                self._set_debug_state("vae-decode", "stop")
                return
            self._record_queue_wait(denoised.job.profile, "q_wait_decode_s", q_started)
            try:
                self._set_debug_state("vae-decode", "decode_pixels", denoised.job.chunk_idx)
                dec_stream_ctx = (
                    torch_mod.cuda.stream(self._decode_stream)
                    if self._decode_stream is not None
                    else contextlib.nullcontext()
                )
                with dec_stream_ctx:
                    stream_mod._consume_on_current_stream(
                        denoised.ready_event, denoised.current_chunk_latents
                    )
                    decoded_pixels = self._decode_chunk_pixels(
                        denoised.current_chunk_latents,
                        profile=denoised.job.profile,
                        chunk_idx=denoised.job.chunk_idx,
                    )
                    dec_ready = stream_mod._record_ready_event()

                # Dispatch postprocess FIRST so frame 0 starts SPAN/I420 before pseudo-encode.
                self._set_debug_state("vae-decode", "put_postprocess_queue", denoised.job.chunk_idx)
                self._queue_put(
                    self._postprocess_queue,
                    stream_mod._DecodedPixelsChunk(
                        job=denoised.job,
                        decoded_pixels=decoded_pixels,
                        ready_event=dec_ready,
                    ),
                )
                self._set_debug_state("vae-decode", "put_pseudo_queue", denoised.job.chunk_idx)
                self._queue_put(
                    self._pseudo_queue,
                    stream_mod._DecodedPixelsChunk(
                        job=denoised.job,
                        decoded_pixels=decoded_pixels,
                        ready_event=dec_ready,
                    ),
                )
                self._inc_debug_counter("decoded_pixel_chunks")
            except BaseException as exc:
                _release_critical_event(self, denoised.job)
                self._set_debug_state("vae-decode", "error", denoised.job.chunk_idx)
                self._set_worker_error(exc)
                return

    def _pseudo_worker_deferred(self: Any) -> None:
        assert self._pseudo_queue is not None
        while True:
            self._set_debug_state("pseudo-encode", "wait_pseudo_queue")
            q_started = time.perf_counter()
            decoded = self._queue_get(self._pseudo_queue)
            if decoded is None:
                self._set_debug_state("pseudo-encode", "stop")
                return
            self._record_queue_wait(decoded.job.profile, "q_wait_pseudo_s", q_started)
            try:
                critical_ev = _get_critical_event(self, decoded.job)
                if self._pseudo_queue.empty() and not _is_stop_requested(self):
                    critical_ev.wait(timeout=0.06)
                self._set_debug_state("pseudo-encode", "pseudo_encode", decoded.job.chunk_idx)
                ps_stream_ctx = (
                    torch_mod.cuda.stream(self._pseudo_stream)
                    if self._pseudo_stream is not None
                    else contextlib.nullcontext()
                )
                with ps_stream_ctx:
                    stream_mod._consume_on_current_stream(
                        decoded.ready_event, decoded.decoded_pixels
                    )
                    self._encode_next_decode_pseudo_latent(
                        decoded.decoded_pixels,
                        profile=decoded.job.profile,
                        chunk_idx=decoded.job.chunk_idx,
                    )
                self._inc_debug_counter("pseudo_encoded_chunks")
            except BaseException as exc:
                self._set_debug_state("pseudo-encode", "error", decoded.job.chunk_idx)
                self._set_worker_error(exc)
                return

    def _postprocess_worker_streaming(self: Any) -> None:
        assert self._postprocess_queue is not None
        assert self._result_queue is not None
        no_grad_ctx = (
            torch_mod.no_grad() if hasattr(torch_mod, "no_grad") else contextlib.nullcontext()
        )
        while True:
            self._set_debug_state("postprocess", "wait_postprocess_queue")
            q_started = time.perf_counter()
            decoded = self._queue_get(self._postprocess_queue)
            if decoded is None:
                self._set_debug_state("postprocess", "stop")
                return
            self._record_queue_wait(decoded.job.profile, "q_wait_postprocess_s", q_started)
            try:
                self._set_debug_state("postprocess", "pack_frames", decoded.job.chunk_idx)
                pp_stream_ctx = (
                    torch_mod.cuda.stream(self._post_stream)
                    if self._post_stream is not None
                    else contextlib.nullcontext()
                )
                is_h264_split = (
                    self.settings.output_codec == "h264"
                    and not self.runtime.lossless_output
                    and hasattr(decoded.decoded_pixels, "shape")
                    and len(decoded.decoded_pixels.shape) == 5
                    and int(decoded.decoded_pixels.shape[2]) > 1
                )
                if is_h264_split:
                    t_total = int(decoded.decoded_pixels.shape[2])
                    valid_n = (
                        min(t_total, int(decoded.job.valid_count))
                        if decoded.job.valid_count is not None
                        else t_total
                    )
                    aligned_metas = self._align_source_metas(decoded.job.source_metas, t_total)
                    if valid_n <= 1:
                        with pp_stream_ctx, no_grad_ctx:
                            stream_mod._consume_on_current_stream(
                                decoded.ready_event, decoded.decoded_pixels
                            )
                            packed_one = _pack_h264_decoded(
                                self,
                                decoded.decoded_pixels[:, :, : max(1, valid_n)],
                                is_chunk_start=True,
                            )
                        _release_critical_event(self, decoded.job)
                        self._finish_chunk_profile(decoded.job.profile, decoded.job.total_started)
                        self._log_chunk_profile(
                            decoded.job.profile, len(decoded.job.source_frames), len(packed_one)
                        )
                        self._set_debug_state(
                            "postprocess", "put_result_queue", decoded.job.chunk_idx
                        )
                        self._queue_put(
                            self._result_queue,
                            stream_mod.StreamingChunkResult(
                                jpegs=packed_one,
                                profile=decoded.job.profile,
                                source_metas=aligned_metas[: len(packed_one)],
                                elapsed=float(decoded.job.profile.get("total_server_chunk_s", 0.0)),
                                valid_count=len(packed_one),
                            ),
                        )
                        self._inc_debug_counter("postprocessed_chunks")
                    else:
                        # Frame-0-first streaming: pack and emit frame 0 immediately (~89% lower
                        # TTFF), release deferred DiT store/pseudo-encode, then pack frames 1..N-1.
                        with pp_stream_ctx, no_grad_ctx:
                            stream_mod._consume_on_current_stream(
                                decoded.ready_event, decoded.decoded_pixels
                            )
                            first_packed = _pack_h264_decoded(
                                self,
                                decoded.decoded_pixels[:, :, 0:1],
                                is_chunk_start=True,
                            )
                        partial_res = stream_mod.StreamingChunkResult(
                            jpegs=first_packed,
                            profile=decoded.job.profile,
                            source_metas=aligned_metas[:1],
                            elapsed=0.0,
                            valid_count=len(first_packed),
                        )
                        partial_res._metamorph_partial = True
                        partial_res._metamorph_continuation = False
                        self._queue_put(self._result_queue, partial_res)
                        _release_critical_event(self, decoded.job)

                        with pp_stream_ctx, no_grad_ctx:
                            rest_packed = _pack_h264_decoded(
                                self,
                                decoded.decoded_pixels[:, :, 1:valid_n],
                                is_chunk_start=False,
                            )
                        self._finish_chunk_profile(decoded.job.profile, decoded.job.total_started)
                        self._log_chunk_profile(
                            decoded.job.profile,
                            len(decoded.job.source_frames),
                            len(first_packed) + len(rest_packed),
                        )
                        final_res = stream_mod.StreamingChunkResult(
                            jpegs=rest_packed,
                            profile=decoded.job.profile,
                            source_metas=aligned_metas[1:valid_n],
                            elapsed=float(decoded.job.profile.get("total_server_chunk_s", 0.0)),
                            valid_count=len(rest_packed),
                        )
                        final_res._metamorph_partial = False
                        final_res._metamorph_continuation = True
                        self._set_debug_state(
                            "postprocess", "put_result_queue", decoded.job.chunk_idx
                        )
                        self._queue_put(self._result_queue, final_res)
                        self._inc_debug_counter("postprocessed_chunks")
                else:
                    with pp_stream_ctx:
                        stream_mod._consume_on_current_stream(
                            decoded.ready_event, decoded.decoded_pixels
                        )
                        packed = self._pack_decoded_pixels(
                            decoded.decoded_pixels,
                            profile=decoded.job.profile,
                            chunk_idx=decoded.job.chunk_idx,
                        )
                    _release_critical_event(self, decoded.job)
                    n_out = len(packed)
                    self._finish_chunk_profile(decoded.job.profile, decoded.job.total_started)
                    self._log_chunk_profile(
                        decoded.job.profile, len(decoded.job.source_frames), n_out
                    )
                    self._set_debug_state("postprocess", "put_result_queue", decoded.job.chunk_idx)
                    self._queue_put(
                        self._result_queue,
                        stream_mod.StreamingChunkResult(
                            jpegs=packed,
                            profile=decoded.job.profile,
                            source_metas=self._align_source_metas(decoded.job.source_metas, n_out),
                            elapsed=float(decoded.job.profile.get("total_server_chunk_s", 0.0)),
                            valid_count=decoded.job.valid_count,
                        ),
                    )
                    self._inc_debug_counter("postprocessed_chunks")
            except BaseException as exc:
                self._set_debug_state("postprocess", "error", decoded.job.chunk_idx)
                self._set_worker_error(exc)
                return
            finally:
                _cleanup_critical_event(self, decoded.job)

    def _drain_async_results_partial_aware(self: Any) -> list[Any]:
        if self._result_queue is None:
            return []
        results: list[Any] = []
        completed = 0
        while True:
            try:
                res = self._result_queue.get_nowait()
                results.append(res)
                if not getattr(res, "_metamorph_partial", False):
                    completed += 1
            except queue.Empty:
                break
        if completed:
            self._inc_debug_counter("returned_results", completed)
        return results

    def _wait_async_result_partial_aware(self: Any, timeout: float = 0.05) -> Any | None:
        self._raise_worker_error_if_needed()
        if self._result_queue is None:
            time.sleep(timeout)
            return None
        try:
            res = self._result_queue.get(timeout=timeout)
            if not getattr(res, "_metamorph_partial", False):
                self._inc_debug_counter("returned_results")
            return res
        except queue.Empty:
            self._raise_worker_error_if_needed()
            return None

    def _request_stop_wake(self: Any) -> None:
        events = getattr(self, "_metamorph_critical_events", None)
        if events is not None:
            for ev in list(events.values()):
                ev.set()
        if orig_request_stop is not None:
            orig_request_stop(self)

    def _resize_frame(self: Any, frame: Any) -> Any:
        target_w, target_h = self.settings.width, self.settings.height
        if isinstance(frame, _Yuv420Frame):
            return frame
        if torch_mod.is_tensor(frame):
            return frame
        if isinstance(frame, np.ndarray):
            if frame.shape[1] == target_w and frame.shape[0] == target_h:
                return frame
            cv2: Any = importlib.import_module("cv2")

            return cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

        from PIL import Image

        if frame.mode != "RGB":
            frame = frame.convert("RGB")
        if frame.size == (target_w, target_h):
            return frame
        resampling_cls: Any = getattr(Image, "Resampling", Image)
        return frame.resize((target_w, target_h), resampling_cls.BICUBIC)

    def _frames_to_tensor(self: Any, frames: list[Any]) -> Any:
        target_w, target_h = self.settings.width, self.settings.height
        encode_device = stream_mod._module_device(self.pipeline.vae)
        on_cuda = torch_mod.cuda.is_available() and encode_device.type == "cuda"

        first = frames[0]
        if torch_mod.is_tensor(first):
            # nvJPEG path: CUDA uint8 (3, H, W) tensors
            if any(f.shape[-2:] != (target_h, target_w) for f in frames):
                resized_tensors = [
                    f_mod.interpolate(
                        f.to(encode_device).unsqueeze(0).float(),
                        size=(target_h, target_w),
                        mode="bilinear",
                        align_corners=False,
                    ).squeeze(0)
                    if f.shape[-2:] != (target_h, target_w)
                    else f.to(encode_device).float()
                    for f in frames
                ]
                stacked = torch_mod.stack(resized_tensors, dim=0)
            else:
                stacked = torch_mod.stack([f.to(encode_device) for f in frames], dim=0).float()
            pixel = stacked.permute(1, 0, 2, 3).unsqueeze(0)
            return pixel / 127.5 - 1.0

        def _yuv_chunk_to_rgb(stacked_yuv: np.ndarray) -> Any:
            t_frames, h_yuv, src_w = stacked_yuv.shape
            src_h = h_yuv * 2 // 3
            yuv_t = torch_mod.from_numpy(stacked_yuv)
            if on_cuda:
                yuv_t = yuv_t.to(encode_device, non_blocking=True)
            flat = yuv_t.reshape(t_frames, -1)
            y_n = src_h * src_w
            uv_n = (src_h // 2) * (src_w // 2)
            y_f = flat[:, :y_n].reshape(t_frames, 1, src_h, src_w).float()
            u_f = flat[:, y_n : y_n + uv_n].reshape(t_frames, 1, src_h // 2, src_w // 2).float()
            v_f = flat[:, y_n + uv_n :].reshape(t_frames, 1, src_h // 2, src_w // 2).float()
            uv_up = f_mod.interpolate(
                torch_mod.cat([u_f, v_f], dim=1),
                size=(src_h, src_w),
                mode="bilinear",
                align_corners=False,
            )
            cb = uv_up[:, 0:1] - 128.0
            cr = uv_up[:, 1:2] - 128.0
            y_c = (y_f - 16.0) * (255.0 / 219.0)
            chroma_scale = 255.0 / 224.0
            r = (y_c + (1.5748 * chroma_scale) * cr).clamp(0.0, 255.0)
            g = (y_c - (0.187324 * chroma_scale) * cb - (0.468124 * chroma_scale) * cr).clamp(
                0.0, 255.0
            )
            b = (y_c + (1.8556 * chroma_scale) * cb).clamp(0.0, 255.0)
            rgb = torch_mod.cat([r, g, b], dim=1)
            if src_h != target_h or src_w != target_w:
                rgb = f_mod.interpolate(
                    rgb, size=(target_h, target_w), mode="bilinear", align_corners=False
                )
            return rgb

        if isinstance(first, _Yuv420Frame):
            # H.264 YUV420p (BT.709 limited-range) -> RGB directly on GPU
            if all(
                isinstance(f, _Yuv420Frame) and f.width == first.width and f.height == first.height
                for f in frames
            ):
                rgb = _yuv_chunk_to_rgb(np.stack([f.i420 for f in frames], axis=0))
            else:
                parts = []
                for f in frames:
                    if isinstance(f, _Yuv420Frame):
                        parts.append(_yuv_chunk_to_rgb(f.i420[None, :, :]))
                    else:
                        resized_f = self._resize_frame(f)
                        arr_f = (
                            resized_f
                            if isinstance(resized_f, np.ndarray)
                            else np.asarray(resized_f, dtype=np.uint8)
                        )
                        t_f = torch_mod.from_numpy(arr_f[None, ...])
                        if on_cuda:
                            t_f = t_f.to(encode_device, non_blocking=True)
                        parts.append(t_f.permute(0, 3, 1, 2).float())
                rgb = torch_mod.cat(parts, dim=0)
            pixel = rgb.permute(1, 0, 2, 3).unsqueeze(0)
            return pixel / 127.5 - 1.0

        resized = [self._resize_frame(f) for f in frames]
        arrays = [
            f if isinstance(f, np.ndarray) else np.asarray(f, dtype=np.uint8) for f in resized
        ]
        stacked_np = np.stack(arrays, axis=0)
        u8 = torch_mod.from_numpy(stacked_np)
        if on_cuda:
            pin_shape = tuple(stacked_np.shape)
            ring = getattr(self, "_metamorph_pinned_ring", None)
            if ring is None or len(ring) != 2 or tuple(ring[0][0].shape) != pin_shape:
                ring = None
                with contextlib.suppress(RuntimeError):
                    ring = [
                        [torch_mod.empty(pin_shape, dtype=torch_mod.uint8, pin_memory=True), None],
                        [torch_mod.empty(pin_shape, dtype=torch_mod.uint8, pin_memory=True), None],
                    ]
                    self._metamorph_pinned_ring = ring
                    self._metamorph_pinned_idx = 0
            if ring is not None:
                slot_idx = getattr(self, "_metamorph_pinned_idx", 0) % 2
                self._metamorph_pinned_idx = slot_idx ^ 1
                slot: list[Any] = ring[slot_idx]
                staging, prev_ev = slot[0], slot[1]
                if prev_ev is not None:
                    prev_ev.synchronize()
                staging.copy_(u8)
                u8 = staging.to(encode_device, non_blocking=True)
                cuda_mod = getattr(torch_mod, "cuda", None)
                if (
                    cuda_mod is not None
                    and hasattr(cuda_mod, "Event")
                    and hasattr(cuda_mod, "current_stream")
                ):
                    ev = cuda_mod.Event()
                    ev.record(cuda_mod.current_stream(encode_device))
                    slot[1] = ev
            else:
                u8 = u8.to(encode_device, non_blocking=True)
        pixel = u8.permute(3, 0, 1, 2).unsqueeze(0).to(torch_mod.float32)
        return pixel / 127.5 - 1.0

    @staticmethod
    def _chunk_last_frame_gray(source_frames: list[Any]) -> np.ndarray | None:
        if not source_frames:
            return None
        last = source_frames[-1]
        if isinstance(last, _Yuv420Frame):
            y_plane = last.i420[: last.height, :]
            cv2: Any = importlib.import_module("cv2")

            return cv2.resize(y_plane, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
        if torch_mod.is_tensor(last):
            lum = 0.299 * last[0].float() + 0.587 * last[1].float() + 0.114 * last[2].float()
            small = f_mod.interpolate(lum.unsqueeze(0).unsqueeze(0), size=(36, 64), mode="area")
            return small.squeeze(0).squeeze(0).cpu().numpy().astype(np.float32)
        if isinstance(last, np.ndarray):
            cv2_np: Any = importlib.import_module("cv2")

            small_rgb = cv2_np.resize(last, (64, 36), interpolation=cv2_np.INTER_AREA)
            return cv2_np.cvtColor(small_rgb, cv2_np.COLOR_RGB2GRAY).astype(np.float32)
        return np.asarray(last.convert("L").resize((64, 36)), dtype=np.float32)

    def _encode_streaming_prompt(self: Any, anchor_frame: Any) -> None:
        from PIL import Image

        no_grad_ctx = (
            torch_mod.no_grad() if hasattr(torch_mod, "no_grad") else contextlib.nullcontext()
        )
        with no_grad_ctx:
            prompt_image: Any
            if isinstance(anchor_frame, _Yuv420Frame):
                cv2_y: Any = importlib.import_module("cv2")

                rgb = cv2_y.cvtColor(anchor_frame.i420, cv2_y.COLOR_YUV2RGB_I420)
                if hasattr(cv2_y, "transform"):
                    bt601_to_bt709 = np.array(
                        [
                            [1.086529, -0.072448, -0.014080],
                            [0.096451, 0.844939, 0.058610],
                            [-0.014082, -0.027645, 1.041727],
                        ],
                        dtype=np.float32,
                    )
                    rgb = cv2_y.transform(rgb, bt601_to_bt709)
                prompt_image = Image.fromarray(rgb, mode="RGB")
            elif torch_mod.is_tensor(anchor_frame):
                prompt_image = Image.fromarray(
                    anchor_frame.permute(1, 2, 0).detach().cpu().numpy(), mode="RGB"
                )
            elif isinstance(anchor_frame, np.ndarray):
                prompt_image = Image.fromarray(anchor_frame, mode="RGB")
            else:
                prompt_image = anchor_frame

            prompt_image = self._resize_frame(prompt_image)

            prompt = f"<|im_start|>user\n<image>\n{self.prompt}<|im_end|>\n"
            max_sequence_length = self.settings.max_sequence_length or int(
                self.cfg.text_token_max_length
            )
            prompt_embeds, _ = self.pipeline.encode_prompt(
                prompt=[prompt],
                images=[prompt_image],
                device=self.device,
                num_videos_per_prompt=1,
                max_sequence_length=max_sequence_length,
                template_type="video",
            )
            self.streaming_cond_embeds = prompt_embeds

    sess_cls._graph_runner_for_chunk = _graph_runner_for_chunk
    sess_cls._pack_decoded_pixels = _pack_decoded_pixels
    if orig_denoise_chunk_graph is not None:
        sess_cls._denoise_chunk_graph = _denoise_chunk_graph_deferred
    if hasattr(sess_cls, "_dit_worker"):
        sess_cls._dit_worker = _dit_worker_deferred
    if hasattr(sess_cls, "_decode_worker"):
        sess_cls._decode_worker = _decode_worker_prioritized
    if hasattr(sess_cls, "_pseudo_worker"):
        sess_cls._pseudo_worker = _pseudo_worker_deferred
    if hasattr(sess_cls, "_postprocess_worker"):
        sess_cls._postprocess_worker = _postprocess_worker_streaming
    if hasattr(sess_cls, "_drain_async_results"):
        sess_cls._drain_async_results = _drain_async_results_partial_aware
    if hasattr(sess_cls, "wait_async_result"):
        sess_cls.wait_async_result = _wait_async_result_partial_aware
    if orig_request_stop is not None:
        sess_cls.request_stop = _request_stop_wake
    sess_cls._resize_frame = _resize_frame
    sess_cls._frames_to_tensor = _frames_to_tensor
    sess_cls._chunk_last_frame_gray = staticmethod(_chunk_last_frame_gray)
    sess_cls._encode_streaming_prompt = _encode_streaming_prompt
    stream_mod._metamorph_patched = True


def _read_safetensors_metadata(path: Path) -> dict[str, str]:
    with open(path, "rb") as fh:
        header_len_bytes = fh.read(8)
        if len(header_len_bytes) != 8:
            return {}
        header_len = struct.unpack("<Q", header_len_bytes)[0]
        header = json.loads(fh.read(header_len).decode("utf-8"))
    meta = header.get("__metadata__", {})
    return dict(meta) if isinstance(meta, dict) else {}


def _find_mlp_up_down_and_act(ff: Any, torch_mod: Any) -> tuple[Any, Any, Any]:
    up_lin = down_lin = gelu_mod = None
    for m in ff.net:
        if isinstance(m, torch_mod.nn.Linear) and down_lin is None and up_lin is not None:
            down_lin = m
            continue
        if isinstance(m, torch_mod.nn.Linear) and up_lin is None:
            up_lin = m
            continue
        if hasattr(m, "proj") and isinstance(m.proj, torch_mod.nn.Linear) and up_lin is None:
            up_lin = m.proj
            gelu_mod = m
    approx = getattr(gelu_mod, "approximate", "tanh") if gelu_mod is not None else "tanh"
    return up_lin, down_lin, approx


def load_prequantized_fp8_dit(
    cfg: Any,
    device_obj: Any,
    *,
    models_mod: Any,
    torch_mod: Any,
) -> Any:
    """Load a pre-quantized FP8 `.safetensors` DiT directly to GPU without 31 GiB bf16 RAM."""
    dit_path = Path(cfg.dit_ckpt)
    meta = _read_safetensors_metadata(dit_path)
    if "metamorph_fp8_format" not in meta:
        raise ValueError(f"{dit_path} does not have metamorph_fp8_format metadata")

    load_file = importlib.import_module("safetensors.torch").load_file

    fp8_mod: Any = importlib.import_module("xvideo.models.dit.fp8_linear")
    dit_mod: Any = importlib.import_module("xvideo.models.dit.dit")
    pipe_mod: Any = importlib.import_module("xvideo.models.pipeline")
    dtype = pipe_mod.PRECISION_TO_TYPE[cfg.dit_precision]

    ckpt_fa = meta.get("metamorph_fp8_fast_accum", "1") == "1"
    runtime_fa = bool(getattr(fp8_mod, "_FAST_ACCUM", False))

    tensors = load_file(str(dit_path), device=str(device_obj))

    with torch_mod.device("meta"):
        model = models_mod.Transformer3DModel(
            dtype=dtype, device="meta", **models_mod._arch_params(cfg.dit_arch_config)
        )

    stream_specs = {
        "img": (
            ("attn_qkv", "_fp8_img_attn_qkv"),
            ("attn_proj", "_fp8_img_attn_proj"),
            ("mlp.net.0.proj", "_fp8_img_mlp_up"),
            ("mlp.net.2", "_fp8_img_mlp_down"),
        ),
        "txt": (
            ("attn_qkv", "_fp8_txt_attn_qkv"),
            ("attn_proj", "_fp8_txt_attn_proj"),
            ("mlp.net.0.proj", "_fp8_txt_mlp_up"),
            ("mlp.net.2", "_fp8_txt_mlp_down"),
        ),
    }

    for idx, block in enumerate(model.double_blocks):
        for stream, entries in stream_specs.items():
            all_present = all(
                f"double_blocks.{idx}.{stream}_{suffix}.weight_fp8" in tensors
                and f"double_blocks.{idx}.{stream}_{suffix}.weight_scale" in tensors
                for suffix, _ in entries
            )
            if not all_present:
                continue

            for suffix, attr_name in entries:
                key_base = f"double_blocks.{idx}.{stream}_{suffix}"
                w_nk = tensors.pop(f"{key_base}.weight_fp8")
                w_s = tensors.pop(f"{key_base}.weight_scale")
                bias = tensors.pop(f"{key_base}.bias", None)

                w_cm = w_nk.t()
                if ckpt_fa != runtime_fa:
                    # Rescale cleanly if runtime JOYOMNI_FP8_FAST_ACCUM differs from file.
                    w_bf16 = (w_cm.t().float() * w_s.unsqueeze(1)).to(torch_mod.bfloat16)
                    w_cm, w_s = fp8_mod._quantize_weight_per_channel(w_bf16)

                if bias is not None:
                    bias = bias.to(device=device_obj, dtype=dtype)
                fp8_lin = fp8_mod.Fp8Linear(w_cm, w_s, bias, out_dtype=dtype)
                setattr(block, attr_name, fp8_lin)

            ff = getattr(block, f"{stream}_mlp")
            up_lin, down_lin, approx = _find_mlp_up_down_and_act(ff, torch_mod)
            setattr(
                block,
                f"_{stream}_mlp_act",
                lambda x, _a=approx: torch_mod.nn.functional.gelu(x, approximate=_a),
            )
            for lin in (
                getattr(block, f"{stream}_attn_qkv"),
                getattr(block, f"{stream}_attn_proj"),
                up_lin,
                down_lin,
            ):
                if lin is not None:
                    lin.weight = torch_mod.nn.Parameter(
                        torch_mod.empty(0, device=device_obj, dtype=dtype),
                        requires_grad=False,
                    )
                    if lin.bias is not None:
                        lin.bias = None
            setattr(block, f"_fp8_{stream}_installed", True)

    remaining = {k: (v.to(dtype=dtype) if v.is_floating_point() else v) for k, v in tensors.items()}
    if (
        "img_in.weight" in remaining
        and hasattr(model, "img_in")
        and model.img_in.weight.shape != remaining["img_in.weight"].shape
    ):
        w_img = remaining["img_in.weight"]
        logger.info("Inflate img_in.weight from %s to %s", w_img.shape, model.img_in.weight.shape)
        remaining["img_in.weight"] = w_img.reshape_as(w_img.new_zeros(model.img_in.weight.shape))
    model.load_state_dict(remaining, assign=True, strict=False)
    model = model.to(device=device_obj)
    if getattr(model.config, "causal", False):
        model.config.use_inference_kv_cache = True
    model.requires_grad_(False)
    dit_mod._metamorph_fp8_direct_loaded = True
    logger.info("Loaded pre-quantized FP8 DiT directly onto %s from %s", device_obj, dit_path)
    return model.eval()


def _load_pth_dit_low_ram(
    cfg: Any,
    device_obj: Any,
    *,
    models_mod: Any,
    torch_mod: Any,
) -> Any:
    """Load a `.pth` DiT via `meta` + `assign=True` so mmap pages are never duplicated in RAM."""
    lowvram_mod: Any = importlib.import_module("xvideo.lowvram")
    pipe_mod: Any = importlib.import_module("xvideo.models.pipeline")
    low_vram = bool(lowvram_mod.low_vram_enabled()) and device_obj.type == "cuda"

    logger.info("Loading DiT checkpoint (zero-copy meta+assign): %s", cfg.dit_ckpt)
    mmap_ok = "SPACE_ID" not in os.environ
    try:
        raw = torch_mod.load(cfg.dit_ckpt, map_location="cpu", weights_only=True, mmap=mmap_ok)
    except TypeError:
        raw = torch_mod.load(cfg.dit_ckpt, map_location="cpu", weights_only=True)

    state_dict = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
    del raw

    for prefix in ("model.", "module.", "transformer."):
        if any(k.startswith(prefix) for k in state_dict):
            state_dict = {
                (k[len(prefix) :] if k.startswith(prefix) else k): v for k, v in state_dict.items()
            }

    dtype = pipe_mod.PRECISION_TO_TYPE[cfg.dit_precision]
    with torch_mod.device("meta"):
        model = models_mod.Transformer3DModel(
            dtype=dtype, device="meta", **models_mod._arch_params(cfg.dit_arch_config)
        )

    load_state_dict: dict[str, Any] = {}
    for k, v in state_dict.items():
        if (
            k == "img_in.weight"
            and hasattr(model, "img_in")
            and model.img_in.weight.shape != v.shape
        ):
            logger.info("Inflate %s from %s to %s", k, v.shape, model.img_in.weight.shape)
            v = v.reshape_as(v.new_zeros(model.img_in.weight.shape))
        load_state_dict[k] = v
    del state_dict

    missing_keys, unexpected_keys = model.load_state_dict(load_state_dict, strict=True, assign=True)
    del load_state_dict
    if missing_keys:
        logger.warning("Missing keys when loading DiT: %s", list(missing_keys)[:20])
    if unexpected_keys:
        logger.warning("Unexpected keys when loading DiT: %s", list(unexpected_keys)[:20])

    if low_vram:
        dit_mod: Any = importlib.import_module("xvideo.models.dit.dit")
        fp8_streams = [s for s in ("img", "txt") if dit_mod._fp8_stream_wanted(s)]
        for name, child in model.named_children():
            if name != "double_blocks":
                child.to(device=device_obj, dtype=dtype)
        for i, block in enumerate(model.double_blocks):
            block.to(device=device_obj, dtype=dtype)
            for stream in fp8_streams:
                dit_mod._maybe_install_fp8_stream(block, stream)
            if (i + 1) % 8 == 0:
                gc.collect()
        gc.collect()
        if hasattr(torch_mod, "cuda") and hasattr(torch_mod.cuda, "empty_cache"):
            torch_mod.cuda.empty_cache()
    else:
        model = model.to(device=device_obj, dtype=dtype)
        gc.collect()

    if hasattr(model, "requires_grad_"):
        model.requires_grad_(False)
    return model.eval()


def _patch_load_dit(torch_mod: Any) -> None:
    """Hook `xvideo.models.models.load_dit` for low-RAM `.pth` and direct FP8 `.safetensors`."""
    try:
        models_mod: Any = importlib.import_module("xvideo.models.models")
    except Exception:
        return
    if getattr(models_mod, "_metamorph_patched", False) or not hasattr(models_mod, "load_dit"):
        return

    orig_load_dit = models_mod.load_dit

    @functools.wraps(orig_load_dit)
    def _fast_load_dit(cfg: Any, device: Any) -> Any:
        ckpt = getattr(cfg, "dit_ckpt", None)
        if isinstance(ckpt, str) and Path(ckpt).is_file():
            if ckpt.endswith(".safetensors"):
                meta = _read_safetensors_metadata(Path(ckpt))
                if "metamorph_fp8_format" in meta:
                    return load_prequantized_fp8_dit(
                        cfg, torch_mod.device(device), models_mod=models_mod, torch_mod=torch_mod
                    )
            return _load_pth_dit_low_ram(
                cfg, torch_mod.device(device), models_mod=models_mod, torch_mod=torch_mod
            )
        return orig_load_dit(cfg, device)

    models_mod.load_dit = _fast_load_dit
    models_mod._metamorph_patched = True

    stream_mod: Any = importlib.import_module("xvideo.serving.joyomni_streaming")
    if hasattr(stream_mod, "load_dit"):
        stream_mod.load_dit = _fast_load_dit


def _patch_vae_rng_guard(torch_mod: Any) -> None:
    """Guard default-generator `DiagonalGaussianDistribution.sample` against graph capture."""
    del torch_mod
    try:
        vae_mod: Any = importlib.import_module("xvideo.models.vae.vae")
    except Exception:
        return

    dist_cls = getattr(vae_mod, "DiagonalGaussianDistribution", None)
    if (
        dist_cls is None
        or getattr(dist_cls, "_metamorph_rng_guard_patched", False)
        or not hasattr(dist_cls, "sample")
    ):
        return

    orig_sample = dist_cls.sample

    @functools.wraps(orig_sample)
    def _guarded_sample(self: Any, generator: Any = None) -> Any:
        if generator is None:
            with cuda_rng_guard():
                return orig_sample(self, generator=generator)
        return orig_sample(self, generator=generator)

    dist_cls.sample = _guarded_sample
    dist_cls._metamorph_rng_guard_patched = True


def install_joyai_runtime_hooks(
    *,
    upscaler: Any = None,
) -> None:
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
        _patch_streaming_session(
            torch_mod,
            upscaler=upscaler,
        )
