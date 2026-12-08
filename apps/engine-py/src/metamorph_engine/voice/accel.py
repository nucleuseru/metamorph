"""Zero-quality-loss GPU acceleration helpers for Seed-VC voice conversion."""

from __future__ import annotations

import contextlib
import logging
import math
import sys
from collections.abc import Callable
from typing import Any

logger = logging.getLogger("metamorph_engine.voice.accel")


def configure_torch_cuda_backends(torch_mod: Any, device: Any) -> None:
    """Enable TF32 and cuDNN autotuning for fixed-shape voice kernels on CUDA."""
    if getattr(device, "type", None) != "cuda":
        return
    backends = getattr(torch_mod, "backends", None)
    if backends is not None:
        cuda_be = getattr(backends, "cuda", None)
        matmul = getattr(cuda_be, "matmul", None) if cuda_be is not None else None
        if matmul is not None and hasattr(matmul, "allow_tf32"):
            matmul.allow_tf32 = True
        cudnn = getattr(backends, "cudnn", None)
        if cudnn is not None:
            if hasattr(cudnn, "allow_tf32"):
                cudnn.allow_tf32 = True
            if hasattr(cudnn, "benchmark"):
                cudnn.benchmark = True
    set_prec = getattr(torch_mod, "set_float32_matmul_precision", None)
    if callable(set_prec):
        with contextlib.suppress(Exception):
            set_prec("high")


def fold_all_weight_norms(module: Any, torch_mod: Any) -> int:
    """Fold weight_norm parametrizations across all submodules safely."""
    modules_fn = getattr(module, "modules", None)
    if not callable(modules_fn):
        return 0
    nn_mod = getattr(torch_mod, "nn", None)
    utils_mod = getattr(nn_mod, "utils", None) if nn_mod is not None else None
    if utils_mod is None:
        return 0
    remove_wn = getattr(utils_mod, "remove_weight_norm", None)
    parametrize_mod = getattr(utils_mod, "parametrize", None)
    remove_param = (
        getattr(parametrize_mod, "remove_parametrizations", None)
        if parametrize_mod is not None
        else None
    )

    folded = 0
    for sub in modules_fn():
        params = getattr(sub, "_parameters", None)
        if (
            callable(remove_wn)
            and isinstance(params, dict)
            and "weight_g" in params
            and "weight_v" in params
        ):
            with contextlib.suppress(ValueError, RuntimeError):
                remove_wn(sub)
                folded += 1
        parametrizations = getattr(sub, "parametrizations", None)
        if (
            callable(remove_param)
            and isinstance(parametrizations, dict)
            and "weight" in parametrizations
        ):
            with contextlib.suppress(ValueError, RuntimeError):
                remove_param(sub, "weight", leave_parametrized=True)
                folded += 1
    return folded


def _is_real_seedvc_model(model: Any) -> bool:
    cfm = getattr(model, "cfm", None)
    est = getattr(cfm, "estimator", None) if cfm is not None else None
    if est is None:
        return False
    transformer = getattr(est, "transformer", None)
    required_est = (
        "cond_projection",
        "cond_x_merge_linear",
        "t_embedder",
        "final_mlp",
        "input_pos",
    )
    return (
        transformer is not None
        and hasattr(transformer, "layers")
        and hasattr(transformer, "norm")
        and all(hasattr(est, attr) for attr in required_est)
        and hasattr(cfm, "solve_euler")
    )


def solve_euler_fast(
    cfm: Any,
    x: Any,
    prompt: Any,
    mu: Any,
    style: Any,
    t_span: Any,
    inference_cfg_rate: float = 0.5,
    *,
    torch_mod: Any,
    torch_f: Any,
) -> Any:
    """Hoisted CFG Euler solver for non-causal Seed-VC DiT without per-step syncs/masks."""
    est = cfm.estimator
    in_channels = int(est.in_channels)
    seq_len = x.size(2)
    prompt_len = prompt.size(-1)

    prompt_x = torch_mod.zeros_like(x)
    prompt_x[..., :prompt_len] = prompt[..., :prompt_len]
    x_cur = x.clone()
    x_cur[..., :prompt_len] = 0
    if getattr(cfm, "zero_prompt_speech_token", False):
        mu = mu.clone()
        mu[..., :prompt_len] = 0

    cfg_rate = float(inference_cfg_rate)
    use_cfg = cfg_rate > 0.0
    batch_eff = 2 if use_cfg else 1

    if use_cfg:
        prompt_x_t = torch_mod.cat([prompt_x, torch_mod.zeros_like(prompt_x)], dim=0).transpose(
            1, 2
        )
        mu_in = torch_mod.cat([mu, torch_mod.zeros_like(mu)], dim=0)
        style_in = torch_mod.cat([style, torch_mod.zeros_like(style)], dim=0)
    else:
        prompt_x_t = prompt_x.transpose(1, 2)
        mu_in = mu
        style_in = style

    # Run cond_projection & style_in on null CFG branches so their biases are kept.
    cond_proj = est.cond_projection(mu_in)
    merge_lin = est.cond_x_merge_linear
    w_x = merge_lin.weight[:, :in_channels]
    w_static = merge_lin.weight[:, in_channels:]
    static_parts = [prompt_x_t, cond_proj]
    style_as_token = bool(getattr(est, "style_as_token", False))
    time_as_token = bool(getattr(est, "time_as_token", False))
    if getattr(est, "transformer_style_condition", False) and not style_as_token:
        static_parts.append(style_in[:, None, :].expand(-1, seq_len, -1))
    static_merge = torch_f.linear(torch_mod.cat(static_parts, dim=-1), w_static, merge_lin.bias)

    style_tok = est.style_in(style_in).unsqueeze(1) if style_as_token else None
    total_tokens = seq_len + int(style_as_token) + int(time_as_token)
    input_pos = est.input_pos[:total_tokens]
    freqs_cis = est.transformer.freqs_cis[input_pos]
    long_skip = bool(getattr(est, "long_skip_connection", False))

    t = t_span[0]
    n_steps = int(t_span.shape[0]) - 1
    for step in range(1, n_steps + 1):
        dt = t_span[step] - t_span[step - 1]
        t_batch = t.expand(batch_eff)
        t1 = est.t_embedder(t_batch)
        x_t = (torch_mod.cat([x_cur, x_cur], dim=0) if use_cfg else x_cur).transpose(1, 2)
        x_in = torch_f.linear(x_t, w_x) + static_merge
        if style_as_token:
            x_in = torch_mod.cat([style_tok, x_in], dim=1)
        if time_as_token:
            x_in = torch_mod.cat([t1.unsqueeze(1), x_in], dim=1)

        x_res = est.transformer(
            x_in,
            t1.unsqueeze(1),
            input_pos,
            mask=None,
            full_attention=True,
            freqs_cis=freqs_cis,
        )
        if time_as_token:
            x_res = x_res[:, 1:]
        if style_as_token:
            x_res = x_res[:, 1:]
        if long_skip:
            x_res = est.skip_linear(torch_mod.cat([x_res, x_t], dim=-1))
        out = est.final_mlp(x_res).transpose(1, 2)

        if use_cfg:
            dphi_dt, cfg_dphi_dt = out.chunk(2, dim=0)
            dphi_dt = (1.0 + cfg_rate) * dphi_dt - cfg_rate * cfg_dphi_dt
        else:
            dphi_dt = out

        x_cur = x_cur + dt * dphi_dt
        t = t + dt
        x_cur[:, :, :prompt_len] = 0

    return x_cur


def patch_seedvc_dit_and_cfm(model: Any, torch_mod: Any, torch_f: Any) -> bool:
    """Patch Seed-VC Attention, Transformer, and CFM.solve_euler for FlashAttention-2 & hoisting."""
    if not _is_real_seedvc_model(model):
        return False

    cfm = model.cfm
    est = cfm.estimator
    transformer = est.transformer
    if getattr(cfm, "_metamorph_patched_cfm", False):
        return True

    dit_mod = sys.modules.get(est.__class__.__module__)
    apply_rotary_emb = getattr(dit_mod, "apply_rotary_emb", None) if dit_mod is not None else None
    if callable(apply_rotary_emb):
        for block in transformer.layers:
            attn = getattr(block, "attention", None)
            if attn is None or getattr(attn, "_metamorph_patched_attn", False):
                continue

            def _make_fast_attn_forward(attn_mod: Any) -> Callable[..., Any]:
                def _fast_attn_forward(
                    x: Any,
                    freqs_cis: Any,
                    mask: Any,
                    input_pos: Any = None,
                    context: Any = None,
                    context_freqs_cis: Any = None,
                ) -> Any:
                    bsz, seqlen, _ = x.shape
                    kv_size = attn_mod.n_local_heads * attn_mod.head_dim
                    q_size = attn_mod.n_head * attn_mod.head_dim
                    if context is None:
                        q, k, v = attn_mod.wqkv(x).split([q_size, kv_size, kv_size], dim=-1)
                        context_seqlen = seqlen
                    else:
                        q = attn_mod.wq(x)
                        k, v = attn_mod.wkv(context).split([kv_size, kv_size], dim=-1)
                        context_seqlen = context.shape[1]

                    q = q.view(bsz, seqlen, attn_mod.n_head, attn_mod.head_dim)
                    k = k.view(bsz, context_seqlen, attn_mod.n_local_heads, attn_mod.head_dim)
                    v = v.view(bsz, context_seqlen, attn_mod.n_local_heads, attn_mod.head_dim)

                    q = apply_rotary_emb(q, freqs_cis)
                    k = apply_rotary_emb(
                        k, context_freqs_cis if context_freqs_cis is not None else freqs_cis
                    )
                    q = q.transpose(1, 2)
                    k = k.transpose(1, 2)
                    v = v.transpose(1, 2)

                    if attn_mod.kv_cache is not None:
                        k, v = attn_mod.kv_cache.update(input_pos, k, v)

                    repeat_factor = attn_mod.n_head // attn_mod.n_local_heads
                    if repeat_factor > 1:
                        k = k.repeat_interleave(repeat_factor, dim=1)
                        v = v.repeat_interleave(repeat_factor, dim=1)

                    y = torch_f.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0)
                    out_dim = attn_mod.head_dim * attn_mod.n_head
                    y = y.transpose(1, 2).contiguous().view(bsz, seqlen, out_dim)
                    return attn_mod.wo(y)

                return _fast_attn_forward

            attn.forward = _make_fast_attn_forward(attn)
            attn._metamorph_patched_attn = True

    def _fast_transformer_forward(
        x: Any,
        c: Any,
        input_pos: Any = None,
        mask: Any = None,
        context: Any = None,
        context_input_pos: Any = None,
        cross_attention_mask: Any = None,
        *,
        full_attention: bool = False,
        freqs_cis: Any = None,
    ) -> Any:
        assert transformer.freqs_cis is not None, "Caches must be initialized first"
        if mask is None and not full_attention:
            if not transformer.training and getattr(transformer, "use_kv_cache", False):
                mask = transformer.causal_mask[None, None, input_pos]
            else:
                mask = transformer.causal_mask[None, None, input_pos]
                mask = mask[..., input_pos]
        if freqs_cis is None:
            freqs_cis = transformer.freqs_cis[input_pos]
        context_freqs_cis = (
            transformer.freqs_cis[context_input_pos] if context is not None else None
        )

        skip_in_x_list: list[Any] = []
        emit_skip = getattr(transformer, "layers_emit_skip", ())
        receive_skip = getattr(transformer, "layers_receive_skip", ())
        uvit_skip = bool(getattr(transformer, "uvit_skip_connection", False))
        for i, layer in enumerate(transformer.layers):
            skip_in_x = skip_in_x_list.pop(-1) if (uvit_skip and i in receive_skip) else None
            x = layer(
                x,
                c,
                input_pos,
                freqs_cis,
                mask,
                context,
                context_freqs_cis,
                cross_attention_mask,
                skip_in_x,
            )
            if uvit_skip and i in emit_skip:
                skip_in_x_list.append(x)
        return transformer.norm(x, c)

    transformer.forward = _fast_transformer_forward

    orig_solve_euler = cfm.solve_euler

    def _can_use_fast_euler(x: Any, x_lens: Any, unpadded: bool) -> bool:
        if est.training or getattr(est, "is_causal", False):
            return False
        if getattr(est, "final_layer_type", None) != "mlp":
            return False
        if x.size(0) != 1 or not hasattr(transformer, "freqs_cis") or transformer.freqs_cis is None:
            return False
        if unpadded or x_lens is None:
            return True
        if getattr(x_lens.device, "type", "cpu") == "cpu":
            return int(x_lens[0]) == x.size(2)
        return False

    def _patched_solve_euler(
        x: Any,
        x_lens: Any,
        prompt: Any,
        mu: Any,
        style: Any,
        f0: Any,
        t_span: Any,
        inference_cfg_rate: float = 0.5,
        *,
        unpadded: bool = False,
    ) -> Any:
        if _can_use_fast_euler(x, x_lens, unpadded):
            return solve_euler_fast(
                cfm,
                x,
                prompt,
                mu,
                style,
                t_span,
                inference_cfg_rate,
                torch_mod=torch_mod,
                torch_f=torch_f,
            )
        return orig_solve_euler(x, x_lens, prompt, mu, style, f0, t_span, inference_cfg_rate)

    cfm._metamorph_orig_solve_euler = orig_solve_euler
    cfm.solve_euler = _patched_solve_euler
    cfm._metamorph_patched_cfm = True
    return True


def fast_length_regulate(
    length_regulator: Any,
    s_alt: Any,
    target_len: int,
    torch_mod: Any,
    torch_f: Any,
) -> Any:
    """Bypass sequence_mask and GPU-syncing ylens.max() for unpadded continuous B=1 inputs."""
    length = max(1, int(target_len))
    can_fast = (
        not getattr(length_regulator, "training", False)
        and not getattr(length_regulator, "is_discrete", True)
        and not getattr(length_regulator, "f0_condition", True)
        and bool(getattr(length_regulator, "interpolate", False))
        and not hasattr(length_regulator, "vq")
        and hasattr(length_regulator, "content_in_proj")
        and hasattr(length_regulator, "model")
        and hasattr(s_alt, "size")
        and s_alt.size(0) == 1
    )
    if can_fast:
        x = length_regulator.content_in_proj(s_alt)
        x = torch_f.interpolate(x.transpose(1, 2).contiguous(), size=length, mode="nearest")
        return length_regulator.model(x).transpose(1, 2).contiguous()

    target_lengths = torch_mod.LongTensor([length]).to(s_alt.device)
    return length_regulator(s_alt, ylens=target_lengths, n_quantizers=3, f0=None)[0]


def compute_needed_hift_mel_frames(
    *,
    output_len: int,
    tail_len: int,
    sr: int,
    hop_length: int,
    left_context_s: float,
) -> int:
    """Compute minimum trailing mel frames required for HiFT without acoustic loss."""
    left_pad_frames = max(16, math.ceil(float(left_context_s) * float(sr) / float(hop_length)))
    emit_frames = math.ceil(float(output_len + tail_len) / float(hop_length))
    return emit_frames + left_pad_frames + 2
