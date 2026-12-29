"""Zero-quality-loss GPU acceleration helpers for Seed-VC voice conversion."""

from __future__ import annotations

import contextlib
import functools
import logging
import math
import sys
from collections import OrderedDict
from collections.abc import Callable, Generator
from typing import Any

from metamorph_engine.cuda_guard import (
    cuda_graph_capture_guard,
    cuda_rng_guard,
    no_inference_mode,
)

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


def _is_real_hift_generator(hift_gen: Any) -> bool:
    required = (
        "stft_window",
        "m_source",
        "_stft",
        "_istft",
        "ups",
        "resblocks",
        "source_downs",
        "source_resblocks",
        "conv_pre",
        "conv_post",
        "f0_predictor",
        "istft_params",
        "num_upsamples",
        "num_kernels",
        "lrelu_slope",
        "audio_limit",
    )
    return all(hasattr(hift_gen, attr) for attr in required)


def _set_nonpersistent_buffer(mod: Any, name: str, tensor: Any) -> None:
    """Register `tensor` as a non-persistent buffer on nn.Module or attribute on test doubles."""
    register_fn = getattr(mod, "register_buffer", None)
    if callable(register_fn):
        with contextlib.suppress(RuntimeError, TypeError):
            register_fn(name, tensor, persistent=False)
            return
    setattr(mod, name, tensor)


def patch_hift_generator(
    hift_gen: Any,
    torch_mod: Any,
    device: Any,
    *,
    mixed_precision: bool = True,
) -> bool:
    """Patch HiFTGenerator for GPU-native SineGen, cached GPU STFT window, and bf16 convs.

    Must only be applied to a real HiFTGenerator instance; mock modules are ignored cleanly.
    `infer_window` continues invoking `vocoder_fn(vc_target.float())` outside `autocast`, while
    this internal forward keeps `f0_predictor`, `m_source`, `_stft`, and `_istft` in FP32 and runs
    only the 57-layer conv stack in bfloat16 when supported.
    """
    if not _is_real_hift_generator(hift_gen):
        return False
    if getattr(hift_gen, "_metamorph_patched_hift", False):
        return True

    f_mod = torch_mod.nn.functional
    if hasattr(hift_gen, "stft_window") and hasattr(hift_gen.stft_window, "to"):
        hift_gen.stft_window = hift_gen.stft_window.to(device=device, dtype=torch_mod.float32)

    m_source = getattr(hift_gen, "m_source", None)
    sin_gen = getattr(m_source, "l_sin_gen", None)
    if sin_gen is not None and all(
        hasattr(sin_gen, attr)
        for attr in ("harmonic_num", "sampling_rate", "sine_amp", "noise_std", "voiced_threshold")
    ):
        harmonic_num = int(sin_gen.harmonic_num)
        sampling_rate = float(sin_gen.sampling_rate)
        sine_amp = float(sin_gen.sine_amp)
        noise_std = float(sin_gen.noise_std)
        voiced_threshold = float(sin_gen.voiced_threshold)
        harmonics = (
            torch_mod.arange(1, harmonic_num + 2, device=device, dtype=torch_mod.float32).view(
                1, -1, 1
            )
            / sampling_rate
        )
        _set_nonpersistent_buffer(sin_gen, "_metamorph_harmonics", harmonics)

        def _gpu_sinegen_forward(f0: Any) -> tuple[Any, Any, Any]:
            with torch_mod.no_grad(), torch_mod.autocast(device_type=f0.device.type, enabled=False):
                f0_f = f0.float()
                h_scale = sin_gen._metamorph_harmonics
                if h_scale.device != f0_f.device:
                    h_scale = h_scale.to(device=f0_f.device, dtype=torch_mod.float32)
                    sin_gen._metamorph_harmonics = h_scale
                f_mat = f0_f * h_scale
                theta_mat = (2.0 * math.pi) * torch_mod.remainder(
                    torch_mod.cumsum(f_mat, dim=-1), 1.0
                )
                with cuda_rng_guard():
                    phase_vec = torch_mod.empty(
                        (f0_f.size(0), harmonic_num + 1, 1),
                        device=f0_f.device,
                        dtype=torch_mod.float32,
                    ).uniform_(-math.pi, math.pi)
                    phase_vec[:, 0, :] = 0.0
                    sine_waves = sine_amp * torch_mod.sin(theta_mat + phase_vec)
                    uv = (f0_f > voiced_threshold).to(torch_mod.float32)
                    noise_amp = uv * noise_std + (1.0 - uv) * (sine_amp / 3.0)
                    noise = noise_amp * torch_mod.randn_like(sine_waves)
                return sine_waves * uv + noise, uv, noise

        sin_gen.forward = _gpu_sinegen_forward

    conv_stft_ok = all(hasattr(f_mod, a) for a in ("conv1d", "conv_transpose1d", "pad")) and all(
        hasattr(torch_mod, a) for a in ("cos", "sin", "cat", "ones", "full", "clamp")
    )

    if conv_stft_ok:
        n_fft = int(hift_gen.istft_params["n_fft"])
        hop_len = int(hift_gen.istft_params["hop_len"])
        half_bins = n_fft // 2 + 1
        pad = n_fft // 2

        n_idx = torch_mod.arange(0, n_fft, device=device, dtype=torch_mod.float32).view(1, n_fft)
        k_idx = torch_mod.arange(0, half_bins, device=device, dtype=torch_mod.float32).view(
            half_bins, 1
        )
        angles = (2.0 * math.pi / float(n_fft)) * (k_idx * n_idx)
        win_row = hift_gen.stft_window.view(1, n_fft)
        cos_a = torch_mod.cos(angles)
        sin_a = torch_mod.sin(angles)

        stft_basis = (
            torch_mod.cat([cos_a * win_row, -sin_a * win_row], dim=0)
            .view(2 * half_bins, 1, n_fft)
            .contiguous()
        )
        inv_scale = torch_mod.full(
            (half_bins, 1), 2.0 / float(n_fft), device=device, dtype=torch_mod.float32
        )
        inv_scale[0, 0] = 1.0 / float(n_fft)
        if n_fft % 2 == 0:
            inv_scale[-1, 0] = 1.0 / float(n_fft)
        istft_basis = (
            torch_mod.cat([(cos_a * inv_scale) * win_row, (-sin_a * inv_scale) * win_row], dim=0)
            .view(2 * half_bins, 1, n_fft)
            .contiguous()
        )
        win_sq_kernel = (hift_gen.stft_window * hift_gen.stft_window).view(1, 1, n_fft).contiguous()

        _set_nonpersistent_buffer(hift_gen, "_metamorph_stft_basis", stft_basis)
        _set_nonpersistent_buffer(hift_gen, "_metamorph_istft_basis", istft_basis)
        _set_nonpersistent_buffer(hift_gen, "_metamorph_win_sq_kernel", win_sq_kernel)

        def _fast_stft(x: Any) -> tuple[Any, Any]:
            with torch_mod.autocast(device_type=x.device.type, enabled=False):
                x_fp32 = x.float()
                squeeze_batch = x_fp32.dim() == 1
                x_3d = x_fp32.view(1, 1, -1) if squeeze_batch else x_fp32.unsqueeze(1)
                if pad > 0:
                    x_3d = f_mod.pad(x_3d, (pad, pad), mode="reflect")
                basis = hift_gen._metamorph_stft_basis
                if basis.device != x_3d.device:
                    basis = basis.to(device=x_3d.device, dtype=torch_mod.float32)
                    hift_gen._metamorph_stft_basis = basis
                spec = f_mod.conv1d(x_3d, basis, stride=hop_len)
                real = spec[:, :half_bins, :]
                imag = spec[:, half_bins:, :]
                if squeeze_batch:
                    return real.squeeze(0), imag.squeeze(0)
                return real, imag

        def _fast_istft(magnitude: Any, phase: Any) -> Any:
            with torch_mod.autocast(device_type=magnitude.device.type, enabled=False):
                mag = torch_mod.clamp(magnitude.float(), max=100.0)
                ph = phase.float()
                squeeze_batch = mag.dim() == 2
                if squeeze_batch:
                    mag = mag.unsqueeze(0)
                    ph = ph.unsqueeze(0)
                real = mag * torch_mod.cos(ph)
                imag = mag * torch_mod.sin(ph)
                spec_ri = torch_mod.cat([real, imag], dim=1)
                istft_b = hift_gen._metamorph_istft_basis
                win_sq_k = hift_gen._metamorph_win_sq_kernel
                if istft_b.device != spec_ri.device:
                    istft_b = istft_b.to(device=spec_ri.device, dtype=torch_mod.float32)
                    win_sq_k = win_sq_k.to(device=spec_ri.device, dtype=torch_mod.float32)
                    hift_gen._metamorph_istft_basis = istft_b
                    hift_gen._metamorph_win_sq_kernel = win_sq_k
                y_ola = f_mod.conv_transpose1d(spec_ri, istft_b, stride=hop_len)
                ones = torch_mod.ones(
                    (1, 1, spec_ri.size(-1)),
                    device=spec_ri.device,
                    dtype=torch_mod.float32,
                )
                win_env = f_mod.conv_transpose1d(ones, win_sq_k, stride=hop_len)
                if pad > 0:
                    y_ola = y_ola[..., pad:-pad]
                    win_env = win_env[..., pad:-pad]
                out = y_ola.squeeze(1) / torch_mod.clamp(win_env.squeeze(1), min=1e-11)
                return out.squeeze(0) if squeeze_batch else out

    else:

        def _fast_stft(x: Any) -> tuple[Any, Any]:
            with torch_mod.autocast(device_type=x.device.type, enabled=False):
                win = hift_gen.stft_window
                if win.device != x.device or win.dtype != torch_mod.float32:
                    win = win.to(device=x.device, dtype=torch_mod.float32)
                    hift_gen.stft_window = win
                n_fft = hift_gen.istft_params["n_fft"]
                hop_len = hift_gen.istft_params["hop_len"]
                spec = torch_mod.stft(
                    x.float(),
                    n_fft,
                    hop_len,
                    n_fft,
                    window=win,
                    return_complex=True,
                )
                spec = torch_mod.view_as_real(spec)
                return spec[..., 0], spec[..., 1]

        def _fast_istft(magnitude: Any, phase: Any) -> Any:
            with torch_mod.autocast(device_type=magnitude.device.type, enabled=False):
                mag = torch_mod.clamp(magnitude.float(), max=100.0)
                ph = phase.float()
                real = mag * torch_mod.cos(ph)
                imag = mag * torch_mod.sin(ph)
                win = hift_gen.stft_window
                if win.device != mag.device or win.dtype != torch_mod.float32:
                    win = win.to(device=mag.device, dtype=torch_mod.float32)
                    hift_gen.stft_window = win
                n_fft = hift_gen.istft_params["n_fft"]
                hop_len = hift_gen.istft_params["hop_len"]
                return torch_mod.istft(
                    torch_mod.complex(real, imag),
                    n_fft,
                    hop_len,
                    n_fft,
                    window=win,
                )

    hift_gen._stft = _fast_stft
    hift_gen._istft = _fast_istft

    cuda_mod = getattr(torch_mod, "cuda", None)
    bf16_fn = getattr(cuda_mod, "is_bf16_supported", None)
    bf16_ok = (
        mixed_precision
        and getattr(device, "type", None) == "cuda"
        and callable(bf16_fn)
        and bool(bf16_fn())
        and hasattr(torch_mod, "bfloat16")
    )

    if bf16_ok:

        def _bf16_hift_forward(x: Any, f0: Any = None) -> Any:
            x_fp32 = x.float()
            with torch_mod.autocast(device_type="cuda", enabled=False):
                f0 = hift_gen.f0_predictor(x_fp32) if f0 is None else f0.float()
                s = hift_gen._f02source(f0)
                s_stft_real, s_stft_imag = hift_gen._stft(s.squeeze(1))
                s_stft = torch_mod.cat([s_stft_real, s_stft_imag], dim=1)

            with torch_mod.autocast(device_type="cuda", dtype=torch_mod.bfloat16):
                h = hift_gen.conv_pre(x_fp32)
                for i in range(hift_gen.num_upsamples):
                    h = f_mod.leaky_relu(h, hift_gen.lrelu_slope)
                    h = hift_gen.ups[i](h)
                    if i == hift_gen.num_upsamples - 1:
                        h = hift_gen.reflection_pad(h)
                    si = hift_gen.source_downs[i](s_stft)
                    si = hift_gen.source_resblocks[i](si)
                    h = h + si
                    xs = hift_gen.resblocks[i * hift_gen.num_kernels](h)
                    for j in range(1, hift_gen.num_kernels):
                        xs = xs + hift_gen.resblocks[i * hift_gen.num_kernels + j](h)
                    h = xs / hift_gen.num_kernels
                h = f_mod.leaky_relu(h)
                h = hift_gen.conv_post(h)

            h = h.float()
            half_bins = hift_gen.istft_params["n_fft"] // 2 + 1
            magnitude = torch_mod.exp(h[:, :half_bins, :])
            phase = torch_mod.sin(h[:, half_bins:, :])
            out = hift_gen._istft(magnitude, phase)
            return torch_mod.clamp(out, -hift_gen.audio_limit, hift_gen.audio_limit)

        hift_gen.forward = _bf16_hift_forward

    hift_gen._metamorph_patched_hift = True
    return True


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


class _BaseCudaGraphCache:
    """Small LRU cache of captured CUDA graphs with graceful fallback to eager execution."""

    def __init__(self, torch_mod: Any, device: Any, *, enabled: bool, maxsize: int = 2) -> None:
        self._torch = torch_mod
        self._device = device
        self._enabled = bool(enabled)
        self._maxsize = max(1, int(maxsize))
        self._entries: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
        self._failed_keys: set[tuple[Any, ...]] = set()

    def _cuda_graph_supported(self) -> bool:
        if not self._enabled or getattr(self._device, "type", None) != "cuda":
            return False
        cuda_mod = getattr(self._torch, "cuda", None)
        return (
            cuda_mod is not None and hasattr(cuda_mod, "CUDAGraph") and hasattr(cuda_mod, "graph")
        )

    def clear(self) -> None:
        self._entries.clear()
        self._failed_keys.clear()

    def _store_entry(self, key: tuple[Any, ...], entry: Any) -> None:
        if key in self._entries:
            self._entries.move_to_end(key)
            self._entries[key] = entry
            return
        while len(self._entries) >= self._maxsize:
            self._entries.popitem(last=False)
        self._entries[key] = entry

    @contextlib.contextmanager
    def _replay_stream_ctx(self, stream: Any) -> Generator[None]:
        cuda_mod = getattr(self._torch, "cuda", None)
        if stream is None or cuda_mod is None or not hasattr(cuda_mod, "stream"):
            yield
            return
        caller_stream = (
            cuda_mod.current_stream(self._device) if hasattr(cuda_mod, "current_stream") else None
        )
        with cuda_mod.stream(stream):
            if (
                caller_stream is not None
                and stream is not caller_stream
                and hasattr(stream, "wait_stream")
            ):
                stream.wait_stream(caller_stream)
            yield

    def _capture_with_stream(
        self,
        key: tuple[Any, ...],
        stream: Any,
        fn: Callable[[], Any],
    ) -> tuple[Any, Any] | None:
        torch_mod = self._torch
        caller_stream = (
            torch_mod.cuda.current_stream(self._device)
            if hasattr(torch_mod.cuda, "current_stream")
            else None
        )
        capture_stream = stream
        if capture_stream is None and hasattr(torch_mod.cuda, "Stream"):
            capture_stream = torch_mod.cuda.Stream(device=self._device)
        stream_ctx = (
            torch_mod.cuda.stream(capture_stream)
            if capture_stream is not None
            else contextlib.nullcontext()
        )
        try:
            with cuda_graph_capture_guard(), no_inference_mode(torch_mod), stream_ctx:
                if (
                    capture_stream is not None
                    and caller_stream is not None
                    and capture_stream is not caller_stream
                    and hasattr(capture_stream, "wait_stream")
                ):
                    capture_stream.wait_stream(caller_stream)
                fn()
                fn()
                torch_mod.cuda.synchronize(self._device)
                graph = torch_mod.cuda.CUDAGraph()
                out: Any
                graph_kwargs: dict[str, Any] = {"capture_error_mode": "thread_local"}
                if capture_stream is not None:
                    graph_kwargs["stream"] = capture_stream
                try:
                    graph_ctx = torch_mod.cuda.graph(graph, **graph_kwargs)
                except TypeError:
                    graph_kwargs.pop("capture_error_mode", None)
                    graph_ctx = torch_mod.cuda.graph(graph, **graph_kwargs)
                with graph_ctx:
                    out = fn()
                # CUDA graph capture records kernels without executing them, so `out` holds
                # uninitialized allocator memory until the captured graph is replayed once.
                graph.replay()
                torch_mod.cuda.synchronize(self._device)
            return graph, out
        except Exception as exc:
            self._failed_keys.add(key)
            logger.warning("CUDA graph capture failed for key=%s, staying eager: %s", key, exc)
            return None


class XlsrGraphCache(_BaseCudaGraphCache):
    """CUDA graph cache for fixed-length streaming XLSR feature extraction."""

    def __init__(
        self,
        torch_mod: Any,
        device: Any,
        semantic_fn_eager: Callable[[Any], Any],
        *,
        enabled: bool,
        maxsize: int = 2,
    ) -> None:
        super().__init__(torch_mod, device, enabled=enabled, maxsize=maxsize)
        self._semantic_fn_eager = semantic_fn_eager

    def run(self, waves_16k: Any, *, stream: Any = None) -> Any:
        if not self._cuda_graph_supported():
            return self._semantic_fn_eager(waves_16k)
        key = (int(waves_16k.shape[0]), int(waves_16k.shape[1]), str(waves_16k.dtype))
        if key in self._failed_keys:
            return self._semantic_fn_eager(waves_16k)

        entry = self._entries.get(key)
        if entry is None:
            with no_inference_mode(self._torch), self._replay_stream_ctx(stream):
                in_wav = self._torch.empty_like(waves_16k)
                in_wav.copy_(waves_16k)
            captured = self._capture_with_stream(
                key,
                stream,
                lambda: self._semantic_fn_eager(in_wav),
            )
            if captured is None:
                return self._semantic_fn_eager(waves_16k)
            graph, out_hidden = captured
            entry = (graph, in_wav, out_hidden)
            self._store_entry(key, entry)
            with self._replay_stream_ctx(stream):
                return out_hidden.clone()

        self._entries.move_to_end(key)
        graph, in_wav, out_hidden = entry
        with self._replay_stream_ctx(stream):
            in_wav.copy_(waves_16k)
            graph.replay()
            return out_hidden.clone()


class CfmGraphCache(_BaseCudaGraphCache):
    """Pure CUDA graph cache capturing the full hoisted 20-step Seed-VC Euler ODE solve."""

    def __init__(
        self,
        torch_mod: Any,
        torch_f: Any,
        device: Any,
        dtype: Any,
        model: Any,
        *,
        enabled: bool,
        maxsize: int = 2,
    ) -> None:
        super().__init__(torch_mod, device, enabled=enabled, maxsize=maxsize)
        self._torch_f = torch_f
        self._dtype = dtype
        self._model = model

    def _eager_cfm(
        self,
        cat_cond: Any,
        mel2: Any,
        style2: Any,
        *,
        diffusion_steps: int,
        cfg_rate: float,
    ) -> Any:
        torch_mod = self._torch
        cfm = self._model.cfm
        with torch_mod.autocast(device_type=self._device.type, dtype=self._dtype):
            if getattr(cfm, "_metamorph_patched_cfm", False) and hasattr(cfm, "solve_euler"):
                bsz, total_t = cat_cond.size(0), cat_cond.size(1)
                with cuda_rng_guard():
                    z = torch_mod.randn([bsz, cfm.in_channels, total_t], device=cat_cond.device)
                t_span = torch_mod.linspace(0, 1, diffusion_steps + 1, device=cat_cond.device)
                vc_target = solve_euler_fast(
                    cfm,
                    z,
                    mel2,
                    cat_cond,
                    style2,
                    t_span,
                    cfg_rate,
                    torch_mod=torch_mod,
                    torch_f=self._torch_f,
                )
            else:
                x_lens = torch_mod.LongTensor([cat_cond.size(1)]).to(mel2.device)
                with cuda_rng_guard():
                    vc_target = cfm.inference(
                        cat_cond,
                        x_lens,
                        mel2,
                        style2,
                        None,
                        n_timesteps=diffusion_steps,
                        inference_cfg_rate=cfg_rate,
                    )
            return vc_target[:, :, mel2.size(-1) :]

    def run(
        self,
        cat_cond: Any,
        mel2: Any,
        style2: Any,
        *,
        diffusion_steps: int,
        cfg_rate: float,
        stream: Any = None,
    ) -> Any:
        cfm = self._model.cfm
        est = getattr(cfm, "estimator", None)
        can_graph = (
            self._cuda_graph_supported()
            and bool(getattr(cfm, "_metamorph_patched_cfm", False))
            and not getattr(est, "is_causal", False)
            and getattr(est, "final_layer_type", None) == "mlp"
            and cat_cond.size(0) == 1
        )
        if not can_graph:
            return self._eager_cfm(
                cat_cond,
                mel2,
                style2,
                diffusion_steps=diffusion_steps,
                cfg_rate=cfg_rate,
            )

        cfg_q = round(float(cfg_rate), 4)
        key = (
            int(cat_cond.size(1)),
            int(mel2.size(-1)),
            int(diffusion_steps),
            cfg_q,
            str(self._dtype),
        )
        if key in self._failed_keys:
            return self._eager_cfm(
                cat_cond,
                mel2,
                style2,
                diffusion_steps=diffusion_steps,
                cfg_rate=cfg_rate,
            )

        entry = self._entries.get(key)
        if entry is None:
            torch_mod = self._torch
            prompt_len = int(mel2.size(-1))
            total_t = int(cat_cond.size(1))
            with no_inference_mode(torch_mod), self._replay_stream_ctx(stream):
                in_mu = torch_mod.empty_like(cat_cond)
                in_prompt = torch_mod.empty_like(mel2)
                in_style = torch_mod.empty_like(style2)
                in_noise = torch_mod.empty((1, cfm.in_channels, total_t), device=self._device)
                t_span = torch_mod.linspace(0, 1, diffusion_steps + 1, device=self._device)

                in_mu.copy_(cat_cond)
                in_prompt.copy_(mel2)
                in_style.copy_(style2)
                with cuda_rng_guard():
                    in_noise.normal_()

            def _run_step_graph() -> Any:
                with torch_mod.autocast(device_type="cuda", dtype=self._dtype):
                    return solve_euler_fast(
                        cfm,
                        in_noise,
                        in_prompt,
                        in_mu,
                        in_style,
                        t_span,
                        cfg_q,
                        torch_mod=torch_mod,
                        torch_f=self._torch_f,
                    )

            captured = self._capture_with_stream(key, stream, _run_step_graph)
            if captured is None:
                return self._eager_cfm(
                    cat_cond,
                    mel2,
                    style2,
                    diffusion_steps=diffusion_steps,
                    cfg_rate=cfg_rate,
                )
            graph, out_full = captured
            entry = (graph, in_mu, in_prompt, in_style, in_noise, t_span, out_full, prompt_len)
            self._store_entry(key, entry)
            with self._replay_stream_ctx(stream):
                return out_full[:, :, prompt_len:].clone()

        self._entries.move_to_end(key)
        graph, in_mu, in_prompt, in_style, in_noise, _t_span, out_full, prompt_len = entry
        with self._replay_stream_ctx(stream):
            in_mu.copy_(cat_cond)
            in_prompt.copy_(mel2)
            in_style.copy_(style2)
            with cuda_rng_guard():
                in_noise.normal_()
            graph.replay()
            return out_full[:, :, prompt_len:].clone()


class HiftGraphCache(_BaseCudaGraphCache):
    """CUDA graph cache for fixed-shape sliced HiFT vocoder inference."""

    def __init__(
        self,
        torch_mod: Any,
        device: Any,
        vocoder_fn: Any,
        *,
        enabled: bool,
        maxsize: int = 2,
    ) -> None:
        super().__init__(torch_mod, device, enabled=enabled, maxsize=maxsize)
        self._vocoder_fn = vocoder_fn

    def run(self, mel_fp32: Any, *, stream: Any = None) -> Any:
        is_patched_hift = bool(getattr(self._vocoder_fn, "_metamorph_patched_hift", False))
        if not is_patched_hift or not self._cuda_graph_supported():
            with cuda_rng_guard():
                return self._vocoder_fn(mel_fp32).squeeze()

        key = (int(mel_fp32.shape[0]), int(mel_fp32.shape[1]), int(mel_fp32.shape[2]))
        if key in self._failed_keys:
            with cuda_rng_guard():
                return self._vocoder_fn(mel_fp32).squeeze()

        entry = self._entries.get(key)
        if entry is None:
            with no_inference_mode(self._torch), self._replay_stream_ctx(stream):
                in_mel = self._torch.empty_like(mel_fp32)
                in_mel.copy_(mel_fp32)
            captured = self._capture_with_stream(
                key,
                stream,
                functools.partial(self._vocoder_fn, in_mel),
            )
            if captured is None:
                with cuda_rng_guard():
                    return self._vocoder_fn(mel_fp32).squeeze()
            graph, out_wave = captured
            entry = (graph, in_mel, out_wave)
            self._store_entry(key, entry)
            with self._replay_stream_ctx(stream):
                return out_wave.clone().squeeze()

        self._entries.move_to_end(key)
        graph, in_mel, out_wave = entry
        with self._replay_stream_ctx(stream):
            in_mel.copy_(mel_fp32)
            with cuda_rng_guard():
                graph.replay()
            return out_wave.clone().squeeze()


class LavaSRGraphCache(_BaseCudaGraphCache):
    """CUDA graph cache for fixed-shape live LavaSR v2 16 kHz -> 48 kHz BWE inference."""

    def __init__(
        self,
        torch_mod: Any,
        device: Any,
        enhance_fn_eager: Callable[[Any], Any],
        *,
        enabled: bool,
        maxsize: int = 2,
    ) -> None:
        super().__init__(torch_mod, device, enabled=enabled, maxsize=maxsize)
        self._enhance_fn_eager = enhance_fn_eager

    def run(self, wav_16k: Any, *, stream: Any = None) -> Any:
        if not self._cuda_graph_supported():
            return self._enhance_fn_eager(wav_16k)

        key = (tuple(int(d) for d in wav_16k.shape), str(wav_16k.dtype))
        if key in self._failed_keys:
            return self._enhance_fn_eager(wav_16k)

        entry = self._entries.get(key)
        if entry is None:
            with no_inference_mode(self._torch), self._replay_stream_ctx(stream):
                in_wav = self._torch.empty_like(wav_16k)
                in_wav.copy_(wav_16k)
            captured = self._capture_with_stream(
                key,
                stream,
                functools.partial(self._enhance_fn_eager, in_wav),
            )
            if captured is None:
                return self._enhance_fn_eager(wav_16k)
            graph, out_wav = captured
            entry = (graph, in_wav, out_wav)
            self._store_entry(key, entry)
            with self._replay_stream_ctx(stream):
                return out_wav.clone()

        self._entries.move_to_end(key)
        graph, in_wav, out_wav = entry
        with self._replay_stream_ctx(stream):
            in_wav.copy_(wav_16k)
            graph.replay()
            return out_wav.clone()
