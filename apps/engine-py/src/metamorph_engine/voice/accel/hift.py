"""HiFT vocoder weight-norm folding, fused STFT/iSTFT, and CUDA backend setup."""

from __future__ import annotations

import contextlib
import logging
import math
from typing import Any

from metamorph_engine.cuda_guard import cuda_rng_guard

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
