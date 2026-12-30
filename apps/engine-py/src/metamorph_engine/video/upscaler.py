"""Pure-PyTorch SPAN 2x GPU super-resolution upscaler for JoyAI decoded frames."""

from __future__ import annotations

import importlib
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger("metamorph_engine.video.upscaler")


def compute_aspect_crop_box(
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
) -> tuple[int, int, int, int]:
    """Return `(top, left, crop_h, crop_w)` to center-crop `src` to `dst`'s aspect ratio."""
    if src_w <= 0 or src_h <= 0 or dst_w <= 0 or dst_h <= 0:
        raise ValueError("Dimensions must be positive.")

    src_aspect = src_w / src_h
    dst_aspect = dst_w / dst_h
    if abs(src_aspect - dst_aspect) < 1e-6:
        return 0, 0, src_h, src_w

    if src_aspect > dst_aspect:
        # Source is wider than target: crop width
        crop_w = max(2, min(src_w, round(src_h * dst_aspect) & ~1 or round(src_h * dst_aspect)))
        crop_h = src_h
        left = (src_w - crop_w) // 2
        top = 0
        return top, left, crop_h, crop_w

    # Source is taller than target: crop height
    crop_w = src_w
    crop_h = max(2, min(src_h, round(src_w / dst_aspect) & ~1 or round(src_w / dst_aspect)))
    left = 0
    top = (src_h - crop_h) // 2
    return top, left, crop_h, crop_w


def _build_span_model(
    torch_mod: Any,
    *,
    num_in_ch: int = 3,
    num_out_ch: int = 3,
    feature_channels: int = 48,
    upscale: int = 2,
    bias: bool = True,
    norm: bool = True,
    img_range: float = 255.0,
    rgb_mean: tuple[float, float, float] = (0.4488, 0.4371, 0.4040),
) -> Any:
    """Construct a pure-PyTorch `SPAN` module matching `hongyuanyu/SPAN` / `neosr` checkpoints."""
    nn = torch_mod.nn
    f_mod = torch_mod.nn.functional

    def _pad_1x1_to_3x3(kernel1x1: Any) -> Any:
        if kernel1x1 is None:
            return 0
        return f_mod.pad(kernel1x1, [1, 1, 1, 1])

    class Conv3XC(nn.Module):
        def __init__(
            self,
            c_in: int,
            c_out: int,
            gain1: int = 1,
            s: int = 1,
            has_bias: bool = True,
        ) -> None:
            super().__init__()
            self.weight_concat: Any = None
            self.bias_concat: Any = None
            self.stride = s
            self.has_relu = False
            self.sk = nn.Conv2d(c_in, c_out, kernel_size=1, padding=0, stride=s, bias=has_bias)
            self.conv = nn.Sequential(
                nn.Conv2d(c_in, c_in * gain1, kernel_size=1, padding=0, bias=has_bias),
                nn.Conv2d(
                    c_in * gain1, c_out * gain1, kernel_size=3, stride=s, padding=0, bias=has_bias
                ),
                nn.Conv2d(c_out * gain1, c_out, kernel_size=1, padding=0, bias=has_bias),
            )
            self.eval_conv = nn.Conv2d(
                c_in, c_out, kernel_size=3, padding=1, stride=s, bias=has_bias
            )
            self.eval_conv.weight.requires_grad = False
            if self.eval_conv.bias is not None:
                self.eval_conv.bias.requires_grad = False

        def fuse_eval_conv(self) -> None:
            """Algebraically collapse `sk + conv` into `eval_conv` for zero-overhead inference."""
            weight1 = self.conv[0].weight.data
            weight2 = self.conv[1].weight.data
            weight3 = self.conv[2].weight.data

            # Collapse 1x1 -> 3x3 -> 1x1 into a single 3x3 kernel
            w1_2d = weight1[:, :, 0, 0]
            w12 = torch_mod.einsum("nmhw,mc->nchw", weight2, w1_2d)
            w3_2d = weight3[:, :, 0, 0]
            w123 = torch_mod.einsum("on,nchw->ochw", w3_2d, w12)

            k_sk = _pad_1x1_to_3x3(self.sk.weight.data)
            fused_weight = w123 + k_sk
            self.eval_conv.weight.data.copy_(fused_weight)

            if self.eval_conv.bias is not None:
                b1 = self.conv[0].bias.data if self.conv[0].bias is not None else 0
                b2 = self.conv[1].bias.data if self.conv[1].bias is not None else 0
                b3 = self.conv[2].bias.data if self.conv[2].bias is not None else 0
                b_sk = self.sk.bias.data if self.sk.bias is not None else 0

                if isinstance(b1, int):
                    b1_vec = torch_mod.zeros(
                        weight1.shape[0], dtype=weight1.dtype, device=weight1.device
                    )
                else:
                    b1_vec = b1
                b12 = torch_mod.einsum("nmhw,m->n", weight2, b1_vec) + b2
                if isinstance(b12, int):
                    b12_vec = torch_mod.zeros(
                        weight3.shape[1], dtype=weight3.dtype, device=weight3.device
                    )
                else:
                    b12_vec = b12
                b123 = torch_mod.einsum("on,n->o", weight3[:, :, 0, 0], b12_vec) + b3
                self.eval_conv.bias.data.copy_(b123 + b_sk)

        def forward(self, x: Any) -> Any:
            return self.eval_conv(x)

    class SPAB(nn.Module):
        def __init__(
            self, in_channels: int, mid_channels: int | None = None, has_bias: bool = True
        ) -> None:
            super().__init__()
            mid = in_channels if mid_channels is None else mid_channels
            self.c1_r = Conv3XC(in_channels, mid, gain1=2, s=1, has_bias=has_bias)
            self.c2_r = Conv3XC(mid, mid, gain1=2, s=1, has_bias=has_bias)
            self.c3_r = Conv3XC(mid, in_channels, gain1=2, s=1, has_bias=has_bias)
            self.act1 = nn.SiLU(inplace=True)

        def forward(self, x: Any) -> tuple[Any, Any, Any]:
            out1 = self.c1_r(x)
            out1_act = self.act1(out1)
            out2 = self.c2_r(out1_act)
            out2_act = self.act1(out2)
            out3 = self.c3_r(out2_act)
            sim_att = torch_mod.sigmoid(out3) - 0.5
            out = (out3 + x) * sim_att
            return out, out1_act, sim_att

    class SPAN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.img_range = img_range
            self.mean = torch_mod.Tensor(rgb_mean).view(1, 3, 1, 1) if norm else None
            if not norm:
                self.register_buffer("no_norm", torch_mod.zeros(1))
            self.conv_1 = Conv3XC(num_in_ch, feature_channels, gain1=2, s=1, has_bias=bias)
            self.block_1 = SPAB(feature_channels, has_bias=bias)
            self.block_2 = SPAB(feature_channels, has_bias=bias)
            self.block_3 = SPAB(feature_channels, has_bias=bias)
            self.block_4 = SPAB(feature_channels, has_bias=bias)
            self.block_5 = SPAB(feature_channels, has_bias=bias)
            self.block_6 = SPAB(feature_channels, has_bias=bias)
            self.conv_cat = nn.Conv2d(
                feature_channels * 4, feature_channels, kernel_size=1, bias=True
            )
            self.conv_2 = Conv3XC(feature_channels, feature_channels, gain1=2, s=1, has_bias=bias)
            self.upsampler = nn.Sequential(
                nn.Conv2d(feature_channels, num_out_ch * (upscale**2), kernel_size=3, padding=1),
                nn.PixelShuffle(upscale),
            )

        def fuse_all(self) -> None:
            for mod in self.modules():
                if isinstance(mod, Conv3XC):
                    mod.fuse_eval_conv()

        def forward(self, x: Any) -> Any:
            if self.mean is not None:
                mean = self.mean
                if mean.device != x.device or mean.dtype != x.dtype:
                    mean = mean.to(device=x.device, dtype=x.dtype)
                x = (x - mean) * self.img_range
            out_feature = self.conv_1(x)
            out_b1, _, _ = self.block_1(out_feature)
            out_b2, _, _ = self.block_2(out_b1)
            out_b3, _, _ = self.block_3(out_b2)
            out_b4, _, _ = self.block_4(out_b3)
            out_b5, _, _ = self.block_5(out_b4)
            out_b6, out_b5_2, _ = self.block_6(out_b5)
            out_b6 = self.conv_2(out_b6)
            out = self.conv_cat(torch_mod.cat([out_feature, out_b6, out_b1, out_b5_2], dim=1))
            return self.upsampler(out)

    return SPAN()


def _unwrap_state_dict(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        for key in ("params_ema", "params", "state_dict", "model"):
            if key in raw and isinstance(raw[key], dict):
                raw = raw[key]
                break
    return {(k.removeprefix("module.") if isinstance(k, str) else k): v for k, v in raw.items()}


def _cuda_native_bf16_supported(torch_mod: Any) -> bool:
    """Return True only when the CUDA device natively supports BF16 (never emulated BF16)."""
    bf16_ok = getattr(torch_mod.cuda, "is_bf16_supported", None)
    if not callable(bf16_ok):
        return False
    try:
        return bool(bf16_ok(including_emulation=False))
    except TypeError:
        get_cap = getattr(torch_mod.cuda, "get_device_capability", None)
        if callable(get_cap):
            try:
                major, _ = get_cap()
                if int(major) < 8:
                    return False
            except Exception:
                pass
        return bool(bf16_ok())


class _PreSrChunkSeamSmoother:
    """Motion-gated GPU temporal denoiser on raw xVAE frames (stronger on chunk seams).

    Reduces JoyAI 8-frame chunk-boundary jumps without ghosting moving regions by
    adapting blend weight from spatial luma difference.
    """

    def __init__(
        self,
        torch_mod: Any,
        *,
        seam_alpha: float = 0.65,
        inner_alpha: float = 0.85,
        motion_thresh: float = 0.04,
    ) -> None:
        self._torch = torch_mod
        self._f = torch_mod.nn.functional
        self.seam_alpha = float(seam_alpha)
        self.inner_alpha = float(inner_alpha)
        self.motion_thresh = float(motion_thresh)
        self._prev: Any | None = None

    def reset(self) -> None:
        self._prev = None

    def process(self, raw_chunk: Any, *, is_chunk_start: bool = False) -> Any:
        t_frames = int(raw_chunk.shape[0])
        if t_frames == 0:
            return raw_chunk
        out_frames: list[Any] = []
        for idx in range(t_frames):
            cur = raw_chunk[idx : idx + 1].float()
            if self._prev is None or tuple(self._prev.shape) != tuple(cur.shape):
                out = cur
            else:
                base_alpha = self.seam_alpha if (is_chunk_start and idx == 0) else self.inner_alpha
                diff = (cur - self._prev).abs().mean(dim=1, keepdim=True)
                diff = self._f.avg_pool2d(
                    self._f.pad(diff, (1, 1, 1, 1), mode="replicate"), 3, stride=1
                )
                motion = (diff / self.motion_thresh).clamp_(0.0, 1.0)
                alpha = base_alpha + (1.0 - base_alpha) * motion
                out = self._prev * (1.0 - alpha) + cur * alpha
            self._prev = out
            out_frames.append(out)
        merged = out_frames[0] if len(out_frames) == 1 else self._torch.cat(out_frames, dim=0)
        return merged.clamp_(0.0, 1.0).to(dtype=raw_chunk.dtype)


class _TemporalDetailStabilizer:
    """Motion-adaptive GPU temporal EMA on the 2x SR high-frequency residual.

    Stabilizes per-frame neural SR texture on static backgrounds/skin while letting
    moving edges (hands, lips, eyes) pass through at full responsiveness (zero ghosting).
    """

    def __init__(
        self,
        torch_mod: Any,
        *,
        detail_strength: float = 0.80,
        static_alpha: float = 0.35,
        motion_thresh: float = 0.045,
        max_overshoot: float = 0.16,
    ) -> None:
        self._torch = torch_mod
        self._f = torch_mod.nn.functional
        self.detail_strength = float(detail_strength)
        self.static_alpha = float(static_alpha)
        self.motion_thresh = float(motion_thresh)
        self.max_overshoot = float(max_overshoot)
        self._prev_base_small: Any | None = None
        self._prev_detail: Any | None = None

    def reset(self) -> None:
        self._prev_base_small = None
        self._prev_detail = None

    def process(self, sr_chunk: Any, base_chunk: Any) -> Any:
        t_frames, _, h, w = sr_chunk.shape
        if t_frames == 0:
            return sr_chunk
        out_frames: list[Any] = []
        for idx in range(t_frames):
            sr = sr_chunk[idx : idx + 1].float()
            base = base_chunk[idx : idx + 1].float()
            detail = (sr - base).clamp_(-self.max_overshoot, self.max_overshoot)

            # Fast 1/4-res BT.709 luma motion detector
            base_y = 0.2126 * base[:, 0:1] + 0.7152 * base[:, 1:2] + 0.0722 * base[:, 2:3]
            small_y = self._f.avg_pool2d(base_y, kernel_size=4, stride=4)

            if (
                self._prev_base_small is None
                or self._prev_detail is None
                or tuple(self._prev_detail.shape) != tuple(detail.shape)
                or tuple(self._prev_base_small.shape) != tuple(small_y.shape)
            ):
                smooth_detail = detail
            else:
                diff = (small_y - self._prev_base_small).abs()
                diff = self._f.avg_pool2d(
                    self._f.pad(diff, (1, 1, 1, 1), mode="replicate"), 3, stride=1
                )
                motion = (diff / self.motion_thresh).clamp_(0.0, 1.0)
                motion_full = self._f.interpolate(
                    motion, size=(h, w), mode="bilinear", align_corners=False
                )
                alpha = self.static_alpha + (1.0 - self.static_alpha) * motion_full
                smooth_detail = self._prev_detail * (1.0 - alpha) + detail * alpha

            self._prev_base_small = small_y
            self._prev_detail = smooth_detail
            out = (base + self.detail_strength * smooth_detail).clamp_(0.0, 1.0)
            out_frames.append(out)
        merged = out_frames[0] if len(out_frames) == 1 else self._torch.cat(out_frames, dim=0)
        return merged.to(dtype=sr_chunk.dtype)


class SpanVideoUpscaler:
    """Fast FP16/BF16 NHWC GPU 2x SPAN upscaler with optional temporal stabilization."""

    def __init__(
        self,
        *,
        model_path: str | Path,
        target_width: int,
        target_height: int,
        device: str = "cuda",
        temporal_stabilize: bool = False,
        seam_smooth: bool = False,
    ) -> None:
        self.model_path = Path(model_path)
        self.target_width = int(target_width)
        self.target_height = int(target_height)
        self._temporal_stabilize = bool(temporal_stabilize)
        self._seam_smooth = bool(seam_smooth)
        self._use_channels_last = False
        try:
            self._torch: Any = importlib.import_module("torch")
        except ModuleNotFoundError:
            self._torch = None
            self._f: Any = None
            self._device: Any = None
            self._dtype: Any = None
            self._model: Any | None = None
            self._seam_smoother: _PreSrChunkSeamSmoother | None = None
            self._detail_stabilizer: _TemporalDetailStabilizer | None = None
            return
        self._f = self._torch.nn.functional
        self._device = self._torch.device(device)
        if self._device.type == "cuda" and self._torch.cuda.is_available():
            self._dtype = (
                self._torch.bfloat16
                if _cuda_native_bf16_supported(self._torch)
                else self._torch.float16
            )
        else:
            self._dtype = self._torch.float32
        self._model = self._load_model()
        self._seam_smoother = _PreSrChunkSeamSmoother(self._torch) if self._seam_smooth else None
        self._detail_stabilizer = (
            _TemporalDetailStabilizer(self._torch) if self._temporal_stabilize else None
        )

    def reset_temporal_state(self) -> None:
        """Clear cross-frame temporal buffers when starting or hot-swapping a video session."""
        if self._seam_smoother is not None:
            self._seam_smoother.reset()
        if self._detail_stabilizer is not None:
            self._detail_stabilizer.reset()

    @property
    def dtype(self) -> Any:
        """Return the native compute dtype used by the upscaler model."""
        return self._dtype

    def _calibrate_norm_mode(
        self, model: Any, *, default_norm: bool
    ) -> tuple[bool, float, float, float]:
        """Pick `(norm, img_range)` via a dark/bright identity probe so checkpoints never invert."""
        default_mean = (
            self._torch.Tensor((0.4488, 0.4371, 0.4040))
            .view(1, 3, 1, 1)
            .to(device=self._device, dtype=self._dtype)
        )
        candidates: list[tuple[bool, float]] = (
            [(True, 255.0), (False, 1.0), (True, 1.0)]
            if default_norm
            else [(False, 1.0), (True, 255.0), (True, 1.0)]
        )
        dark_in = self._torch.full((1, 3, 16, 16), 0.1, device=self._device, dtype=self._dtype)
        bright_in = self._torch.full((1, 3, 16, 16), 0.9, device=self._device, dtype=self._dtype)

        best: tuple[float, bool, float, float, float] | None = None
        with self._torch.no_grad():
            for cand_norm, cand_range in candidates:
                model.mean = default_mean if cand_norm else None
                model.img_range = cand_range
                dark_out = model(dark_in).float()
                bright_out = model(bright_in).float()
                if not (
                    bool(self._torch.isfinite(dark_out).all())
                    and bool(self._torch.isfinite(bright_out).all())
                ):
                    continue
                d_mean = float(dark_out.mean().item())
                b_mean = float(bright_out.mean().item())
                err = abs(d_mean - 0.1) + abs(b_mean - 0.9)
                if best is None or err < best[0]:
                    best = (err, cand_norm, cand_range, d_mean, b_mean)

        if best is None:
            model.mean = default_mean if default_norm else None
            model.img_range = 255.0
            return default_norm, 255.0, float("nan"), float("nan")

        _, chosen_norm, chosen_range, d_mean, b_mean = best
        model.mean = default_mean if chosen_norm else None
        model.img_range = chosen_range
        return chosen_norm, chosen_range, d_mean, b_mean

    def _load_model(self) -> Any | None:
        if not self.model_path.is_file():
            logger.warning(
                "SPAN upscaler checkpoint not found at %s; falling back to GPU bicubic resize.",
                self.model_path,
            )
            return None

        if self.model_path.suffix.lower() == ".safetensors":
            safetensors_torch = importlib.import_module("safetensors.torch")
            raw = safetensors_torch.load_file(str(self.model_path), device="cpu")
        else:
            raw = self._torch.load(str(self.model_path), map_location="cpu", weights_only=True)
        sd = _unwrap_state_dict(raw)

        conv_cat_w = sd.get("conv_cat.weight")
        feature_channels = int(conv_cat_w.shape[0]) if conv_cat_w is not None else 48
        up_w = sd.get("upsampler.0.weight")
        upscale = round((up_w.shape[0] // 3) ** 0.5) if up_w is not None else 2
        norm = "no_norm" not in sd
        has_trainable_branches = "conv_1.sk.weight" in sd and "conv_1.conv.0.weight" in sd
        has_eval_conv = "conv_1.eval_conv.weight" in sd

        model = _build_span_model(
            self._torch,
            feature_channels=feature_channels,
            upscale=upscale,
            norm=norm,
        )
        model.load_state_dict(sd, strict=False)
        if has_trainable_branches or not has_eval_conv:
            model.fuse_all()

        channels_last = getattr(self._torch, "channels_last", None)
        if self._device.type == "cuda" and channels_last is not None:
            try:
                model = model.to(
                    device=self._device, dtype=self._dtype, memory_format=channels_last
                ).eval()
                self._use_channels_last = True
            except TypeError:
                model = model.to(device=self._device, dtype=self._dtype).eval()
                self._use_channels_last = False
        else:
            model = model.to(device=self._device, dtype=self._dtype).eval()
            self._use_channels_last = False

        chosen_norm, chosen_range, d_mean, b_mean = self._calibrate_norm_mode(
            model, default_norm=norm
        )
        if not (d_mean < b_mean and abs(d_mean - 0.1) + abs(b_mean - 0.9) < 0.35):
            logger.warning(
                "SPAN upscaler failed identity probe (dark=%.3f, bright=%.3f); "
                "falling back to GPU bicubic resize.",
                d_mean,
                b_mean,
            )
            return None

        # Warmup once on a tiny tensor so first live chunk avoids kernel-init jitter
        with self._torch.no_grad():
            dummy = self._torch.zeros((1, 3, 64, 64), device=self._device, dtype=self._dtype)
            if self._use_channels_last and channels_last is not None:
                try:
                    dummy = dummy.to(memory_format=channels_last)
                except TypeError:
                    self._use_channels_last = False
            _ = model(dummy)

        logger.info(
            "Loaded SPAN %dx upscaler (ch=%d, norm=%s, img_range=%.1f, probe=%.2f/%.2f, "
            "dtype=%s, nhwc=%s, target=%dx%d) from %s",
            upscale,
            feature_channels,
            chosen_norm,
            chosen_range,
            d_mean,
            b_mean,
            self._dtype,
            self._use_channels_last,
            self.target_width,
            self.target_height,
            self.model_path,
        )
        return model

    def _bicubic_target(self, rgb_01: Any, target_w: int, target_h: int) -> Any:
        _, _, src_h, src_w = rgb_01.shape
        top, left, crop_h, crop_w = compute_aspect_crop_box(src_w, src_h, target_w, target_h)
        cropped = (
            rgb_01[:, :, top : top + crop_h, left : left + crop_w]
            if (top != 0 or left != 0 or crop_h != src_h or crop_w != src_w)
            else rgb_01
        )
        if crop_h == target_h and crop_w == target_w:
            return cropped
        return self._f.interpolate(
            cropped.float(),
            size=(target_h, target_w),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        ).clamp_(0.0, 1.0)

    def upscale(self, rgb_01: Any, *, is_chunk_start: bool = False) -> Any:
        """Upscale `(T, 3, H, W)` float tensor in `[0, 1]` to `(T, 3, target_h, target_w)`."""
        _, _, src_h, src_w = rgb_01.shape
        if src_h > src_w:
            target_w = min(self.target_width, self.target_height)
            target_h = max(self.target_width, self.target_height)
        else:
            target_w = max(self.target_width, self.target_height)
            target_h = min(self.target_width, self.target_height)

        if src_h >= target_h and src_w >= target_w:
            return rgb_01

        with self._torch.no_grad():
            x_in = rgb_01
            if x_in.device != self._device:
                x_in = x_in.to(device=self._device)
            if self._seam_smoother is not None:
                x_in = self._seam_smoother.process(x_in, is_chunk_start=is_chunk_start)

            x = x_in
            channels_last = (
                getattr(self._torch, "channels_last", None) if self._use_channels_last else None
            )
            if self._model is not None and channels_last is not None:
                try:
                    x = x.to(device=self._device, dtype=self._dtype, memory_format=channels_last)
                except TypeError:
                    if x.device != self._device or x.dtype != self._dtype:
                        x = x.to(device=self._device, dtype=self._dtype)
            elif x.device != self._device or x.dtype != self._dtype:
                x = x.to(device=self._device, dtype=self._dtype)

            sr = self._model(x).clamp_(0.0, 1.0) if self._model is not None else x

            _, _, sr_h, sr_w = sr.shape
            top, left, crop_h, crop_w = compute_aspect_crop_box(sr_w, sr_h, target_w, target_h)
            if top != 0 or left != 0 or crop_h != sr_h or crop_w != sr_w:
                sr = sr[:, :, top : top + crop_h, left : left + crop_w]

            if crop_h == target_h and crop_w == target_w:
                out = sr
            elif crop_h >= target_h and crop_w >= target_w:
                out = self._f.interpolate(
                    sr,
                    size=(target_h, target_w),
                    mode="area",
                ).clamp_(0.0, 1.0)
            else:
                out = self._f.interpolate(
                    sr.float(),
                    size=(target_h, target_w),
                    mode="bicubic",
                    align_corners=False,
                    antialias=True,
                ).clamp_(0.0, 1.0)

            if self._model is not None and self._detail_stabilizer is not None:
                base = self._bicubic_target(x_in, target_w, target_h)
                out = self._detail_stabilizer.process(out, base)

            if out.dtype != rgb_01.dtype:
                out = out.to(dtype=rgb_01.dtype)
            return out
