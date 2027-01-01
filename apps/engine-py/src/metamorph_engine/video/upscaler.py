"""Zero-SPAN GPU bicubic + FidelityFX CAS + Pyramid-LK temporal post-processor."""

from __future__ import annotations

import importlib
import logging
from typing import Any

logger = logging.getLogger("metamorph_engine.video.upscaler")

_MAX_GRID_CACHE_ENTRIES = 16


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


def _rgb_to_y(rgb: Any) -> Any:
    """Compute ITU-R BT.709 luma from `(B, 3, H, W)` float RGB in `[0, 1]`."""
    return 0.2126 * rgb[:, 0:1] + 0.7152 * rgb[:, 1:2] + 0.0722 * rgb[:, 2:3]


def _cas_sharpen(torch_mod: Any, f_mod: Any, x: Any, strength: float) -> Any:
    """AMD FidelityFX Contrast-Adaptive Sharpening (5-tap cross, zero haloing)."""
    if strength <= 0.0:
        return x
    pad = f_mod.pad(x, (1, 1, 1, 1), mode="replicate")
    n = pad[:, :, :-2, 1:-1]
    s = pad[:, :, 2:, 1:-1]
    w = pad[:, :, 1:-1, :-2]
    e = pad[:, :, 1:-1, 2:]
    mn = torch_mod.minimum(torch_mod.minimum(torch_mod.minimum(n, s), torch_mod.minimum(w, e)), x)
    mx = torch_mod.maximum(torch_mod.maximum(torch_mod.maximum(n, s), torch_mod.maximum(w, e)), x)
    amp = (torch_mod.minimum(mn, 1.0 - mx) / (mx + 1e-5)).clamp(0.0, 1.0).sqrt()
    w_tap = -amp * (0.125 + 0.075 * strength) * strength
    return ((x + w_tap * (n + s + w + e)) / (1.0 + 4.0 * w_tap)).clamp(0.0, 1.0)


class _PyrLKTemporalStabilizer:
    """Motion-compensated GPU Pyramid Lucas-Kanade stabilizer with TAA clamping.

    Estimates dense optical flow on BT.709 luma using a coarse-to-fine 3-level
    Gaussian pyramid, warps the previous stabilized output with bilinear grid
    sampling, gates disocclusions via photometric luma error + OOB mask, and
    clamps the warped history to the current 3x3 spatial neighborhood (TAA) to
    suppress JoyAI 8-frame chunk seams and shimmer with zero motion ghosting.
    """

    def __init__(
        self,
        torch_mod: Any,
        *,
        device: Any,
        seam_blend: float = 0.45,
        inner_alpha: float = 0.72,
        occlusion_thresh: float = 0.030,
        taa_margin: float = 0.015,
        levels: int = 3,
        iters: int = 3,
        win: int = 7,
        max_flow_edge: int = 420,
        temporal_stabilize: bool = True,
        seam_smooth: bool = True,
    ) -> None:
        self._torch = torch_mod
        self._f = torch_mod.nn.functional
        self._device = device
        self.seam_blend = float(seam_blend)
        self.inner_alpha = float(inner_alpha)
        self.occlusion_thresh = float(occlusion_thresh)
        self.taa_margin = float(taa_margin)
        self.levels = max(1, int(levels))
        self.iters = max(1, int(iters))
        self.win = max(3, int(win) | 1)
        self.max_flow_edge = max(64, int(max_flow_edge))
        self.temporal_stabilize = bool(temporal_stabilize)
        self.seam_smooth = bool(seam_smooth)

        self._grid_cache: dict[tuple[int, int], tuple[Any, Any]] = {}
        self._gauss_kernel: Any | None = None
        self._prev_low: Any | None = None
        self._prev_out: Any | None = None

    def reset(self) -> None:
        self._prev_low = None
        self._prev_out = None

    def _get_gauss_kernel(self) -> Any:
        if self._gauss_kernel is None:
            k = self._torch.tensor(
                [[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]],
                device=self._device,
                dtype=self._torch.float32,
            )
            self._gauss_kernel = k.view(1, 1, 3, 3) / 16.0
        return self._gauss_kernel

    def _get_base_grid(self, h: int, w: int) -> tuple[Any, Any]:
        key = (h, w)
        cached = self._grid_cache.get(key)
        if cached is not None:
            return cached
        if len(self._grid_cache) >= _MAX_GRID_CACHE_ENTRIES:
            self._grid_cache.clear()
        yy, xx = self._torch.meshgrid(
            self._torch.arange(h, device=self._device, dtype=self._torch.float32),
            self._torch.arange(w, device=self._device, dtype=self._torch.float32),
            indexing="ij",
        )
        pair = (xx.unsqueeze(0), yy.unsqueeze(0))
        self._grid_cache[key] = pair
        return pair

    def _warp_oob(self, x: Any, flow: Any) -> tuple[Any, Any]:
        _, _, h, w = x.shape
        xx, yy = self._get_base_grid(int(h), int(w))
        nx = xx + flow[:, 0]
        ny = yy + flow[:, 1]
        oob = (
            ((nx < 0.0) | (nx > float(w - 1)) | (ny < 0.0) | (ny > float(h - 1)))
            .unsqueeze(1)
            .float()
        )
        gx = (nx / float(max(int(w) - 1, 1))) * 2.0 - 1.0
        gy = (ny / float(max(int(h) - 1, 1))) * 2.0 - 1.0
        grid = self._torch.stack([gx, gy], dim=-1)
        warped = self._f.grid_sample(
            x.float(),
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        return warped, oob

    def _estimate_flow(self, cur_y: Any, prev_y: Any) -> Any:
        k = self._get_gauss_kernel()
        pc = [self._f.conv2d(self._f.pad(cur_y, (1, 1, 1, 1), mode="replicate"), k)]
        pp = [self._f.conv2d(self._f.pad(prev_y, (1, 1, 1, 1), mode="replicate"), k)]
        for _ in range(self.levels - 1):
            prev_h, prev_w = int(pc[-1].shape[2]), int(pc[-1].shape[3])
            if min(prev_h, prev_w) < 8:
                break
            pc.append(self._f.avg_pool2d(pc[-1], 2, 2))
            pp.append(self._f.avg_pool2d(pp[-1], 2, 2))

        fl: Any | None = None
        for lvl in range(len(pc) - 1, -1, -1):
            ic, ip = pc[lvl], pp[lvl]
            b, _, h, w = ic.shape
            h_int, w_int = int(h), int(w)
            if fl is None:
                fl = self._torch.zeros(
                    (int(b), 2, h_int, w_int),
                    device=self._device,
                    dtype=self._torch.float32,
                )
            else:
                fl = (
                    self._f.interpolate(
                        fl,
                        size=(h_int, w_int),
                        mode="bilinear",
                        align_corners=False,
                    )
                    * 2.0
                )

            min_dim = min(h_int, w_int)
            eff_win = min(self.win, min_dim if (min_dim % 2 == 1) else max(1, min_dim - 1))
            pad = eff_win // 2

            for _ in range(self.iters):
                ipw, _ = self._warp_oob(ip, fl)
                ix = 0.5 * (
                    self._f.pad(ipw, (0, 1, 0, 0), mode="replicate")[:, :, :, 1:]
                    - self._f.pad(ipw, (1, 0, 0, 0), mode="replicate")[:, :, :, :-1]
                )
                iy = 0.5 * (
                    self._f.pad(ipw, (0, 0, 0, 1), mode="replicate")[:, :, 1:, :]
                    - self._f.pad(ipw, (0, 0, 1, 0), mode="replicate")[:, :, :-1, :]
                )
                it = ipw - ic
                sxx = self._f.avg_pool2d(ix * ix, eff_win, 1, pad)
                syy = self._f.avg_pool2d(iy * iy, eff_win, 1, pad)
                sxy = self._f.avg_pool2d(ix * iy, eff_win, 1, pad)
                sxt = self._f.avg_pool2d(ix * it, eff_win, 1, pad)
                syt = self._f.avg_pool2d(iy * it, eff_win, 1, pad)
                a = sxx + 2e-4
                d = syy + 2e-4
                det = a * d - sxy * sxy + 1e-8
                du = -(d * sxt - sxy * syt) / det
                dv = -(-sxy * sxt + a * syt) / det
                fl = fl + self._torch.cat([du, dv], dim=1).clamp(-4.0, 4.0)

            fl = self._f.avg_pool2d(
                self._f.pad(fl, (1, 1, 1, 1), mode="replicate"),
                3,
                1,
            )

        assert fl is not None
        return fl

    def _compute_flow_size(self, in_h: int, in_w: int) -> tuple[int, int]:
        long_edge = max(in_h, in_w)
        if long_edge <= 128:
            return in_h, in_w
        sc = min(0.5, float(self.max_flow_edge) / float(long_edge))
        fh = max(64, min(in_h, (int(in_h * sc) // 8) * 8))
        fw = max(64, min(in_w, (int(in_w * sc) // 8) * 8))
        return fh, fw

    def process(self, raw_cropped: Any, cur_target: Any, *, is_chunk_start: bool = False) -> Any:
        t_frames, _, target_h, target_w = cur_target.shape
        t_int, th_int, tw_int = int(t_frames), int(target_h), int(target_w)
        if t_int == 0:
            return cur_target
        if not self.temporal_stabilize and not self.seam_smooth:
            self.reset()
            return cur_target

        if self._prev_low is not None and (
            tuple(self._prev_low.shape[1:]) != tuple(raw_cropped.shape[1:])
            or self._prev_out is None
            or tuple(self._prev_out.shape[1:]) != tuple(cur_target.shape[1:])
        ):
            self.reset()

        in_h, in_w = int(raw_cropped.shape[2]), int(raw_cropped.shape[3])
        fh, fw = self._compute_flow_size(in_h, in_w)

        fl_all: Any | None
        if self._prev_low is None:
            if t_int > 1:
                resized = (
                    self._f.interpolate(
                        raw_cropped,
                        size=(fh, fw),
                        mode="bilinear",
                        align_corners=False,
                    )
                    if (fh != in_h or fw != in_w)
                    else raw_cropped
                )
                y_seq = _rgb_to_y(resized)
                fl_rest = self._estimate_flow(y_seq[1:], y_seq[:-1])
                if (fh, fw) != (th_int, tw_int):
                    fl_rest = self._f.interpolate(
                        fl_rest,
                        size=(th_int, tw_int),
                        mode="bilinear",
                        align_corners=False,
                    )
                scale = self._torch.tensor(
                    [float(tw_int) / float(fw), float(th_int) / float(fh)],
                    device=self._device,
                    dtype=self._torch.float32,
                ).view(1, 2, 1, 1)
                fl_rest = fl_rest * scale
                zero_fl = self._torch.zeros(
                    (1, 2, th_int, tw_int),
                    device=self._device,
                    dtype=self._torch.float32,
                )
                fl_all = self._torch.cat([zero_fl, fl_rest], dim=0)
            else:
                fl_all = None
        else:
            seq = self._torch.cat([self._prev_low, raw_cropped], dim=0)
            resized = (
                self._f.interpolate(
                    seq,
                    size=(fh, fw),
                    mode="bilinear",
                    align_corners=False,
                )
                if (fh != in_h or fw != in_w)
                else seq
            )
            y_seq = _rgb_to_y(resized)
            fl_all = self._estimate_flow(y_seq[1:], y_seq[:-1])
            if (fh, fw) != (th_int, tw_int):
                fl_all = self._f.interpolate(
                    fl_all,
                    size=(th_int, tw_int),
                    mode="bilinear",
                    align_corners=False,
                )
            scale = self._torch.tensor(
                [float(tw_int) / float(fw), float(th_int) / float(fh)],
                device=self._device,
                dtype=self._torch.float32,
            ).view(1, 2, 1, 1)
            fl_all = fl_all * scale

        eff_inner_alpha = self.inner_alpha if self.temporal_stabilize else 1.0
        eff_seam_alpha = (1.0 - self.seam_blend) if self.seam_smooth else eff_inner_alpha

        out_frames: list[Any] = []
        for idx in range(t_int):
            cf = cur_target[idx : idx + 1]
            base_a = eff_seam_alpha if (is_chunk_start and idx == 0) else eff_inner_alpha
            if self._prev_out is None or fl_all is None or base_a >= 1.0:
                o = cf
            else:
                fl_i = fl_all[idx : idx + 1]
                wp, oob = self._warp_oob(self._prev_out, fl_i)
                werr = self._f.avg_pool2d(
                    self._f.pad(
                        (_rgb_to_y(cf) - _rgb_to_y(wp)).abs(),
                        (1, 1, 1, 1),
                        mode="replicate",
                    ),
                    3,
                    1,
                )
                occ = self._torch.maximum((werr / self.occlusion_thresh).clamp(0.0, 1.0), oob)
                pd = self._f.pad(cf, (1, 1, 1, 1), mode="replicate")
                lo = -self._f.max_pool2d(-pd, 3, 1) - self.taa_margin
                hi = self._f.max_pool2d(pd, 3, 1) + self.taa_margin
                wp = self._torch.clamp(wp, lo, hi)
                alpha = base_a + (1.0 - base_a) * occ
                o = wp * (1.0 - alpha) + cf * alpha
            self._prev_out = o.detach() if hasattr(o, "detach") else o
            out_frames.append(o)

        last_low = raw_cropped[-1:]
        self._prev_low = last_low.detach() if hasattr(last_low, "detach") else last_low
        return out_frames[0] if len(out_frames) == 1 else self._torch.cat(out_frames, dim=0)


class TemporalVideoPostProcessor:
    """Unified Zero-SPAN GPU post-processor applied identically at every resolution.

    Pipeline per chunk (in float32 for zero BF16 banding):
      1. Aspect-ratio center crop + antialiased bicubic resize to target dimensions
      2. AMD FidelityFX Contrast-Adaptive Sharpening (CAS, zero halo/oil-paint artifacts)
      3. Motion-compensated GPU Pyramid-LK temporal stabilization with TAA 3x3 clamping
      4. Subtle monochrome luma micro-grain to break up xVAE/H.264 banding
    """

    def __init__(
        self,
        *,
        target_width: int,
        target_height: int,
        device: str = "cuda",
        temporal_stabilize: bool = True,
        seam_smooth: bool = True,
        cas_strength: float = 0.55,
        seam_blend: float = 0.45,
        inner_alpha: float = 0.72,
        grain_sigma: float = 0.6,
        grain_seed: int = 2025,
    ) -> None:
        self.target_width = int(target_width)
        self.target_height = int(target_height)
        self.cas_strength = max(0.0, min(1.0, float(cas_strength)))
        self.seam_blend = max(0.0, min(1.0, float(seam_blend)))
        self.inner_alpha = max(0.0, min(1.0, float(inner_alpha)))
        self.grain_sigma = max(0.0, float(grain_sigma))
        self._grain_seed = int(grain_seed)
        self._temporal_stabilize = bool(temporal_stabilize)
        self._seam_smooth = bool(seam_smooth)

        try:
            self._torch: Any = importlib.import_module("torch")
        except ModuleNotFoundError:
            self._torch = None
            self._f: Any = None
            self._device: Any = None
            self._dtype: Any = None
            self._stabilizer: _PyrLKTemporalStabilizer | None = None
            self._grain_gen: Any | None = None
            return

        self._f = self._torch.nn.functional
        self._device = self._torch.device(device)
        if self._device.type == "cuda" and not self._torch.cuda.is_available():
            self._device = self._torch.device("cpu")
        self._dtype = self._torch.float32
        self._stabilizer = (
            _PyrLKTemporalStabilizer(
                self._torch,
                device=self._device,
                seam_blend=self.seam_blend,
                inner_alpha=self.inner_alpha,
                temporal_stabilize=self._temporal_stabilize,
                seam_smooth=self._seam_smooth,
            )
            if (self._temporal_stabilize or self._seam_smooth)
            else None
        )
        self._grain_gen: Any | None = None
        self._reset_grain_generator()

        logger.info(
            "Initialized Zero-SPAN CAS+PyrLK video post-processor "
            "(target=%dx%d, cas=%.2f, temporal=%s, seam=%s, seam_blend=%.2f, "
            "inner_alpha=%.2f, grain=%.2f, device=%s)",
            self.target_width,
            self.target_height,
            self.cas_strength,
            self._temporal_stabilize,
            self._seam_smooth,
            self.seam_blend,
            self.inner_alpha,
            self.grain_sigma,
            self._device,
        )

    def _reset_grain_generator(self) -> None:
        if self._torch is None or self.grain_sigma <= 0.0:
            self._grain_gen = None
            return
        gen_cls = getattr(self._torch, "Generator", None)
        if callable(gen_cls):
            try:
                gen = gen_cls(device=self._device)
                gen.manual_seed(self._grain_seed)
                self._grain_gen = gen
                return
            except Exception:
                pass
        self._grain_gen = None

    def reset_temporal_state(self) -> None:
        """Clear cross-frame temporal buffers when starting or hot-swapping a video session."""
        if self._stabilizer is not None:
            self._stabilizer.reset()
        self._reset_grain_generator()

    @property
    def dtype(self) -> Any:
        """Return float32 compute dtype so post-processing & BT.709 YUV avoid BF16 banding."""
        return self._dtype

    def upscale(self, rgb_01: Any, *, is_chunk_start: bool = False) -> Any:
        """Post-process `(T, 3, H, W)` float tensor in `[0, 1]` to `(T, 3, target_h, target_w)`."""
        if self._torch is None:
            return rgb_01

        _, _, src_h, src_w = rgb_01.shape
        src_h_int, src_w_int = int(src_h), int(src_w)
        if src_h_int > src_w_int:
            target_w = min(self.target_width, self.target_height)
            target_h = max(self.target_width, self.target_height)
        else:
            target_w = max(self.target_width, self.target_height)
            target_h = min(self.target_width, self.target_height)

        with self._torch.no_grad():
            x = rgb_01
            if x.device != self._device or x.dtype != self._dtype:
                x = x.to(device=self._device, dtype=self._dtype)

            top, left, crop_h, crop_w = compute_aspect_crop_box(
                src_w_int, src_h_int, target_w, target_h
            )
            raw_c = (
                x[:, :, top : top + crop_h, left : left + crop_w]
                if (top != 0 or left != 0 or crop_h != src_h_int or crop_w != src_w_int)
                else x
            )

            if crop_h == target_h and crop_w == target_w:
                cur_t = raw_c
            else:
                cur_t = self._f.interpolate(
                    raw_c,
                    size=(target_h, target_w),
                    mode="bicubic",
                    align_corners=False,
                    antialias=True,
                ).clamp(0.0, 1.0)

            if self.cas_strength > 0.0:
                cur_t = _cas_sharpen(self._torch, self._f, cur_t, self.cas_strength)

            if self._stabilizer is not None:
                out = self._stabilizer.process(raw_c, cur_t, is_chunk_start=is_chunk_start)
            else:
                out = cur_t

            if self.grain_sigma > 0.0:
                t_frames = int(out.shape[0])
                randn_kwargs: dict[str, Any] = {
                    "device": self._device,
                    "dtype": self._dtype,
                }
                if self._grain_gen is not None:
                    randn_kwargs["generator"] = self._grain_gen
                noise = self._torch.randn((t_frames, 1, target_h, target_w), **randn_kwargs) * (
                    self.grain_sigma / 255.0
                )
                out = (out + noise).clamp(0.0, 1.0)

            if out.dtype != rgb_01.dtype:
                out = out.to(dtype=rgb_01.dtype)
            return out
