"""Unit and regression tests for the Zero-SPAN CAS + GPU Pyramid-LK temporal post-processor."""

from __future__ import annotations

import builtins
import sys
import types
from typing import Any, Literal

import numpy as np
import pytest
from metamorph_engine.video.upscaler import (
    TemporalVideoPostProcessor,
    _cas_sharpen,
    _PyrLKTemporalStabilizer,
)


class _FakeDevice:
    def __init__(self, spec: str | _FakeDevice = "cpu") -> None:
        self.type = spec.type if isinstance(spec, _FakeDevice) else str(spec).split(":")[0]

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _FakeDevice) and self.type == other.type

    def __repr__(self) -> str:
        return f"device(type='{self.type}')"


class _FakeTensor:
    def __init__(
        self,
        data: Any,
        *,
        dtype: str = "float32",
        device: str | _FakeDevice = "cpu",
    ) -> None:
        arr = np.array(data, copy=True)
        if arr.dtype != np.bool_:
            arr = arr.astype(np.float32, copy=False)
        self._arr = arr
        self.dtype = dtype
        self.device = device if isinstance(device, _FakeDevice) else _FakeDevice(device)

    @property
    def shape(self) -> tuple[int, ...]:
        return self._arr.shape

    def view(self, *shape: int) -> _FakeTensor:
        return _FakeTensor(self._arr.reshape(*shape), dtype=self.dtype, device=self.device)

    def unsqueeze(self, dim: int) -> _FakeTensor:
        return _FakeTensor(
            np.expand_dims(self._arr, axis=dim), dtype=self.dtype, device=self.device
        )

    def detach(self) -> _FakeTensor:
        return _FakeTensor(self._arr, dtype=self.dtype, device=self.device)

    def to(
        self,
        device: str | _FakeDevice | None = None,
        dtype: str | None = None,
    ) -> _FakeTensor:
        target_dev = self.device if device is None else _FakeDevice(device)
        target_dtype = self.dtype if dtype is None else dtype
        return _FakeTensor(self._arr, dtype=target_dtype, device=target_dev)

    def clamp(self, low: builtins.float, high: builtins.float) -> _FakeTensor:
        return _FakeTensor(np.clip(self._arr, low, high), dtype=self.dtype, device=self.device)

    def clamp_(self, low: builtins.float, high: builtins.float) -> _FakeTensor:
        np.clip(self._arr, low, high, out=self._arr)
        return self

    def float(self) -> _FakeTensor:
        return _FakeTensor(
            self._arr.astype(np.float32),
            dtype="float32",
            device=self.device,
        )

    def sqrt(self) -> _FakeTensor:
        return _FakeTensor(
            np.sqrt(np.maximum(self._arr, 0.0)),
            dtype=self.dtype,
            device=self.device,
        )

    def abs(self) -> _FakeTensor:
        return _FakeTensor(np.abs(self._arr), dtype=self.dtype, device=self.device)

    def mean(self, dim: int | None = None, keepdim: bool = False) -> _FakeTensor:
        if dim is None:
            return _FakeTensor(float(self._arr.mean()), dtype=self.dtype, device=self.device)
        return _FakeTensor(
            self._arr.mean(axis=dim, keepdims=keepdim),
            dtype=self.dtype,
            device=self.device,
        )

    def item(self) -> builtins.float | bool:
        return bool(self._arr.item()) if self._arr.dtype == np.bool_ else float(self._arr.item())

    def __neg__(self) -> _FakeTensor:
        return _FakeTensor(-self._arr, dtype=self.dtype, device=self.device)

    def _binary(self, other: Any, op: Any) -> _FakeTensor:
        rhs = other._arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(op(self._arr, rhs), dtype=self.dtype, device=self.device)

    def __add__(self, other: Any) -> _FakeTensor:
        return self._binary(other, np.add)

    def __radd__(self, other: Any) -> _FakeTensor:
        return self._binary(other, np.add)

    def __sub__(self, other: Any) -> _FakeTensor:
        return self._binary(other, np.subtract)

    def __rsub__(self, other: Any) -> _FakeTensor:
        rhs = other._arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(rhs - self._arr, dtype=self.dtype, device=self.device)

    def __mul__(self, other: Any) -> _FakeTensor:
        return self._binary(other, np.multiply)

    def __rmul__(self, other: Any) -> _FakeTensor:
        return self._binary(other, np.multiply)

    def __truediv__(self, other: Any) -> _FakeTensor:
        return self._binary(other, np.divide)

    def __lt__(self, other: Any) -> _FakeTensor:
        return self._binary(other, np.less)

    def __gt__(self, other: Any) -> _FakeTensor:
        return self._binary(other, np.greater)

    def __or__(self, other: Any) -> _FakeTensor:
        return self._binary(other, np.bitwise_or)

    def __getitem__(self, idx: Any) -> _FakeTensor:
        return _FakeTensor(self._arr[idx], dtype=self.dtype, device=self.device)


def _bilinear_resize_np(arr: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    dst_h, dst_w = size
    src_h, src_w = arr.shape[-2], arr.shape[-1]
    if src_h == dst_h and src_w == dst_w:
        return arr.copy()
    ys = (np.arange(dst_h, dtype=np.float32) + 0.5) * (src_h / float(dst_h)) - 0.5
    xs = (np.arange(dst_w, dtype=np.float32) + 0.5) * (src_w / float(dst_w)) - 0.5
    ys = np.clip(ys, 0.0, max(src_h - 1, 0))
    xs = np.clip(xs, 0.0, max(src_w - 1, 0))
    y0 = np.floor(ys).astype(np.int64)
    x0 = np.floor(xs).astype(np.int64)
    y1 = np.minimum(y0 + 1, src_h - 1)
    x1 = np.minimum(x0 + 1, src_w - 1)
    wy = (ys - y0).reshape(1, 1, dst_h, 1)
    wx = (xs - x0).reshape(1, 1, 1, dst_w)
    top = arr[:, :, y0, :][:, :, :, x0] * (1.0 - wx) + arr[:, :, y0, :][:, :, :, x1] * wx
    bot = arr[:, :, y1, :][:, :, :, x0] * (1.0 - wx) + arr[:, :, y1, :][:, :, :, x1] * wx
    return (top * (1.0 - wy) + bot * wy).astype(np.float32, copy=False)


def _grid_sample_np(
    x: np.ndarray,
    grid: np.ndarray,
    *,
    mode: str = "bilinear",
    padding_mode: str = "border",
    align_corners: bool = True,
) -> np.ndarray:
    del mode, padding_mode, align_corners
    b, c, h, w = x.shape
    _, gh, gw, _ = grid.shape
    gx = (grid[..., 0] + 1.0) * 0.5 * max(w - 1, 1)
    gy = (grid[..., 1] + 1.0) * 0.5 * max(h - 1, 1)
    gx = np.clip(gx, 0.0, max(w - 1, 0))
    gy = np.clip(gy, 0.0, max(h - 1, 0))
    x0 = np.floor(gx).astype(np.int64)
    y0 = np.floor(gy).astype(np.int64)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = (gx - x0)[:, None, :, :]
    wy = (gy - y0)[:, None, :, :]
    out = np.empty((b, c, gh, gw), dtype=np.float32)
    for bi in range(b):
        p00 = x[bi][:, y0[bi], x0[bi]]
        p01 = x[bi][:, y0[bi], x1[bi]]
        p10 = x[bi][:, y1[bi], x0[bi]]
        p11 = x[bi][:, y1[bi], x1[bi]]
        top = p00 * (1.0 - wx[bi]) + p01 * wx[bi]
        bot = p10 * (1.0 - wx[bi]) + p11 * wx[bi]
        out[bi] = top * (1.0 - wy[bi]) + bot * wy[bi]
    return out


def _conv2d_np(x: np.ndarray, weight: np.ndarray) -> np.ndarray:
    batch, _, in_h, in_w = x.shape
    out_c, _, kh, kw = weight.shape
    out_h = in_h - kh + 1
    out_w = in_w - kw + 1
    out = np.zeros((batch, out_c, out_h, out_w), dtype=np.float32)
    for dy in range(kh):
        for dx in range(kw):
            patch = x[:, :, dy : dy + out_h, dx : dx + out_w]
            out += np.tensordot(patch, weight[:, :, dy, dx], axes=([1], [1])).transpose(0, 3, 1, 2)
    return out


def _make_fake_torch(*, cuda_available: bool = True) -> Any:
    interpolate_calls: list[dict[str, Any]] = []
    no_grad_state = {"entries": 0, "active": False}

    class _NoGrad:
        def __enter__(self) -> None:
            no_grad_state["entries"] += 1
            no_grad_state["active"] = True

        def __exit__(self, *args: object) -> None:
            no_grad_state["active"] = False

    class _FakeGenerator:
        def __init__(self, device: Any = "cpu") -> None:
            self.device = _FakeDevice(device)
            self._rng = np.random.default_rng(0)

        def manual_seed(self, seed: int) -> _FakeGenerator:
            self._rng = np.random.default_rng(seed)
            return self

    def _pad(
        tensor: _FakeTensor, pad: list[int] | tuple[int, ...], mode: str = "constant"
    ) -> _FakeTensor:
        left, right, top, bottom = pad
        np_mode = "edge" if mode == "replicate" else "constant"
        arr = np.pad(tensor._arr, ((0, 0), (0, 0), (top, bottom), (left, right)), mode=np_mode)
        return _FakeTensor(arr, dtype=tensor.dtype, device=tensor.device)

    def _avg_pool2d(
        tensor: _FakeTensor,
        kernel_size: int,
        stride: int | None = None,
        padding: int = 0,
    ) -> _FakeTensor:
        s = kernel_size if stride is None else stride
        arr = tensor._arr
        if padding > 0:
            arr = np.pad(
                arr, ((0, 0), (0, 0), (padding, padding), (padding, padding)), mode="constant"
            )
        b, c, h, w = arr.shape
        out_h = (h - kernel_size) // s + 1
        out_w = (w - kernel_size) // s + 1
        out = np.zeros((b, c, out_h, out_w), dtype=np.float32)
        for dy in range(kernel_size):
            for dx in range(kernel_size):
                out += arr[:, :, dy : dy + out_h * s : s, dx : dx + out_w * s : s]
        out /= float(kernel_size * kernel_size)
        return _FakeTensor(out, dtype=tensor.dtype, device=tensor.device)

    def _max_pool2d(
        tensor: _FakeTensor,
        kernel_size: int,
        stride: int | None = None,
        padding: int = 0,
    ) -> _FakeTensor:
        s = kernel_size if stride is None else stride
        arr = tensor._arr
        if padding > 0:
            arr = np.pad(
                arr,
                ((0, 0), (0, 0), (padding, padding), (padding, padding)),
                mode="constant",
                constant_values=-np.inf,
            )
        b, c, h, w = arr.shape
        out_h = (h - kernel_size) // s + 1
        out_w = (w - kernel_size) // s + 1
        out = np.full((b, c, out_h, out_w), -np.inf, dtype=np.float32)
        for dy in range(kernel_size):
            for dx in range(kernel_size):
                out = np.maximum(out, arr[:, :, dy : dy + out_h * s : s, dx : dx + out_w * s : s])
        return _FakeTensor(out, dtype=tensor.dtype, device=tensor.device)

    def _interpolate(
        tensor: _FakeTensor,
        *,
        size: tuple[int, int],
        mode: str,
        align_corners: bool | None = None,
        antialias: bool = False,
    ) -> _FakeTensor:
        interpolate_calls.append(
            {
                "mode": mode,
                "size": size,
                "dtype": tensor.dtype,
                "align_corners": align_corners,
                "antialias": antialias,
            }
        )
        return _FakeTensor(
            _bilinear_resize_np(tensor._arr, size),
            dtype=tensor.dtype,
            device=tensor.device,
        )

    def _conv2d(x: _FakeTensor, weight: _FakeTensor) -> _FakeTensor:
        return _FakeTensor(_conv2d_np(x._arr, weight._arr), dtype=x.dtype, device=x.device)

    def _grid_sample(
        x: _FakeTensor,
        grid: _FakeTensor,
        *,
        mode: str = "bilinear",
        padding_mode: str = "border",
        align_corners: bool = True,
    ) -> _FakeTensor:
        return _FakeTensor(
            _grid_sample_np(
                x._arr,
                grid._arr,
                mode=mode,
                padding_mode=padding_mode,
                align_corners=align_corners,
            ),
            dtype=x.dtype,
            device=x.device,
        )

    def _meshgrid(
        y: _FakeTensor, x: _FakeTensor, indexing: Literal["xy", "ij"] = "ij"
    ) -> tuple[_FakeTensor, ...]:
        yy, xx = np.meshgrid(y._arr, x._arr, indexing=indexing)
        return (
            _FakeTensor(yy, dtype=y.dtype, device=y.device),
            _FakeTensor(xx, dtype=x.dtype, device=x.device),
        )

    def _randn(
        shape: tuple[int, ...],
        *,
        generator: _FakeGenerator | None = None,
        device: Any = "cpu",
        dtype: str = "float32",
    ) -> _FakeTensor:
        rng = generator._rng if generator is not None else np.random.default_rng(0)
        return _FakeTensor(
            rng.standard_normal(shape).astype(np.float32),
            dtype=dtype,
            device=device,
        )

    fake_nn = types.SimpleNamespace(
        functional=types.SimpleNamespace(
            pad=_pad,
            interpolate=_interpolate,
            avg_pool2d=_avg_pool2d,
            max_pool2d=_max_pool2d,
            conv2d=_conv2d,
            grid_sample=_grid_sample,
        ),
    )
    return types.SimpleNamespace(
        nn=fake_nn,
        Generator=_FakeGenerator,
        device=lambda spec: _FakeDevice(spec),
        tensor=lambda data, device="cpu", dtype="float32": _FakeTensor(
            data, dtype=dtype, device=device
        ),
        zeros=lambda shape, device="cpu", dtype="float32": _FakeTensor(
            np.zeros(shape, dtype=np.float32), dtype=dtype, device=device
        ),
        arange=lambda n, device="cpu", dtype="float32": _FakeTensor(
            np.arange(n, dtype=np.float32), dtype=dtype, device=device
        ),
        meshgrid=_meshgrid,
        stack=lambda tensors, dim=0: _FakeTensor(
            np.stack([t._arr for t in tensors], axis=dim),
            dtype=tensors[0].dtype,
            device=tensors[0].device,
        ),
        cat=lambda tensors, dim=0: _FakeTensor(
            np.concatenate([t._arr for t in tensors], axis=dim),
            dtype=tensors[0].dtype,
            device=tensors[0].device,
        ),
        minimum=lambda a, b: _FakeTensor(
            np.minimum(
                a._arr if isinstance(a, _FakeTensor) else a,
                b._arr if isinstance(b, _FakeTensor) else b,
            ),
            dtype=a.dtype if isinstance(a, _FakeTensor) else b.dtype,
            device=a.device if isinstance(a, _FakeTensor) else b.device,
        ),
        maximum=lambda a, b: _FakeTensor(
            np.maximum(
                a._arr if isinstance(a, _FakeTensor) else a,
                b._arr if isinstance(b, _FakeTensor) else b,
            ),
            dtype=a.dtype if isinstance(a, _FakeTensor) else b.dtype,
            device=a.device if isinstance(a, _FakeTensor) else b.device,
        ),
        clamp=lambda x, lo, hi: _FakeTensor(
            np.clip(
                x._arr,
                lo._arr if isinstance(lo, _FakeTensor) else lo,
                hi._arr if isinstance(hi, _FakeTensor) else hi,
            ),
            dtype=x.dtype,
            device=x.device,
        ),
        randn=_randn,
        no_grad=lambda: _NoGrad(),
        float32="float32",
        float16="float16",
        bfloat16="bfloat16",
        cuda=types.SimpleNamespace(is_available=lambda: cuda_available),
        _interpolate_calls=interpolate_calls,
        _no_grad_state=no_grad_state,
    )


def test_postprocessor_applies_unified_720p_pipeline_across_all_resolutions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All resolutions (720p, 480p, portrait, 1:1, 1080p) use bicubic + CAS + PyrLK."""
    torch_mod = _make_fake_torch(cuda_available=True)
    monkeypatch.setitem(sys.modules, "torch", torch_mod)

    proc = TemporalVideoPostProcessor(
        target_width=64,
        target_height=36,
        device="cuda",
        temporal_stabilize=True,
        seam_smooth=True,
        cas_strength=0.55,
        grain_sigma=0.0,
    )
    assert proc.dtype == "float32"

    # 1) Native 720p-aspect slightly smaller (62x36 -> 64x36): antialiased bicubic resize + CAS
    in_720 = _FakeTensor(np.full((2, 3, 36, 62), 0.45), dtype="float16", device="cuda")
    out_720 = proc.upscale(in_720, is_chunk_start=True)
    assert out_720.shape == (2, 3, 36, 64)
    assert out_720.dtype == "float16"
    assert float(out_720.mean().item()) == pytest.approx(0.45, abs=1e-4)

    # 2) Exact target size (64x36 -> 64x36) MUST NOT early-return: still runs CAS + PyrLK!
    step_arr = np.full((1, 3, 36, 64), 0.40, dtype=np.float32)
    step_arr[:, :, :, 32:] = 0.60
    proc.reset_temporal_state()
    out_exact = proc.upscale(
        _FakeTensor(step_arr, dtype="float32", device="cuda"), is_chunk_start=True
    )
    assert out_exact.shape == (1, 3, 36, 64)
    # CAS enhances local edge contrast across column 31 -> 32
    assert float(out_exact._arr[0, 0, 18, 32] - out_exact._arr[0, 0, 18, 31]) > 0.20

    # 3) 480p-aspect upscale (42x24 -> 64x36)
    in_480 = _FakeTensor(np.full((2, 3, 24, 42), 0.30), dtype="float16", device="cuda")
    out_480 = proc.upscale(in_480, is_chunk_start=True)
    assert out_480.shape == (2, 3, 36, 64)
    assert out_480.dtype == "float16"

    # 4) Portrait auto-orientation (36x62 -> 36x64)
    in_port = _FakeTensor(np.full((2, 3, 62, 36), 0.65), dtype="float16", device="cuda")
    out_port = proc.upscale(in_port, is_chunk_start=True)
    assert out_port.shape == (2, 3, 64, 36)
    assert out_port.dtype == "float16"

    # 5) Downscale (96x54 -> 64x36) uses antialiased bicubic, NEVER mode="area"
    in_1080 = _FakeTensor(np.full((1, 3, 54, 96), 0.55), dtype="float32", device="cuda")
    out_1080 = proc.upscale(in_1080, is_chunk_start=True)
    assert out_1080.shape == (1, 3, 36, 64)

    resize_calls = [c for c in torch_mod._interpolate_calls if c["mode"] == "bicubic"]
    assert len(resize_calls) >= 4
    assert all(c["antialias"] is True and c["align_corners"] is False for c in resize_calls)
    assert not any(c["mode"] == "area" for c in torch_mod._interpolate_calls)


def test_cas_sharpen_boosts_edges_without_ringing_or_clipping() -> None:
    """AMD FidelityFX CAS sharpens moderate edges and stays strictly in [0, 1]."""
    torch_mod = _make_fake_torch(cuda_available=False)

    # Gentle edge ramp from 0.35 -> 0.55
    img = np.full((1, 3, 16, 16), 0.35, dtype=np.float32)
    img[:, :, :, 8:] = 0.55
    x = _FakeTensor(img, dtype="float32", device="cpu")

    # Strength 0.0 is an exact identity
    ident = _cas_sharpen(torch_mod, torch_mod.nn.functional, x, 0.0)
    np.testing.assert_allclose(ident._arr, img, atol=1e-7)

    sharp = _cas_sharpen(torch_mod, torch_mod.nn.functional, x, 0.55)
    # Edge contrast increases across the boundary (cols 7 and 8)
    raw_jump = float(img[0, 0, 8, 8] - img[0, 0, 8, 7])
    sharp_jump = float(sharp._arr[0, 0, 8, 8] - sharp._arr[0, 0, 8, 7])
    assert sharp_jump > raw_jump + 0.02
    # Flat interior far from edge is untouched
    assert float(sharp._arr[0, 0, 8, 2]) == pytest.approx(0.35, abs=1e-5)
    assert float(sharp._arr[0, 0, 8, 13]) == pytest.approx(0.55, abs=1e-5)
    # Saturated 0/1 edge stays strictly in [0, 1] without halo overshoot
    sat = np.zeros((1, 3, 16, 16), dtype=np.float32)
    sat[:, :, :, 8:] = 1.0
    sharp_sat = _cas_sharpen(
        torch_mod, torch_mod.nn.functional, _FakeTensor(sat, dtype="float32", device="cpu"), 0.55
    )
    assert float(sharp_sat._arr.min()) >= 0.0
    assert float(sharp_sat._arr.max()) <= 1.0
    assert float(sharp_sat._arr[0, 0, 8, 7]) == pytest.approx(0.0, abs=1e-5)
    assert float(sharp_sat._arr[0, 0, 8, 8]) == pytest.approx(1.0, abs=1e-5)


def test_pyrlk_stabilizer_seam_vs_inner_occlusion_taa_and_split_chunk_parity() -> None:
    """PyrLK dampens chunk seams stronger than interior, gates occlusions, and tracks motion."""
    torch_mod = _make_fake_torch(cuda_available=False)
    dev = _FakeDevice("cpu")

    # 1) Chunk-seam blend (base_a=0.55) dampens small luma step more strongly than interior (0.72)
    stab_seam = _PyrLKTemporalStabilizer(
        torch_mod, device=dev, seam_blend=0.45, inner_alpha=0.72, occlusion_thresh=0.030
    )
    stab_inner = _PyrLKTemporalStabilizer(
        torch_mod, device=dev, seam_blend=0.45, inner_alpha=0.72, occlusion_thresh=0.030
    )
    f0 = _FakeTensor(np.full((1, 3, 16, 16), 0.50), dtype="float32", device=dev)
    f1 = _FakeTensor(np.full((1, 3, 16, 16), 0.506), dtype="float32", device=dev)
    stab_seam.process(f0, f0, is_chunk_start=True)
    stab_inner.process(f0, f0, is_chunk_start=True)
    out_seam = stab_seam.process(f1, f1, is_chunk_start=True)
    out_inner = stab_inner.process(f1, f1, is_chunk_start=False)
    # Both stay between 0.50 and 0.506, with seam clinging closer to 0.50
    assert 0.50 < float(out_seam.mean().item()) < float(out_inner.mean().item()) < 0.506

    # 2) Sudden large appearance change (+0.30 >> occlusion_thresh 0.030) -> occ=1.0 (zero ghosting)
    f_jump = _FakeTensor(np.full((1, 3, 16, 16), 0.80), dtype="float32", device=dev)
    out_jump = stab_seam.process(f_jump, f_jump, is_chunk_start=True)
    assert float(out_jump.mean().item()) == pytest.approx(0.80, abs=1e-5)

    # 3) Motion compensation: translating a smooth Gaussian blob by +2 px in X recovers flow ~ -2 px
    yy, xx = np.mgrid[0:32, 0:32].astype(np.float32)
    blob0 = np.exp(-((xx - 14.0) ** 2 + (yy - 16.0) ** 2) / (2.0 * 4.5**2))
    blob1 = np.exp(-((xx - 16.0) ** 2 + (yy - 16.0) ** 2) / (2.0 * 4.5**2))
    y0 = _FakeTensor(blob0[None, None, :, :], dtype="float32", device=dev)
    y1 = _FakeTensor(blob1[None, None, :, :], dtype="float32", device=dev)
    fl = stab_seam._estimate_flow(y1, y0)
    # Backward flow from frame1 (center x=16) to frame0 (center x=14) should be near dx=-2, dy=0
    center_dx = float(fl._arr[0, 0, 14:19, 14:19].mean())
    center_dy = float(fl._arr[0, 1, 14:19, 14:19].mean())
    assert -2.6 < center_dx < -1.4
    assert abs(center_dy) < 0.3

    # 4) Frame-0-first split streaming (T=1 seam + T=3 interior) matches whole-chunk (T=4 seam)
    rng = np.random.default_rng(7)
    base = np.repeat(blob0[None, None, :, :], 3, axis=1).astype(np.float32)
    seq = np.concatenate(
        [np.clip(base + rng.normal(0.0, 0.008, size=base.shape), 0.0, 1.0) for _ in range(5)],
        axis=0,
    ).astype(np.float32)
    s_whole = _PyrLKTemporalStabilizer(torch_mod, device=dev)
    s_split = _PyrLKTemporalStabilizer(torch_mod, device=dev)

    t0 = _FakeTensor(seq[0:1], dtype="float32", device=dev)
    s_whole.process(t0, t0, is_chunk_start=True)
    s_split.process(t0, t0, is_chunk_start=True)

    whole_chunk = _FakeTensor(seq[1:5], dtype="float32", device=dev)
    out_whole = s_whole.process(whole_chunk, whole_chunk, is_chunk_start=True)

    split_f0 = _FakeTensor(seq[1:2], dtype="float32", device=dev)
    split_rest = _FakeTensor(seq[2:5], dtype="float32", device=dev)
    out_s0 = s_split.process(split_f0, split_f0, is_chunk_start=True)
    out_sr = s_split.process(split_rest, split_rest, is_chunk_start=False)
    out_split = np.concatenate([out_s0._arr, out_sr._arr], axis=0)
    np.testing.assert_allclose(out_split, out_whole._arr, atol=1e-5)

    # 5) Reset clears state completely
    s_split.reset()
    assert s_split._prev_low is None
    assert s_split._prev_out is None


def test_monochrome_micro_grain_is_deterministic_and_zero_chroma_noise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Subtle luma micro-grain adds identical offset across RGB channels and resets cleanly."""
    torch_mod = _make_fake_torch(cuda_available=False)
    monkeypatch.setitem(sys.modules, "torch", torch_mod)

    proc = TemporalVideoPostProcessor(
        target_width=32,
        target_height=18,
        device="cpu",
        temporal_stabilize=False,
        seam_smooth=False,
        cas_strength=0.0,
        grain_sigma=0.6,
    )
    flat = _FakeTensor(np.full((2, 3, 18, 32), 0.50), dtype="float32", device="cpu")
    out1 = proc.upscale(flat, is_chunk_start=True)
    # Monochrome: R == G == B at every pixel (zero chroma speckle)
    np.testing.assert_allclose(out1._arr[:, 0], out1._arr[:, 1], atol=1e-7)
    np.testing.assert_allclose(out1._arr[:, 1], out1._arr[:, 2], atol=1e-7)
    # Non-zero subtle variance near (0.6/255)^2
    std = float(out1._arr[:, 0].std())
    assert 0.001 < std < 0.005

    # Resetting temporal state re-seeds grain deterministically
    proc.reset_temporal_state()
    out2 = proc.upscale(flat, is_chunk_start=True)
    np.testing.assert_allclose(out2._arr, out1._arr, atol=1e-7)
