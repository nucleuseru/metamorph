"""Unit and regression tests for the pure-PyTorch SPAN 2x video upscaler."""

from __future__ import annotations

import builtins
import logging
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from metamorph_engine.video.upscaler import SpanVideoUpscaler, _build_span_model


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
        requires_grad: bool = False,
    ) -> None:
        self._arr = np.array(data, dtype=np.float32, copy=True)
        self.dtype = dtype
        self.device = device if isinstance(device, _FakeDevice) else _FakeDevice(device)
        self.requires_grad = requires_grad
        self.to_calls = 0

    @property
    def data(self) -> _FakeTensor:
        return self

    @data.setter
    def data(self, value: _FakeTensor) -> None:
        self._arr = np.array(value._arr, dtype=np.float32, copy=True)

    @property
    def shape(self) -> tuple[int, ...]:
        return self._arr.shape

    def view(self, *shape: int) -> _FakeTensor:
        return _FakeTensor(self._arr.reshape(*shape), dtype=self.dtype, device=self.device)

    def to(
        self,
        device: str | _FakeDevice | None = None,
        dtype: str | None = None,
    ) -> _FakeTensor:
        self.to_calls += 1
        target_dev = self.device if device is None else _FakeDevice(device)
        target_dtype = self.dtype if dtype is None else dtype
        return _FakeTensor(self._arr, dtype=target_dtype, device=target_dev)

    def copy_(self, other: _FakeTensor) -> _FakeTensor:
        self._arr[...] = other._arr
        return self

    def clamp_(self, low: builtins.float, high: builtins.float) -> _FakeTensor:
        np.clip(self._arr, low, high, out=self._arr)
        return self

    def float(self) -> _FakeTensor:
        return _FakeTensor(self._arr, dtype="float32", device=self.device)

    def mean(self, dim: int | None = None, keepdim: bool = False) -> _FakeTensor:
        if dim is None:
            return _FakeTensor(float(self._arr.mean()), dtype=self.dtype, device=self.device)
        return _FakeTensor(
            self._arr.mean(axis=dim, keepdims=keepdim), dtype=self.dtype, device=self.device
        )

    def abs(self) -> _FakeTensor:
        return _FakeTensor(np.abs(self._arr), dtype=self.dtype, device=self.device)

    def item(self) -> builtins.float | bool:
        return bool(self._arr.item()) if self._arr.dtype == np.bool_ else float(self._arr.item())

    def all(self) -> bool:
        return bool(np.all(self._arr))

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

    def __getitem__(self, idx: Any) -> _FakeTensor:
        return _FakeTensor(self._arr[idx], dtype=self.dtype, device=self.device)


def _conv2d_np(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray | None,
    *,
    padding: int = 0,
    stride: int = 1,
) -> np.ndarray:
    if padding > 0:
        x = np.pad(x, ((0, 0), (0, 0), (padding, padding), (padding, padding)), mode="constant")
    batch, _, in_h, in_w = x.shape
    out_c, _, kh, kw = weight.shape
    out_h = (in_h - kh) // stride + 1
    out_w = (in_w - kw) // stride + 1
    out = np.zeros((batch, out_c, out_h, out_w), dtype=np.float32)
    for dy in range(kh):
        for dx in range(kw):
            patch = x[:, :, dy : dy + out_h * stride : stride, dx : dx + out_w * stride : stride]
            out += np.tensordot(patch, weight[:, :, dy, dx], axes=([1], [1])).transpose(0, 3, 1, 2)
    if bias is not None:
        out += bias.reshape(1, -1, 1, 1)
    return out


class _FakeModule:
    def modules(self) -> list[_FakeModule]:
        found: list[_FakeModule] = [self]
        for value in self.__dict__.values():
            if isinstance(value, _FakeModule):
                found.extend(value.modules())
        return found

    def register_buffer(self, name: str, tensor: _FakeTensor) -> None:
        setattr(self, name, tensor)

    def _named_parameters(self, prefix: str = "") -> dict[str, _FakeTensor]:
        params: dict[str, _FakeTensor] = {}
        for name, value in self.__dict__.items():
            full = f"{prefix}{name}" if not prefix else f"{prefix}.{name}"
            if isinstance(value, _FakeTensor) and name in ("weight", "bias"):
                params[full] = value
            elif isinstance(value, _FakeModule):
                params.update(value._named_parameters(full))
        return params

    def load_state_dict(self, sd: dict[str, _FakeTensor], strict: bool = True) -> tuple[list, list]:
        del strict
        params = self._named_parameters()
        missing: list[str] = []
        for key, tensor in params.items():
            if key in sd:
                tensor.data = sd[key]
            else:
                missing.append(key)
        unexpected = [key for key in sd if key not in params]
        return missing, unexpected

    def to(
        self,
        device: str | _FakeDevice | None = None,
        dtype: str | None = None,
    ) -> _FakeModule:
        # Mirror PyTorch Module.to(): move registered parameters only, not plain tensor attrs.
        for tensor in self._named_parameters().values():
            if device is not None:
                tensor.device = _FakeDevice(device)
            if dtype is not None:
                tensor.dtype = dtype
        return self

    def eval(self) -> _FakeModule:
        return self

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise NotImplementedError

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.forward(*args, **kwargs)


class _FakeConv2d(_FakeModule):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        padding: int = 0,
        stride: int = 1,
        bias: bool = True,
    ) -> None:
        self.padding = padding
        self.stride = stride
        self.weight = _FakeTensor(np.zeros((out_channels, in_channels, kernel_size, kernel_size)))
        self.bias: _FakeTensor | None = _FakeTensor(np.zeros((out_channels,))) if bias else None

    def forward(self, x: _FakeTensor) -> _FakeTensor:
        bias_arr = self.bias._arr if self.bias is not None else None
        out = _conv2d_np(
            x._arr, self.weight._arr, bias_arr, padding=self.padding, stride=self.stride
        )
        return _FakeTensor(out, dtype=x.dtype, device=x.device)


class _FakePixelShuffle(_FakeModule):
    def __init__(self, upscale_factor: int) -> None:
        self.r = upscale_factor

    def forward(self, x: _FakeTensor) -> _FakeTensor:
        b, c, h, w = x.shape
        r = self.r
        out_c = c // (r * r)
        arr = x._arr.reshape(b, out_c, r, r, h, w).transpose(0, 1, 4, 2, 5, 3)
        return _FakeTensor(arr.reshape(b, out_c, h * r, w * r), dtype=x.dtype, device=x.device)


class _FakeSiLU(_FakeModule):
    def __init__(self, inplace: bool = False) -> None:
        self.inplace = inplace

    def forward(self, x: _FakeTensor) -> _FakeTensor:
        activated = x._arr / (1.0 + np.exp(-np.clip(x._arr, -80.0, 80.0)))
        if self.inplace:
            x._arr[...] = activated
            return x
        return _FakeTensor(activated, dtype=x.dtype, device=x.device)


class _FakeSequential(_FakeModule):
    def __init__(self, *layers: _FakeModule) -> None:
        self._layers = list(layers)
        for idx, layer in enumerate(layers):
            setattr(self, str(idx), layer)

    def __getitem__(self, idx: int) -> _FakeModule:
        return self._layers[idx]

    def forward(self, x: _FakeTensor) -> _FakeTensor:
        out = x
        for layer in self._layers:
            out = layer(out)
        return out


def _resize_np(arr: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    dst_h, dst_w = size
    src_h, src_w = arr.shape[-2], arr.shape[-1]
    y_idx = np.clip(np.round(np.linspace(0, src_h - 1, dst_h)).astype(np.int64), 0, src_h - 1)
    x_idx = np.clip(np.round(np.linspace(0, src_w - 1, dst_w)).astype(np.int64), 0, src_w - 1)
    return arr[..., y_idx[:, None], x_idx[None, :]]


def _make_fake_torch(*, cuda_available: bool = True, bf16_supported: bool = True) -> Any:
    interpolate_calls: list[dict[str, Any]] = []
    no_grad_state = {"entries": 0, "active": False}

    class _NoGrad:
        def __enter__(self) -> None:
            no_grad_state["entries"] += 1
            no_grad_state["active"] = True

        def __exit__(self, *args: object) -> None:
            no_grad_state["active"] = False

    def _pad(
        tensor: _FakeTensor, pad: list[int] | tuple[int, ...], mode: str = "constant"
    ) -> _FakeTensor:
        left, right, top, bottom = pad
        np_mode = "edge" if mode == "replicate" else "constant"
        arr = np.pad(tensor._arr, ((0, 0), (0, 0), (top, bottom), (left, right)), mode=np_mode)
        return _FakeTensor(arr, dtype=tensor.dtype, device=tensor.device)

    def _avg_pool2d(
        tensor: _FakeTensor, kernel_size: int, stride: int | None = None
    ) -> _FakeTensor:
        s = kernel_size if stride is None else stride
        arr = tensor._arr
        b, c, h, w = arr.shape
        out_h = (h - kernel_size) // s + 1
        out_w = (w - kernel_size) // s + 1
        out = np.zeros((b, c, out_h, out_w), dtype=np.float32)
        for dy in range(kernel_size):
            for dx in range(kernel_size):
                out += arr[:, :, dy : dy + out_h * s : s, dx : dx + out_w * s : s]
        out /= float(kernel_size * kernel_size)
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
        return _FakeTensor(_resize_np(tensor._arr, size), dtype=tensor.dtype, device=tensor.device)

    def _isfinite(tensor: _FakeTensor) -> _FakeTensor:
        out = _FakeTensor(0.0, dtype=tensor.dtype, device=tensor.device)
        out._arr = np.isfinite(tensor._arr)
        return out

    fake_nn = types.SimpleNamespace(
        Module=_FakeModule,
        Conv2d=_FakeConv2d,
        PixelShuffle=_FakePixelShuffle,
        SiLU=_FakeSiLU,
        Sequential=_FakeSequential,
        functional=types.SimpleNamespace(
            pad=_pad, interpolate=_interpolate, avg_pool2d=_avg_pool2d
        ),
    )
    return types.SimpleNamespace(
        nn=fake_nn,
        Tensor=lambda data: _FakeTensor(data, dtype="float32", device="cpu"),
        device=lambda spec: _FakeDevice(spec),
        full=lambda shape, val, device="cpu", dtype="float32": _FakeTensor(
            np.full(shape, val, dtype=np.float32), dtype=dtype, device=device
        ),
        zeros=lambda shape, device="cpu", dtype="float32": _FakeTensor(
            np.zeros(shape, dtype=np.float32), dtype=dtype, device=device
        ),
        einsum=lambda expr, a, b: _FakeTensor(
            np.einsum(expr, a._arr, b._arr), dtype=a.dtype, device=a.device
        ),
        sigmoid=lambda x: _FakeTensor(
            1.0 / (1.0 + np.exp(-np.clip(x._arr, -80.0, 80.0))), dtype=x.dtype, device=x.device
        ),
        cat=lambda tensors, dim=0: _FakeTensor(
            np.concatenate([t._arr for t in tensors], axis=dim),
            dtype=tensors[0].dtype,
            device=tensors[0].device,
        ),
        isfinite=_isfinite,
        no_grad=lambda: _NoGrad(),
        float32="float32",
        float16="float16",
        bfloat16="bfloat16",
        cuda=types.SimpleNamespace(
            is_available=lambda: cuda_available,
            is_bf16_supported=lambda: bf16_supported,
        ),
        _interpolate_calls=interpolate_calls,
        _no_grad_state=no_grad_state,
    )


def _make_identity_span_state_dict(
    *,
    feature_channels: int = 4,
    upscale: int = 2,
    rgb_mean: tuple[float, float, float] = (0.4488, 0.4371, 0.4040),
    img_range: float = 255.0,
    corrupt_eval_conv: bool = False,
) -> dict[str, _FakeTensor]:
    """Construct a SPAN state dict mapping `(x - mean) * img_range` cleanly back to `[0, 1]`."""
    torch_mod = _make_fake_torch()
    model = _build_span_model(
        torch_mod,
        feature_channels=feature_channels,
        upscale=upscale,
        norm=True,
        img_range=img_range,
        rgb_mean=rgb_mean,
    )
    sd: dict[str, _FakeTensor] = {}
    for name, param in model._named_parameters().items():
        arr = np.zeros_like(param._arr)
        if corrupt_eval_conv and ".eval_conv." in name:
            arr[...] = 5.0
        sd[name] = _FakeTensor(arr)

    # conv_1.sk passes the 3 normalized RGB channels straight into out_feature[0..2].
    for c in range(3):
        sd["conv_1.sk.weight"]._arr[c, c, 0, 0] = 1.0

    # conv_cat selects out_feature[0..2] (blocks have zero weights so residual branches are 0).
    for c in range(3):
        sd["conv_cat.weight"]._arr[c, c, 0, 0] = 1.0

    # upsampler maps normalized channel c back to [0, 1] across all upscale^2 subpixels.
    subpixels = upscale * upscale
    for c in range(3):
        for s in range(subpixels):
            idx = c * subpixels + s
            sd["upsampler.0.weight"]._arr[idx, c, 1, 1] = 1.0 / img_range
            sd["upsampler.0.bias"]._arr[idx] = rgb_mean[c]

    return sd


def _install_fake_modules(
    monkeypatch: pytest.MonkeyPatch,
    torch_mod: Any,
    state_dict: dict[str, _FakeTensor],
) -> None:
    fake_safetensors_torch = types.SimpleNamespace(load_file=lambda _path, device="cpu": state_dict)
    fake_safetensors = types.SimpleNamespace(torch=fake_safetensors_torch)
    monkeypatch.setitem(sys.modules, "torch", torch_mod)
    monkeypatch.setitem(sys.modules, "safetensors", fake_safetensors)
    monkeypatch.setitem(sys.modules, "safetensors.torch", fake_safetensors_torch)


def test_conv3xc_fuse_matches_unfused_branches() -> None:
    torch_mod = _make_fake_torch()
    model = _build_span_model(torch_mod, feature_channels=4, upscale=2, norm=True)
    conv3xc = model.conv_1
    rng = np.random.default_rng(42)

    for layer in (conv3xc.conv[0], conv3xc.conv[1], conv3xc.conv[2], conv3xc.sk):
        layer.weight.data = _FakeTensor(rng.standard_normal(layer.weight.shape) * 0.25)
        layer.bias.data = _FakeTensor(rng.standard_normal(layer.bias.shape) * 0.1)

    conv3xc.fuse_eval_conv()

    x = _FakeTensor(rng.standard_normal((2, 3, 9, 11)))
    x_pad = torch_mod.nn.functional.pad(x, [1, 1, 1, 1])
    expected = conv3xc.conv(x_pad) + conv3xc.sk(x)
    actual = conv3xc(x)

    np.testing.assert_allclose(actual._arr, expected._arr, atol=1e-5, rtol=1e-5)


def test_span_forward_normalizes_input_without_denormalizing_output() -> None:
    torch_mod = _make_fake_torch()
    model = _build_span_model(
        torch_mod,
        feature_channels=4,
        upscale=2,
        norm=True,
        img_range=255.0,
    )
    sd = _make_identity_span_state_dict(feature_channels=4, upscale=2)
    model.load_state_dict(sd, strict=False)
    model.fuse_all()
    model = model.to(device="cuda", dtype="bfloat16").eval()
    model.mean = model.mean.to(device="cuda", dtype="bfloat16")
    model.mean.to_calls = 0

    # Also confirm SPAB returns activated out1 (distinct from raw out1 if act1 is non-inplace).
    model.block_6.act1 = _FakeSiLU(inplace=False)
    spab_in = _FakeTensor(np.full((1, 4, 4, 4), -2.0), dtype="bfloat16", device="cuda")
    _, out1_ret, _ = model.block_6(spab_in)
    assert out1_ret._arr.shape == (1, 4, 4, 4)

    dark_in = _FakeTensor(np.full((1, 3, 8, 8), 0.1), dtype="bfloat16", device="cuda")
    bright_in = _FakeTensor(np.full((1, 3, 8, 8), 0.9), dtype="bfloat16", device="cuda")
    dark_out = model(dark_in)
    bright_out = model(bright_in)

    # Extra output `/ 255 + mean` would collapse both outputs near 0.430 / 0.434 and fail here.
    assert float(dark_out.mean().item()) == pytest.approx(0.1, abs=1e-4)
    assert float(bright_out.mean().item()) == pytest.approx(0.9, abs=1e-4)
    assert model.mean.to_calls == 0


def test_span_upscaler_calibration_probe_and_upscale_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt = tmp_path / "span_x2.safetensors"
    ckpt.write_bytes(b"fake-safetensors")
    torch_mod = _make_fake_torch(cuda_available=True, bf16_supported=True)
    sd = _make_identity_span_state_dict(
        feature_channels=4,
        upscale=2,
        corrupt_eval_conv=True,
    )
    _install_fake_modules(monkeypatch, torch_mod, sd)

    upscaler = SpanVideoUpscaler(
        model_path=ckpt,
        target_width=1280,
        target_height=720,
        device="cuda",
    )

    assert upscaler._model is not None
    assert upscaler._dtype == "bfloat16"
    assert upscaler._model.mean.device == _FakeDevice("cuda")
    assert upscaler._model.mean.dtype == "bfloat16"
    assert upscaler._model.img_range == 255.0

    # fuse_all() must overwrite the corrupted eval_conv weights from the trainable branches.
    assert float(np.abs(upscaler._model.conv_1.eval_conv.weight._arr).max()) == pytest.approx(1.0)

    torch_mod._no_grad_state["entries"] = 0
    upscaler._model.mean.to_calls = 0

    landscape_in = _FakeTensor(np.full((2, 3, 480, 840), 0.25), dtype="float16", device="cuda")
    landscape_out = upscaler.upscale(landscape_in)
    assert landscape_out.shape == (2, 3, 720, 1280)
    assert landscape_out.dtype == "float16"
    assert float(landscape_out.mean().item()) == pytest.approx(0.25, abs=1e-4)

    portrait_in = _FakeTensor(np.full((2, 3, 840, 480), 0.75), dtype="float16", device="cuda")
    portrait_out = upscaler.upscale(portrait_in)
    assert portrait_out.shape == (2, 3, 1280, 720)
    assert portrait_out.dtype == "float16"
    assert float(portrait_out.mean().item()) == pytest.approx(0.75, abs=1e-4)

    assert torch_mod._no_grad_state["entries"] == 2
    assert upscaler._model.mean.to_calls == 0
    assert [call["mode"] for call in torch_mod._interpolate_calls] == ["area", "area"]
    assert [call["size"] for call in torch_mod._interpolate_calls] == [(720, 1280), (1280, 720)]


def test_span_upscaler_falls_back_to_bicubic_on_failed_probe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    ckpt = tmp_path / "broken_span_x2.safetensors"
    ckpt.write_bytes(b"fake-safetensors")
    torch_mod = _make_fake_torch(cuda_available=True, bf16_supported=True)
    # Zeroed weights collapse both dark and bright probes to flat 0.0, failing d_mean < b_mean.
    sd = _make_identity_span_state_dict(feature_channels=4, upscale=2)
    for tensor in sd.values():
        tensor._arr.fill(0.0)
    _install_fake_modules(monkeypatch, torch_mod, sd)

    with caplog.at_level(logging.WARNING, logger="metamorph_engine.video.upscaler"):
        upscaler = SpanVideoUpscaler(
            model_path=ckpt,
            target_width=1280,
            target_height=720,
            device="cuda",
        )

    assert upscaler._model is None
    assert "failed identity probe" in caplog.text

    torch_mod._no_grad_state["entries"] = 0
    x_in = _FakeTensor(np.full((2, 3, 480, 840), 0.4), dtype="float16", device="cuda")
    out = upscaler.upscale(x_in)

    assert out.shape == (2, 3, 720, 1280)
    assert out.dtype == "float16"
    assert torch_mod._no_grad_state["entries"] == 1
    assert torch_mod._interpolate_calls[-1]["mode"] == "bicubic"
    assert torch_mod._interpolate_calls[-1]["size"] == (720, 1280)


def test_span_upscaler_rejects_emulated_bf16_and_uses_nhwc_channels_last(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Turing (emulated BF16 only) selects fp16; Ampere+ selects bf16; CUDA uses channels_last."""
    from metamorph_engine.video.upscaler import _cuda_native_bf16_supported

    # 1) PyTorch 2.x is_bf16_supported(including_emulation=False) returns False on Turing (sm_75)
    turing_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            is_bf16_supported=lambda *, including_emulation=True: including_emulation,
            get_device_capability=lambda: (7, 5),
        )
    )
    assert _cuda_native_bf16_supported(turing_torch) is False

    # 2) Ampere+ (sm_80) returns True even with including_emulation=False
    ampere_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            is_bf16_supported=lambda *, including_emulation=True: True,
            get_device_capability=lambda: (8, 9),
        )
    )
    assert _cuda_native_bf16_supported(ampere_torch) is True

    # 3) Verify SpanVideoUpscaler falls back to float16 on Turing and applies channels_last
    ckpt = tmp_path / "span_turing.safetensors"
    ckpt.write_bytes(b"fake")
    torch_mod = _make_fake_torch(cuda_available=True, bf16_supported=False)
    torch_mod.channels_last = "CHANNELS_LAST_SENTINEL"
    torch_mod.cuda.is_bf16_supported = lambda *, including_emulation=True: including_emulation
    torch_mod.cuda.get_device_capability = lambda: (7, 5)

    seen_memory_formats: list[object] = []
    orig_mod_to = _FakeModule.to
    orig_tensor_to = _FakeTensor.to

    def _recording_mod_to(
        self: _FakeModule,
        device: Any = None,
        dtype: Any = None,
        memory_format: Any = None,
    ) -> _FakeModule:
        if memory_format is not None:
            seen_memory_formats.append(("module", memory_format))
        return orig_mod_to(self, device=device, dtype=dtype)

    def _recording_tensor_to(
        self: _FakeTensor,
        device: Any = None,
        dtype: Any = None,
        memory_format: Any = None,
    ) -> _FakeTensor:
        if memory_format is not None:
            seen_memory_formats.append(("tensor", memory_format))
        return orig_tensor_to(self, device=device, dtype=dtype)

    monkeypatch.setattr(_FakeModule, "to", _recording_mod_to)
    monkeypatch.setattr(_FakeTensor, "to", _recording_tensor_to)

    sd = _make_identity_span_state_dict(feature_channels=4, upscale=2)
    _install_fake_modules(monkeypatch, torch_mod, sd)

    upscaler = SpanVideoUpscaler(
        model_path=ckpt,
        target_width=1280,
        target_height=720,
        device="cuda",
    )
    assert upscaler.dtype == "float16"
    assert ("module", "CHANNELS_LAST_SENTINEL") in seen_memory_formats

    x_in = _FakeTensor(np.full((1, 3, 432, 768), 0.5), dtype="float16", device="cuda")
    out = upscaler.upscale(x_in)
    assert out.shape == (1, 3, 720, 1280)
    assert ("tensor", "CHANNELS_LAST_SENTINEL") in seen_memory_formats


def test_temporal_seam_smoother_and_detail_stabilizer_motion_gating(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Seam smoother dampens static chunk boundaries, passes motion cleanly, and resets."""
    from metamorph_engine.video.upscaler import _PreSrChunkSeamSmoother, _TemporalDetailStabilizer

    torch_mod = _make_fake_torch(cuda_available=True, bf16_supported=True)

    # 1) PreSrChunkSeamSmoother: stronger smoothing on chunk seam vs interior, zero ghosting
    smoother = _PreSrChunkSeamSmoother(
        torch_mod, seam_alpha=0.65, inner_alpha=0.85, motion_thresh=0.04
    )
    f0 = _FakeTensor(np.full((1, 3, 8, 8), 0.50), dtype="float16", device="cuda")
    out0 = smoother.process(f0, is_chunk_start=True)
    assert float(out0.mean().item()) == pytest.approx(0.50, abs=1e-5)

    # Tiny static jitter (+0.004 < motion_thresh 0.04) on a chunk seam -> blends heavily toward prev
    f_seam_static = _FakeTensor(np.full((1, 3, 8, 8), 0.504), dtype="float16", device="cuda")
    out_seam = smoother.process(f_seam_static, is_chunk_start=True)
    seam_val = float(out_seam.mean().item())
    assert 0.5015 < seam_val < 0.5032  # dampened from +0.004 jump

    # Large motion (+0.20 >> motion_thresh 0.04) -> alpha saturates to 1.0 (zero ghosting)
    f_motion = _FakeTensor(np.full((1, 3, 8, 8), 0.70), dtype="float16", device="cuda")
    out_motion = smoother.process(f_motion, is_chunk_start=True)
    assert float(out_motion.mean().item()) == pytest.approx(0.70, abs=1e-5)

    # Reset clears state so next frame passes through unaltered
    smoother.reset()
    f_after_reset = _FakeTensor(np.full((1, 3, 8, 8), 0.20), dtype="float16", device="cuda")
    assert float(
        smoother.process(f_after_reset, is_chunk_start=True).mean().item()
    ) == pytest.approx(0.20, abs=1e-5)

    # 2) TemporalDetailStabilizer: dampens static SR detail flicker and passes moving detail through
    stab = _TemporalDetailStabilizer(
        torch_mod, detail_strength=0.80, static_alpha=0.35, motion_thresh=0.045
    )
    base_static = _FakeTensor(np.full((1, 3, 16, 16), 0.50), dtype="float16", device="cuda")
    sr_a = _FakeTensor(
        np.full((1, 3, 16, 16), 0.55), dtype="float16", device="cuda"
    )  # detail=+0.05
    sr_b = _FakeTensor(
        np.full((1, 3, 16, 16), 0.45), dtype="float16", device="cuda"
    )  # detail=-0.05
    y0 = stab.process(sr_a, base_static)
    assert float(y0.mean().item()) == pytest.approx(0.50 + 0.80 * 0.05, abs=1e-4)
    # Static flip to -0.05 detail is damped: 0.65 * 0.05 + 0.35 * (-0.05) = +0.015
    y1 = stab.process(sr_b, base_static)
    assert float(y1.mean().item()) == pytest.approx(0.50 + 0.80 * 0.015, abs=1e-4)

    # Large base motion (+0.25) -> alpha=1.0, full new detail (-0.05) immediately
    base_moved = _FakeTensor(np.full((1, 3, 16, 16), 0.75), dtype="float16", device="cuda")
    sr_moved = _FakeTensor(np.full((1, 3, 16, 16), 0.70), dtype="float16", device="cuda")
    y2 = stab.process(sr_moved, base_moved)
    assert float(y2.mean().item()) == pytest.approx(0.75 + 0.80 * (-0.05), abs=1e-4)

    # 3) End-to-end SpanVideoUpscaler with both temporal_stabilize=True and seam_smooth=True
    ckpt = tmp_path / "span_liveaction.safetensors"
    ckpt.write_bytes(b"fake")
    sd = _make_identity_span_state_dict(feature_channels=4, upscale=2)
    _install_fake_modules(monkeypatch, torch_mod, sd)
    upscaler = SpanVideoUpscaler(
        model_path=ckpt,
        target_width=32,
        target_height=16,
        device="cuda",
        temporal_stabilize=True,
        seam_smooth=True,
    )
    frame_in = _FakeTensor(np.full((1, 3, 8, 16), 0.40), dtype="float16", device="cuda")
    out_up = upscaler.upscale(frame_in, is_chunk_start=True)
    assert out_up.shape == (1, 3, 16, 32)
    assert float(out_up.mean().item()) == pytest.approx(0.40, abs=1e-4)
    upscaler.reset_temporal_state()
    assert upscaler._seam_smoother is not None and upscaler._seam_smoother._prev is None
    assert (
        upscaler._detail_stabilizer is not None and upscaler._detail_stabilizer._prev_detail is None
    )
