"""Functional tests for video compile cache archiving, runtime hooks, and spatial framing."""

from __future__ import annotations

import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from metamorph_engine.video.cache import (
    _CACHE_MODE_MARKER,
    _configure_and_seed_compile_cache,
    _pack_and_upload_compile_cache,
    _resolve_video_compile_mode,
)
from metamorph_engine.video.upscaler import compute_aspect_crop_box


def test_compile_cache_tar_zst_roundtrip(tmp_path: Path) -> None:
    """Pack a real compile cache to .tar.zst over HTTP PUT and stream-extract via HTTP GET."""
    stored: dict[str, bytes] = {}

    class _Handler(BaseHTTPRequestHandler):
        def do_PUT(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            assert self.headers.get("Content-Type") == "application/zstd"
            stored[self.path] = self.rfile.read(length)
            self.send_response(200)
            self.end_headers()

        def do_GET(self) -> None:
            data = stored.get(self.path)
            if data is None:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args: object) -> None:
            del format, args
            return

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        src_cache = tmp_path / "src-cache"
        (src_cache / "torchinductor").mkdir(parents=True)
        (src_cache / "torchinductor" / "kernel.bin").write_bytes(b"compiled-kernel-bytes")

        assert (
            _resolve_video_compile_mode("auto", cache_dir=src_cache) == "max-autotune-no-cudagraphs"
        )

        url = f"http://127.0.0.1:{port}/cache.tar.zst"
        assert _pack_and_upload_compile_cache(src_cache, url, "max-autotune-no-cudagraphs") is True
        assert url.endswith("/cache.tar.zst")
        assert len(stored["/cache.tar.zst"]) > 0

        dst_cache = tmp_path / "dst-cache"
        assert _resolve_video_compile_mode("auto", cache_dir=dst_cache) == "default"
        assert _resolve_video_compile_mode("auto", cache_dir=dst_cache, build_for_upload=True) == (
            "max-autotune-no-cudagraphs"
        )
        assert _configure_and_seed_compile_cache(dst_cache, url) is True
        assert (dst_cache / "torchinductor" / "kernel.bin").read_bytes() == b"compiled-kernel-bytes"
        assert (dst_cache / _CACHE_MODE_MARKER).read_text(encoding="utf-8").strip() == (
            "max-autotune-no-cudagraphs"
        )
        assert _resolve_video_compile_mode("auto", cache_dir=dst_cache) == (
            "max-autotune-no-cudagraphs"
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_compute_aspect_crop_box() -> None:
    # 840x480 -> 2x SR (1680x960) -> center-crop to 16:9 (1680x944) for 1280x720
    top, left, crop_h, crop_w = compute_aspect_crop_box(1680, 960, 1280, 720)
    assert (top, left, crop_h, crop_w) == (8, 0, 944, 1680)

    # Portrait 480x840 -> 2x SR (960x1680) -> center-crop to 9:16 (944x1680) for 720x1280
    assert compute_aspect_crop_box(960, 1680, 720, 1280) == (0, 8, 1680, 944)

    # Exact 16:9 768x432 -> 2x SR (1536x864) -> zero crop for 1280x720 (and portrait 864x1536)
    assert compute_aspect_crop_box(1536, 864, 1280, 720) == (0, 0, 864, 1536)
    assert compute_aspect_crop_box(864, 1536, 720, 1280) == (0, 0, 1536, 864)

    # Exact aspect match is a no-op
    assert compute_aspect_crop_box(1280, 720, 1280, 720) == (0, 0, 720, 1280)

    with pytest.raises(ValueError, match="positive"):
        compute_aspect_crop_box(0, 480, 1280, 720)
    with pytest.raises(ValueError, match="positive"):
        compute_aspect_crop_box(840, 480, 1280, -1)


def test_joyai_runtime_hooks_and_patch_assets_present(monkeypatch: pytest.MonkeyPatch) -> None:
    """All video acceleration hooks run cleanly and patch/script assets exist."""
    from metamorph_engine.video import accel as video_accel

    called: list[str] = []
    for fn_name in (
        "_patch_sgl_fused_ops",
        "_patch_fp8_gelu_fusion",
        "_patch_dit_hot_loops",
        "_patch_graph_runner",
        "_patch_pipeline_latent_stats",
        "_patch_vae_rng_guard",
        "_patch_load_dit",
        "_patch_streaming_session",
    ):
        monkeypatch.setattr(
            video_accel,
            fn_name,
            lambda *_a, _name=fn_name, **_kw: called.append(_name),
        )
    monkeypatch.setattr(
        "metamorph_engine.video.accel.importlib.import_module",
        lambda name: SimpleNamespace() if name == "torch" else None,
    )

    video_accel.install_joyai_runtime_hooks(upscaler=None)
    assert called == [
        "_patch_sgl_fused_ops",
        "_patch_fp8_gelu_fusion",
        "_patch_dit_hot_loops",
        "_patch_graph_runner",
        "_patch_pipeline_latent_stats",
        "_patch_vae_rng_guard",
        "_patch_load_dit",
        "_patch_streaming_session",
    ]

    engine_root = Path(__file__).resolve().parents[2]
    assert (engine_root / "patches" / "joyomni_ops-broadcast-norm.patch").is_file()
    assert (engine_root / "scripts" / "quantize_dit_fp8.py").is_file()


def test_joyai_inflight_cap_and_split_chunk_flags() -> None:
    """VIDEO_MAX_INFLIGHT_CHUNKS is capped at 2 and split partial/continuation flags stay exact."""
    import numpy as np
    from metamorph_engine.server.protocol import FrameFlags
    from metamorph_engine.video.base import VideoFrameOut, VideoSessionConfig
    from metamorph_engine.video.joyai import VIDEO_MAX_INFLIGHT_CHUNKS, JoyAIVideoSession

    assert VIDEO_MAX_INFLIGHT_CHUNKS == 2

    i420 = np.zeros((24, 16), dtype=np.uint8)
    partial = SimpleNamespace(
        jpegs=[i420],
        source_metas=[{"pts_us": 1000}],
        valid_count=1,
        _metamorph_partial=True,
        _metamorph_continuation=False,
    )
    continuation = SimpleNamespace(
        jpegs=[i420, i420],
        source_metas=[{"pts_us": 2000}, {"pts_us": 3000}],
        valid_count=2,
        _metamorph_partial=False,
        _metamorph_continuation=True,
    )
    whole = SimpleNamespace(
        jpegs=[i420, i420],
        source_metas=[{"pts_us": 4000}, {"pts_us": 5000}],
        valid_count=2,
    )
    queue_items = [partial, continuation, whole]

    class _FakeInnerSession:
        def wait_async_result(self, timeout: float = 0.05):
            del timeout
            return queue_items.pop(0) if queue_items else None

        def _drain_async_results(self):
            items = list(queue_items)
            queue_items.clear()
            return items

    sess: Any = object.__new__(JoyAIVideoSession)
    sess._lock = threading.Lock()
    sess._session = _FakeInnerSession()
    sess._config = VideoSessionConfig(width=16, height=16, fps=30)
    sess._out_seq = 0

    emitted: list[VideoFrameOut] = []
    for _ in range(3):
        sess.poll_outputs_stream(emitted.append, timeout=0.01)

    assert len(emitted) == 5
    # Partial frame 0: START_OF_CHUNK only (not END_OF_CHUNK)
    assert bool(emitted[0].flags & FrameFlags.START_OF_CHUNK) is True
    assert bool(emitted[0].flags & FrameFlags.END_OF_CHUNK) is False
    # Continuation frames 1..2: no START_OF_CHUNK; END_OF_CHUNK only on last frame
    assert bool(emitted[1].flags & FrameFlags.START_OF_CHUNK) is False
    assert bool(emitted[1].flags & FrameFlags.END_OF_CHUNK) is False
    assert bool(emitted[2].flags & FrameFlags.START_OF_CHUNK) is False
    assert bool(emitted[2].flags & FrameFlags.END_OF_CHUNK) is True
    # Whole chunk frames 3..4: START_OF_CHUNK on first, END_OF_CHUNK on last
    assert bool(emitted[3].flags & FrameFlags.START_OF_CHUNK) is True
    assert bool(emitted[3].flags & FrameFlags.END_OF_CHUNK) is False
    assert bool(emitted[4].flags & FrameFlags.START_OF_CHUNK) is False
    assert bool(emitted[4].flags & FrameFlags.END_OF_CHUNK) is True


def test_video_accel_frame0_streaming_and_partial_aware_inflight_accounting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Patched streaming session emits frame 0 before packing rest & preserves inflight_chunks."""
    import builtins
    import contextlib
    import queue
    import sys
    import types
    from dataclasses import dataclass

    import numpy as np
    from metamorph_engine.video import accel as video_accel

    @dataclass
    class _FakeResult:
        jpegs: list[object]
        profile: dict[str, builtins.float]
        source_metas: list[object]
        elapsed: builtins.float
        valid_count: int | None = None

    @dataclass
    class _FakeJob:
        chunk_idx: int
        source_frames: list[object]
        source_metas: list[object]
        profile: dict[str, builtins.float]
        total_started: builtins.float
        valid_count: int | None = None

    @dataclass
    class _FakeDecoded:
        job: _FakeJob
        decoded_pixels: object
        ready_event: object = None

    class _FakeSess:
        def _denoise_chunk_graph(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs

        def _dit_worker(self) -> None:
            return None

        def _decode_worker(self) -> None:
            return None

        def _pseudo_worker(self) -> None:
            return None

        def _postprocess_worker(self) -> None:
            return None

        def _drain_async_results(self) -> list[Any]:
            return []

        def wait_async_result(self, timeout: builtins.float = 0.05) -> Any:
            del timeout
            return None

        def request_stop(self) -> None:
            return None

    fake_stream_mod = types.SimpleNamespace(
        JoyOmniV2VStreamingSession=_FakeSess,
        StreamingChunkResult=_FakeResult,
        GRAPH_WINDOW_CHUNKS=3,
        graph_env_enabled=lambda: True,
        _consume_on_current_stream=lambda _ev, _t: None,
        _module_device=lambda _m: SimpleNamespace(type="cpu"),
        _record_ready_event=lambda _s: None,
    )

    class _FakePixels:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr
            self.dtype = "float32"

        @property
        def shape(self) -> tuple[int, ...]:
            return self._arr.shape

        def to(self, *args: Any, **kwargs: Any) -> _FakePixels:
            del args, kwargs
            return self

        def __getitem__(self, item: Any) -> _FakePixels:
            return _FakePixels(self._arr[item])

        def _op(self, other: Any, fn: Any) -> _FakePixels:
            rhs = other._arr if isinstance(other, _FakePixels) else other
            return _FakePixels(fn(self._arr, rhs))

        def __add__(self, other: Any) -> _FakePixels:
            return self._op(other, np.add)

        def __radd__(self, other: Any) -> _FakePixels:
            return self._op(other, np.add)

        def __sub__(self, other: Any) -> _FakePixels:
            return self._op(other, np.subtract)

        def __mul__(self, other: Any) -> _FakePixels:
            return self._op(other, np.multiply)

        def __rmul__(self, other: Any) -> _FakePixels:
            return self._op(other, np.multiply)

        def mul(self, v: builtins.float) -> _FakePixels:
            return _FakePixels(self._arr * v)

        def add_(self, v: builtins.float) -> _FakePixels:
            self._arr = self._arr + v
            return self

        def clamp_(self, lo: builtins.float, hi: builtins.float) -> _FakePixels:
            self._arr = np.clip(self._arr, lo, hi)
            return self

        def mul_(self, v: builtins.float) -> _FakePixels:
            self._arr = self._arr * v
            return self

        def permute(self, *dims: int) -> _FakePixels:
            return _FakePixels(self._arr.transpose(*dims))

        def float(self) -> _FakePixels:
            return self

        def round(self) -> _FakePixels:
            return _FakePixels(np.round(self._arr))

        def clamp(self, lo: builtins.float, hi: builtins.float) -> _FakePixels:
            return _FakePixels(np.clip(self._arr, lo, hi))

        def unsqueeze(self, dim: int) -> _FakePixels:
            return _FakePixels(np.expand_dims(self._arr, axis=dim))

        def squeeze(self, dim: int) -> _FakePixels:
            return _FakePixels(np.squeeze(self._arr, axis=dim))

        def reshape(self, *shape: int) -> _FakePixels:
            return _FakePixels(self._arr.reshape(*shape))

        def cpu(self) -> _FakePixels:
            return self

        def numpy(self) -> np.ndarray:
            return self._arr.astype(np.uint8, copy=False)

    def _fake_avg_pool2d(x: _FakePixels, kernel_size: int = 2, stride: int = 2) -> _FakePixels:
        del kernel_size, stride
        arr = x._arr
        return _FakePixels(arr[:, :, ::2, ::2])

    def _fake_cat(items: list[_FakePixels], dim: int = 0) -> _FakePixels:
        return _FakePixels(np.concatenate([i._arr for i in items], axis=dim))

    fake_torch = types.SimpleNamespace(
        device=lambda d: SimpleNamespace(type="cpu" if str(d) == "cpu" else "cuda"),
        float32="float32",
        float16="float16",
        bfloat16="bfloat16",
        uint8="uint8",
        no_grad=contextlib.nullcontext,
        cat=_fake_cat,
        is_tensor=lambda _x: False,
        nn=types.SimpleNamespace(functional=types.SimpleNamespace(avg_pool2d=_fake_avg_pool2d)),
        cuda=types.SimpleNamespace(is_available=lambda: False),
    )

    monkeypatch.setitem(sys.modules, "xvideo.serving.joyomni_streaming", fake_stream_mod)
    video_accel._patch_streaming_session(fake_torch, upscaler=None)

    # Exercise patched _postprocess_worker + partial-aware wait_async_result / _drain_async_results
    sess: Any = _FakeSess()
    sess.postprocess_device = "cpu"
    sess._post_stream = None
    sess._postprocess_queue = queue.Queue()
    sess._result_queue = queue.Queue()
    sess.settings = SimpleNamespace(output_codec="h264")
    sess.runtime = SimpleNamespace(lossless_output=False)
    counters: dict[str, int] = {"returned_results": 0, "postprocessed_chunks": 0}
    sess._set_debug_state = lambda *_a, **_kw: None
    sess._record_queue_wait = lambda *_a, **_kw: None
    sess._finish_chunk_profile = lambda *_a, **_kw: None
    sess._log_chunk_profile = lambda *_a, **_kw: None
    sess._raise_worker_error_if_needed = lambda: None
    sess._set_worker_error = lambda exc: (_ for _ in ()).throw(exc)
    sess._align_source_metas = lambda metas, n: list(metas)[:n]
    sess._queue_get = lambda q: q.get()
    sess._queue_put = lambda q, item: q.put(item)
    sess._inc_debug_counter = lambda k, n=1: counters.__setitem__(k, counters.get(k, 0) + n)

    job = _FakeJob(
        chunk_idx=1,
        source_frames=[None] * 4,
        source_metas=[(i, i * 33333) for i in range(4)],
        profile={},
        total_started=0.0,
        valid_count=4,
    )
    pixels = _FakePixels(np.zeros((1, 3, 4, 8, 8), dtype=np.float32))
    sess._postprocess_queue.put(_FakeDecoded(job=job, decoded_pixels=pixels))
    sess._postprocess_queue.put(None)

    sess._postprocess_worker()

    first = sess.wait_async_result(timeout=0.1)
    assert first is not None
    assert getattr(first, "_metamorph_partial", False) is True
    assert len(first.jpegs) == 1
    # Partial frame 0 MUST NOT decrement inflight_chunks (returned_results stays 0)
    assert counters["returned_results"] == 0

    rest = sess._drain_async_results()
    assert len(rest) == 1
    assert getattr(rest[0], "_metamorph_partial", False) is False
    assert getattr(rest[0], "_metamorph_continuation", False) is True
    assert len(rest[0].jpegs) == 3
    # Final continuation increments returned_results exactly once
    assert counters["returned_results"] == 1
    assert counters["postprocessed_chunks"] == 1


def test_bt709_egress_packing_roundtrips_skin_and_foliage_colors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Egress `_pack_h264_decoded` uses ITU-R BT.709 limited-range matching ingress."""
    import builtins
    import contextlib
    import sys
    import types

    import numpy as np
    from metamorph_engine.video import accel as video_accel

    class _Arr:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr
            self.dtype = "float32"

        @property
        def shape(self) -> tuple[int, ...]:
            return self._arr.shape

        def to(self, *args: Any, **kwargs: Any) -> _Arr:
            del args, kwargs
            return self

        def __getitem__(self, item: Any) -> _Arr:
            return _Arr(self._arr[item])

        def _op(self, other: Any, fn: Any) -> _Arr:
            rhs = other._arr if isinstance(other, _Arr) else other
            return _Arr(fn(self._arr, rhs))

        def __add__(self, other: Any) -> _Arr:
            return self._op(other, np.add)

        def __radd__(self, other: Any) -> _Arr:
            return self._op(other, np.add)

        def __sub__(self, other: Any) -> _Arr:
            return self._op(other, np.subtract)

        def __mul__(self, other: Any) -> _Arr:
            return self._op(other, np.multiply)

        def __rmul__(self, other: Any) -> _Arr:
            return self._op(other, np.multiply)

        def mul(self, v: builtins.float) -> _Arr:
            return _Arr(self._arr * v)

        def add_(self, v: builtins.float) -> _Arr:
            self._arr = self._arr + v
            return self

        def clamp_(self, lo: builtins.float, hi: builtins.float) -> _Arr:
            self._arr = np.clip(self._arr, lo, hi)
            return self

        def mul_(self, v: builtins.float) -> _Arr:
            self._arr = self._arr * v
            return self

        def permute(self, *dims: int) -> _Arr:
            return _Arr(self._arr.transpose(*dims))

        def float(self) -> _Arr:
            return self

        def round(self) -> _Arr:
            return _Arr(np.round(self._arr))

        def clamp(self, lo: builtins.float, hi: builtins.float) -> _Arr:
            return _Arr(np.clip(self._arr, lo, hi))

        def reshape(self, *shape: int) -> _Arr:
            return _Arr(self._arr.reshape(*shape))

        def cpu(self) -> _Arr:
            return self

        def numpy(self) -> np.ndarray:
            return self._arr.astype(np.uint8, copy=False)

    class _DummySess:
        pass

    fake_stream_mod = types.SimpleNamespace(
        JoyOmniV2VStreamingSession=_DummySess,
        StreamingChunkResult=SimpleNamespace,
        GRAPH_WINDOW_CHUNKS=3,
        graph_env_enabled=lambda: True,
        _consume_on_current_stream=lambda _ev, _t: None,
        _module_device=lambda _m: SimpleNamespace(type="cpu"),
        _record_ready_event=lambda _s: None,
    )
    fake_torch = types.SimpleNamespace(
        device=lambda d: SimpleNamespace(type="cpu" if str(d) == "cpu" else "cuda"),
        float32="float32",
        float16="float16",
        bfloat16="bfloat16",
        uint8="uint8",
        no_grad=contextlib.nullcontext,
        empty=lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("no pinned mem in fake")),
        cat=lambda items, dim=0: _Arr(np.concatenate([i._arr for i in items], axis=dim)),
        is_tensor=lambda _x: False,
        nn=types.SimpleNamespace(
            functional=types.SimpleNamespace(
                avg_pool2d=lambda x, kernel_size=2, stride=2: _Arr(x._arr[:, :, ::2, ::2])
            )
        ),
        cuda=types.SimpleNamespace(is_available=lambda: False),
    )

    monkeypatch.setitem(sys.modules, "xvideo.serving.joyomni_streaming", fake_stream_mod)
    video_accel._patch_streaming_session(fake_torch, upscaler=None)

    sess: Any = _DummySess()
    sess.postprocess_device = "cpu"
    sess.settings = SimpleNamespace(output_codec="h264")
    sess.runtime = SimpleNamespace(lossless_output=False)

    # Test skin tone (210, 155, 120) and outdoor green foliage (60, 175, 55)
    for rgb_expected in ((210.0, 155.0, 120.0), (60.0, 175.0, 55.0)):
        pixels = np.zeros((1, 3, 1, 4, 4), dtype=np.float32)
        for ch, val in enumerate(rgb_expected):
            pixels[0, ch] = val / 127.5 - 1.0
        packed = sess._pack_decoded_pixels(_Arr(pixels), chunk_idx=0)
        planes = packed[0].planes
        y_val = float(planes[0, 0])
        u_val = float(planes[4, 0])
        v_val = float(planes[5, 0])
        # Decode using exact ITU-R BT.709 limited-range inverse (matches ingress).
        y_c = (y_val - 16.0) * (255.0 / 219.0)
        cb = (u_val - 128.0) * (255.0 / 224.0)
        cr = (v_val - 128.0) * (255.0 / 224.0)
        r_rec = np.clip(y_c + 1.5748 * cr, 0.0, 255.0)
        g_rec = np.clip(y_c - 0.187324 * cb - 0.468124 * cr, 0.0, 255.0)
        b_rec = np.clip(y_c + 1.8556 * cb, 0.0, 255.0)
        assert abs(r_rec - rgb_expected[0]) <= 2.5
        assert abs(g_rec - rgb_expected[1]) <= 2.5
        assert abs(b_rec - rgb_expected[2]) <= 2.5

    # Verify CUDA path also casts to float32 before BT.709 RGB->YUV packing (never BF16 banding)
    cuda_float_calls: list[str] = []

    class _CudaBf16Arr(_Arr):
        def __init__(self, arr: np.ndarray, dtype: str = "bfloat16") -> None:
            super().__init__(arr)
            self.dtype = dtype

        def to(self, *args: Any, **kwargs: Any) -> _CudaBf16Arr:
            dt = kwargs.get("dtype", args[0] if args else None)
            if dt in ("float32", "float16", "bfloat16", "uint8"):
                return _CudaBf16Arr(self._arr, dtype=str(dt))
            return self

        def float(self) -> _CudaBf16Arr:
            cuda_float_calls.append(self.dtype)
            return _CudaBf16Arr(self._arr, dtype="float32")

        def mul(self, v: builtins.float) -> _CudaBf16Arr:
            return _CudaBf16Arr(self._arr * v, dtype=self.dtype)

        def permute(self, *dims: int) -> _CudaBf16Arr:
            return _CudaBf16Arr(self._arr.transpose(*dims), dtype=self.dtype)

        def __getitem__(self, item: Any) -> _CudaBf16Arr:
            return _CudaBf16Arr(self._arr[item], dtype=self.dtype)

    sess_cuda: Any = _DummySess()
    sess_cuda.postprocess_device = "cuda"
    sess_cuda.settings = SimpleNamespace(output_codec="h264")
    sess_cuda.runtime = SimpleNamespace(lossless_output=False)
    cuda_pixels = np.full((1, 3, 1, 4, 4), 0.5, dtype=np.float32)
    sess_cuda._pack_decoded_pixels(_CudaBf16Arr(cuda_pixels, dtype="bfloat16"), chunk_idx=0)
    assert "bfloat16" in cuda_float_calls


def test_apply_scheduler_shift_and_startup_settle_gate() -> None:
    """Scheduler shift=5.159 is no-op on default; overrides preserve kwargs & clear graphs."""
    import numpy as np
    from metamorph_engine.video.base import VideoFrameIn, VideoSessionConfig
    from metamorph_engine.video.joyai import JoyAIVideoSession, _apply_scheduler_shift

    class _FakeScheduler:
        def __init__(
            self,
            *,
            num_train_timesteps: int = 1000,
            shift: float = 5.159,
            reverse: bool = True,
            solver: str = "euler",
        ) -> None:
            self.config = SimpleNamespace(
                num_train_timesteps=num_train_timesteps,
                shift=shift,
                reverse=reverse,
                solver=solver,
            )

    rt = SimpleNamespace(
        pipeline=SimpleNamespace(scheduler=_FakeScheduler(shift=5.159)),
        graph_runners={"old-key": object()},
    )
    # Default 5.159 hits early no-op return and preserves graph_runners
    assert _apply_scheduler_shift(rt, 5.159) is False
    assert len(rt.graph_runners) == 1

    # Custom override rebuilds scheduler preserving reverse/solver and clears graph_runners
    assert _apply_scheduler_shift(rt, 3.5) is True
    assert rt.pipeline.scheduler.config.shift == pytest.approx(3.5)
    assert rt.pipeline.scheduler.config.reverse is True
    assert rt.pipeline.scheduler.config.solver == "euler"
    assert rt.graph_runners == {}
    # No-op when shift already matches
    assert _apply_scheduler_shift(rt, 3.5) is False

    # Startup settle gate drops initial N frames silently (emit=False), then accepts clean chunk 0
    pushed: list[Any] = []

    class _FakeInner:
        def inflight_chunks(self) -> int:
            return 0

        def push_frame(self, img: Any, *, frame_meta: Any, drain_results: bool = False) -> None:
            del drain_results
            pushed.append((img, frame_meta))

    sess: Any = object.__new__(JoyAIVideoSession)
    sess._lock = threading.Lock()
    sess._pipeline = SimpleNamespace(infer_lock=threading.Lock())
    sess._session = _FakeInner()
    sess._config = VideoSessionConfig(width=16, height=16, fps=24, settle_frames=3)
    sess._settle_target = 3
    sess._settle_seen = 0
    sess._settle_t0 = None
    sess._settled = False

    frame = VideoFrameIn(
        i420=np.zeros((24, 16), dtype=np.uint8), width=16, height=16, seq=1, pts_us=0
    )
    for seq in range(1, 4):
        evt = sess.push_frame(
            VideoFrameIn(i420=frame.i420, width=16, height=16, seq=seq, pts_us=seq * 41667)
        )
        assert evt is not None
        assert evt.reason == "settling"
        assert evt.frame_accepted is False
        assert evt.emit is False
    assert pushed == []

    # 4th frame clears settle gate and feeds JoyAI chunk 0 cleanly
    evt_ok = sess.push_frame(
        VideoFrameIn(i420=frame.i420, width=16, height=16, seq=4, pts_us=4 * 41667)
    )
    assert evt_ok is None
    assert len(pushed) == 1
    assert pushed[0][1]["seq"] == 4
