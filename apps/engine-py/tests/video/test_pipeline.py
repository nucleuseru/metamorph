"""Functional tests for video compile cache archiving and spatial framing helpers."""

from __future__ import annotations

import threading
from fractions import Fraction
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from metamorph_engine.video.accel import _CpuI420Chunk
from metamorph_engine.video.cache import (
    _CACHE_MODE_MARKER,
    _configure_and_seed_compile_cache,
    _pack_and_upload_compile_cache,
    _resolve_video_compile_mode,
)
from metamorph_engine.video.codecs import _DlpackTensorAdapter, _H264Encoder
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

    # Exact aspect match is a no-op
    assert compute_aspect_crop_box(1280, 720, 1280, 720) == (0, 0, 720, 1280)

    with pytest.raises(ValueError, match="positive"):
        compute_aspect_crop_box(0, 480, 1280, 720)
    with pytest.raises(ValueError, match="positive"):
        compute_aspect_crop_box(840, 480, 1280, -1)


def test_h264_encoder_sets_time_base_framerate_and_monotonic_pts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_H264Encoder must set time_base, framerate, gop_size, and monotonic pts so VBV works."""
    created_contexts: list[Any] = []
    encoded_pts: list[int | None] = []

    class _FakePacket(bytes):
        is_keyframe: bool = True

    class _FakeVideoFrame:
        def __init__(self, arr: np.ndarray, fmt: str) -> None:
            self.arr = arr
            self.fmt = fmt
            self.pts: int | None = None

        @classmethod
        def from_ndarray(cls, arr: np.ndarray, format: str) -> _FakeVideoFrame:
            return cls(arr, format)

    class _FakeCodecContext:
        def __init__(self) -> None:
            self.width = 0
            self.height = 0
            self.pix_fmt = ""
            self.time_base: Fraction | None = None
            self.framerate: Fraction | None = None
            self.gop_size = 0
            self.bit_rate = 0
            self.thread_count = 0
            self.thread_type = ""
            self.options: dict[str, str] = {}
            self.opened = False

        @classmethod
        def create(cls, name: str, mode: str) -> _FakeCodecContext:
            assert name == "libx264"
            assert mode == "w"
            ctx = cls()
            created_contexts.append(ctx)
            return ctx

        def open(self) -> None:
            self.opened = True

        def encode(self, vframe: _FakeVideoFrame) -> list[_FakePacket]:
            encoded_pts.append(vframe.pts)
            pkt = _FakePacket(b"\x00\x00\x00\x01\x65fake")
            pkt.is_keyframe = vframe.pts == 0
            return [pkt]

    fake_av = SimpleNamespace(CodecContext=_FakeCodecContext, VideoFrame=_FakeVideoFrame)
    fake_cv2 = SimpleNamespace()

    def _fake_import_module(name: str) -> Any:
        if name == "av":
            return fake_av
        if name == "cv2":
            return fake_cv2
        raise ImportError(name)

    monkeypatch.setattr(
        "metamorph_engine.video.codecs.importlib.import_module", _fake_import_module
    )

    encoder = _H264Encoder(quality=75, bitrate=8_000_000, fps=24)
    frame = _CpuI420Chunk(
        planes=np.zeros((480 * 3 // 2, 840), dtype=np.uint8), width=840, height=480
    )

    pkts1 = encoder.encode_one(frame)
    pkts2 = encoder.encode_one(frame)

    assert len(created_contexts) == 1
    ctx = created_contexts[0]
    assert ctx.opened is True
    assert ctx.time_base == Fraction(1, 24)
    assert ctx.framerate == Fraction(24, 1)
    assert ctx.gop_size == 16
    assert ctx.bit_rate == 8_000_000
    assert "keyint=16:" in ctx.options["x264-params"]
    assert encoded_pts == [0, 1]
    assert pkts1[0][1] is True
    assert pkts2[0][1] is False


def test_dlpack_tensor_adapter_preserves_wrapper_across_contiguous() -> None:
    """PyNvVideoCodec calling .contiguous() must not unwrap _DlpackTensorAdapter."""
    received_streams: list[int | None] = []

    class _FakeTensor:
        def contiguous(self) -> _FakeTensor:
            return self

        def __dlpack__(self, *, stream: int | None = None) -> str:
            received_streams.append(stream)
            return "capsule"

        def __dlpack_device__(self) -> tuple[int, int]:
            return (2, 0)

    adapter = _DlpackTensorAdapter(_FakeTensor())
    unwrapped_attempt = adapter.contiguous().detach().cuda()
    assert unwrapped_attempt is adapter
    assert unwrapped_attempt.__dlpack__(12345) == "capsule"
    assert received_streams == [12345]


def test_joyai_runtime_hooks_and_patch_assets_present(monkeypatch: pytest.MonkeyPatch) -> None:
    """All restored video acceleration hooks run cleanly and patch/script assets exist."""
    from metamorph_engine.video import accel as video_accel

    called: list[str] = []
    for fn_name in (
        "_patch_sgl_fused_ops",
        "_patch_fp8_gelu_fusion",
        "_patch_dit_hot_loops",
        "_patch_graph_runner",
        "_patch_pipeline_latent_stats",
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

    video_accel.install_joyai_runtime_hooks(use_nvenc_pack=True, upscaler=None)
    assert called == [
        "_patch_sgl_fused_ops",
        "_patch_fp8_gelu_fusion",
        "_patch_dit_hot_loops",
        "_patch_graph_runner",
        "_patch_pipeline_latent_stats",
        "_patch_load_dit",
        "_patch_streaming_session",
    ]

    engine_root = Path(__file__).resolve().parents[2]
    assert (engine_root / "patches" / "joyomni_ops-broadcast-norm.patch").is_file()
    assert (engine_root / "scripts" / "quantize_dit_fp8.py").is_file()
