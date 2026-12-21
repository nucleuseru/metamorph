"""Functional tests for video compile cache archiving, runtime hooks, and spatial framing."""

from __future__ import annotations

import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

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
