"""Tests verifying JoyAI video pipeline wrapper, vendor contract, and CUDA graph sync."""

from __future__ import annotations

import ast
import builtins
import io
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from metamorph_engine_video.config import VideoEngineSettings
from metamorph_engine_video.pipelines.base import VideoFrameIn, VideoSessionConfig
from metamorph_engine_video.pipelines.video_joyai import JoyAIVideoPipeline, JoyAIVideoSession
from metamorph_shared.protocol import FrameFlags, VideoCodec
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[3]


def _make_module(name: str, **attrs: Any) -> Any:
    mod: Any = types.ModuleType(name)
    for key, val in attrs.items():
        setattr(mod, key, val)
    return mod


def _parse_ast(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _ast_class(tree: ast.Module, name: str) -> ast.ClassDef:
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    raise AssertionError(f"Class {name} not found")


def _ast_func(
    parent: ast.Module | ast.ClassDef,
    name: str,
) -> ast.FunctionDef | ast.AsyncFunctionDef:
    for node in parent.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    raise AssertionError(f"Function {name} not found")


def _arg_names(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    args = fn.args
    return {a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)}


def _class_field_names(cls_node: ast.ClassDef) -> set[str]:
    fields: set[str] = set()
    for node in cls_node.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            fields.add(node.target.id)
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    fields.add(tgt.id)
    return fields


def test_joyai_vendor_contract_matches_wrapper() -> None:
    """Verify upstream vendor/JoyAI-Video-Edit symbols/args match video_joyai.py."""
    serving_dir = REPO_ROOT / "vendor" / "JoyAI-Video-Edit" / "deploy" / "xvideo" / "serving"
    if not serving_dir.is_dir():
        pytest.skip("JoyAI-Video-Edit vendor submodule is not populated.")

    streaming_ast = _parse_ast(serving_dir / "joyomni_streaming.py")
    serve_ast = _parse_ast(serving_dir / "serve_joyomni_streaming.py")

    settings_cls = _ast_class(streaming_ast, "StreamingSettings")
    assert {
        "height",
        "width",
        "num_inference_steps",
        "seed",
        "max_temporal_ids",
        "freeze_kv_on_static",
        "static_diff_thresh",
        "profile_timings",
        "output_codec",
    }.issubset(_class_field_names(settings_cls))

    runtime_cls = _ast_class(streaming_ast, "JoyOmniRuntime")
    assert {
        "vae_ckpt",
        "text_encoder_ckpt",
        "device",
        "seed",
        "warmup_height",
        "warmup_width",
    }.issubset(_arg_names(_ast_func(runtime_cls, "load")))
    assert {"prompt", "settings", "ref_image"}.issubset(
        _arg_names(_ast_func(runtime_cls, "create_v2v_session"))
    )

    session_cls = _ast_class(streaming_ast, "JoyOmniV2VStreamingSession")
    assert {"frame", "frame_meta", "drain_results"}.issubset(
        _arg_names(_ast_func(session_cls, "push_frame"))
    )
    assert "timeout" in _arg_names(_ast_func(session_cls, "wait_async_result"))
    _ast_func(session_cls, "inflight_chunks")
    _ast_func(session_cls, "request_stop")
    assert "timeout" in _arg_names(_ast_func(session_cls, "close"))

    _ast_func(serve_ast, "_snap_to_align")


def test_joyai_pipeline_warmup_session_codecs_gates_backpressure_and_hotswap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify JoyAIVideoPipeline & JoyAIVideoSession wrap upstream runtime cleanly."""
    monkeypatch.setattr(sys, "path", list(sys.path))

    load_calls: list[dict[str, Any]] = []
    created_sessions: list[Any] = []

    @dataclass(frozen=True)
    class _StreamingSettings:
        height: int = 720
        width: int = 1248
        num_inference_steps: int = 2
        seed: int = 42
        max_temporal_ids: int | None = None
        freeze_kv_on_static: bool = True
        static_diff_thresh: float = 0.5
        profile_timings: bool = False
        output_codec: str = "mjpeg"

    class _FakeChunkResult:
        def __init__(
            self,
            *,
            jpegs: list[Any],
            source_metas: list[dict[str, Any]],
            valid_count: int | None = None,
        ) -> None:
            self.jpegs = jpegs
            self.source_metas = source_metas
            self.valid_count = valid_count

    class _FakeInnerSession:
        def __init__(self, prompt: str, settings: _StreamingSettings, ref_image: Any) -> None:
            self.prompt = prompt
            self.settings = settings
            self.ref_image = ref_image
            self.inflight = 0
            self.stopped = False
            self.closed = False
            self.flushed = False
            self.pushed: list[tuple[Image.Image, dict[str, Any] | None]] = []
            self.results: list[Any] = []
            self.raise_on_wait: BaseException | None = None
            created_sessions.append(self)

        def inflight_chunks(self) -> int:
            return self.inflight

        def push_frame(
            self,
            frame: Image.Image,
            frame_meta: dict[str, Any] | None = None,
            *,
            drain_results: bool = True,
        ) -> list[Any]:
            self.pushed.append((frame, frame_meta))
            return []

        def wait_async_result(self, timeout: float = 0.05) -> Any | None:
            if self.stopped:
                raise RuntimeError("streaming session stopped")
            if self.raise_on_wait is not None:
                raise self.raise_on_wait
            if self.results:
                return self.results.pop(0)
            return None

        def flush_pending(self) -> None:
            self.flushed = True

        def request_stop(self) -> None:
            self.stopped = True

        def close(self, timeout: float = 5.0) -> None:
            self.closed = True

    class _FakeRuntime:
        def __init__(self) -> None:
            self.pipeline = types.SimpleNamespace(
                vae=types.SimpleNamespace(stem=types.SimpleNamespace(stride=2))
            )
            self.output_quality = 60
            self.lossless_output = False

        @classmethod
        def load(cls, dit_ckpt: str | None, **kwargs: Any) -> _FakeRuntime:
            load_calls.append({"dit_ckpt": dit_ckpt, **kwargs})
            return cls()

        def create_v2v_session(
            self,
            prompt: str,
            *,
            settings: _StreamingSettings,
            ref_image: Any = None,
        ) -> _FakeInnerSession:
            return _FakeInnerSession(prompt, settings, ref_image)

    def _snap_to_align(val: int, align: int) -> int:
        return max(align, (val + align // 2) // align * align)

    fake_modules = {
        "xvideo": _make_module("xvideo"),
        "xvideo.inductor_autotune_fix": _make_module(
            "xvideo.inductor_autotune_fix",
            install=lambda: None,
        ),
        "xvideo.serving": _make_module("xvideo.serving"),
        "xvideo.serving.joyomni_streaming": _make_module(
            "xvideo.serving.joyomni_streaming",
            StreamingSettings=_StreamingSettings,
            JoyOmniRuntime=_FakeRuntime,
        ),
        "xvideo.serving.serve_joyomni_streaming": _make_module(
            "xvideo.serving.serve_joyomni_streaming",
            _snap_to_align=_snap_to_align,
        ),
    }
    for mod_name, mod_obj in fake_modules.items():
        monkeypatch.setitem(sys.modules, mod_name, mod_obj)

    model_dir = tmp_path / "models"
    (model_dir / "JoyAI-Video-Edit" / "dit").mkdir(parents=True)
    (model_dir / "JoyAI-Video-Edit" / "dit" / "joyai_video_edit_dit_1101_face++.pth").write_bytes(
        b"dit"
    )
    (model_dir / "JoyAI-Video-Edit" / "vae").mkdir(parents=True)
    (model_dir / "JoyAI-Video-Edit" / "vae" / "config.json").write_text("{}", encoding="utf-8")
    (model_dir / "MiMo-VL-7B-RL-2508").mkdir(parents=True)
    (model_dir / "MiMo-VL-7B-RL-2508" / "config.json").write_text("{}", encoding="utf-8")

    settings = VideoEngineSettings(
        warmup_on_startup=True,
        video_max_inflight_chunks=2,
        video_model_dir=str(model_dir),
        video_cache_dir=str(tmp_path / "cache"),
    )
    pipe = JoyAIVideoPipeline(settings)
    pipe.warmup()
    assert len(load_calls) == 1
    assert load_calls[0]["warmup_width"] == 840
    assert load_calls[0]["warmup_height"] == 480

    ref_img = Image.new("RGB", (32, 32), color=(255, 0, 0))
    cfg = VideoSessionConfig(
        prompt="Wear silver armor",
        input_codec="mjpeg",
        output_codec="mjpeg",
        width=841,
        height=479,
    )
    sess = pipe.create_session(cfg, ref_img)
    assert isinstance(sess, JoyAIVideoSession)
    inner1 = created_sessions[-1]
    assert inner1.prompt == "Wear silver armor"
    # stride=2 -> align=16 -> 841 snaps to 848, 479 snaps to 480
    assert inner1.settings.width == 848
    assert inner1.settings.height == 480

    buf = io.BytesIO()
    Image.new("RGB", (64, 48), color=(0, 255, 0)).save(buf, format="JPEG")
    jpg_bytes = buf.getvalue()

    # Verify backpressure drop
    inner1.inflight = 2
    evt_drop = sess.push_frame(
        VideoFrameIn(jpg_bytes, VideoCodec.MJPEG, seq=1, pts_us=180_000, flags=FrameFlags.NONE)
    )
    assert (
        evt_drop is not None
        and evt_drop.event_type == "dropped"
        and evt_drop.reason == "backpressure"
    )

    # Normal push
    inner1.inflight = 0
    evt_ok = sess.push_frame(
        VideoFrameIn(jpg_bytes, VideoCodec.MJPEG, seq=2, pts_us=200_000, flags=FrameFlags.NONE)
    )
    assert evt_ok is None
    assert len(inner1.pushed) == 1
    first_meta = inner1.pushed[0][1]
    assert first_meta is not None and first_meta["pts_us"] == 200_000

    # Poll MJPEG results with valid_count truncation
    inner1.results.append(
        _FakeChunkResult(
            jpegs=[b"\xff\xd8\xffa", b"\xff\xd8\xffb", b"\xff\xd8\xffpad"],
            source_metas=[{"pts_us": 200_000}, {"pts_us": 240_000}, {"pts_us": 280_000}],
            valid_count=2,
        )
    )
    mjpeg_outs = sess.poll_outputs(timeout=0.01)
    assert len(mjpeg_outs) == 2
    assert [f.pts_us for f in mjpeg_outs] == [200_000, 240_000]
    assert mjpeg_outs[-1].flags & FrameFlags.END_OF_CHUNK

    # Hot-swap config and verify replaced session's "stopped" error is swallowed cleanly
    sess.update_config(
        VideoSessionConfig(prompt="Cyberpunk cloak", input_codec="mjpeg", output_codec="mjpeg"),
        None,
    )
    assert inner1.stopped is True and inner1.closed is True
    inner2 = created_sessions[-1]
    assert inner2 is not inner1

    class _RaceSwapSession(_FakeInnerSession):
        def wait_async_result(self, timeout: float = 0.05) -> Any | None:
            sess._session = inner2
            raise RuntimeError("streaming session stopped")

    race_sess = _RaceSwapSession("old", _StreamingSettings(), None)
    sess._session = race_sess
    assert sess.poll_outputs(timeout=0.01) == []
    assert sess._session is inner2

    # Unexpected error on current active session must still propagate
    inner2.raise_on_wait = RuntimeError("unexpected cuda fault")
    with pytest.raises(RuntimeError, match="unexpected cuda fault"):
        sess.poll_outputs(timeout=0.01)
    inner2.raise_on_wait = None

    sess.close()
    assert inner2.stopped is True and inner2.closed is True


def test_joyai_compile_mode_resolution_and_model_auto_download(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Auto compile mode reuses seeded cache, and missing models trigger snapshot_download."""
    from metamorph_engine_video.pipelines.video_joyai import (
        _CACHE_MODE_MARKER,
        _configure_and_seed_compile_cache,
        _ensure_video_models_downloaded,
        _resolve_video_compile_mode,
    )

    local_cache = tmp_path / "local_cache"
    _configure_and_seed_compile_cache(local_cache, None)
    inductor_dir = local_cache / "torchinductor"

    # Cold empty cache -> fast default mode
    assert _resolve_video_compile_mode("auto", cache_dir=local_cache) == "default"
    assert _resolve_video_compile_mode("none", cache_dir=local_cache) == "none"

    # Seeded max-autotune cache -> reuses max-autotune-no-cudagraphs
    (inductor_dir / "kernel.bin").write_bytes(b"compiled")
    (local_cache / _CACHE_MODE_MARKER).write_text("max-autotune-no-cudagraphs\n", encoding="utf-8")
    assert (
        _resolve_video_compile_mode("auto", cache_dir=local_cache) == "max-autotune-no-cudagraphs"
    )

    # Missing models auto-download via huggingface_hub.snapshot_download
    downloaded: list[tuple[str, str]] = []

    def _fake_snapshot(*, repo_id: str, local_dir: str) -> str:
        downloaded.append((repo_id, local_dir))
        p = Path(local_dir)
        p.mkdir(parents=True, exist_ok=True)
        if "JoyAI" in repo_id:
            (p / "dit").mkdir(parents=True, exist_ok=True)
            (p / "dit" / "joyai_video_edit_dit_1101_face++.pth").write_bytes(b"dit")
            (p / "vae").mkdir(parents=True, exist_ok=True)
            (p / "vae" / "config.json").write_text("{}", encoding="utf-8")
        else:
            (p / "config.json").write_text("{}", encoding="utf-8")
        return local_dir

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        _make_module("huggingface_hub", snapshot_download=_fake_snapshot),
    )
    model_dir = tmp_path / "models"
    dit, vae, txt = _ensure_video_models_downloaded(
        model_dir, dit_ckpt=None, vae_ckpt=None, text_encoder_ckpt=None
    )
    assert Path(dit).is_file()
    assert Path(vae).is_dir()
    assert Path(txt).is_dir()
    assert {repo for repo, _ in downloaded} == {
        "jdopensource/JoyAI-Video-Edit",
        "XiaomiMiMo/MiMo-VL-7B-RL-2508",
    }

    # Verify allow_patterns is passed cleanly when snapshot_download supports it
    kw_calls: list[dict[str, Any]] = []

    def _kw_snapshot(
        *,
        repo_id: str,
        local_dir: str,
        allow_patterns: list[str] | None = None,
    ) -> str:
        kw_calls.append({"repo_id": repo_id, "allow_patterns": allow_patterns})
        return _fake_snapshot(repo_id=repo_id, local_dir=local_dir)

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        _make_module("huggingface_hub", snapshot_download=_kw_snapshot),
    )
    model_dir_kw = tmp_path / "models_kw"
    _ensure_video_models_downloaded(
        model_dir_kw, dit_ckpt=None, vae_ckpt=None, text_encoder_ckpt=None
    )
    joy_call = next(c for c in kw_calls if "JoyAI" in c["repo_id"])
    assert joy_call["allow_patterns"] == ["dit/joyai_video_edit_dit_1101_face++.pth", "vae/*"]

    # Second call skips download when weights already exist
    downloaded.clear()
    _ensure_video_models_downloaded(model_dir, dit_ckpt=None, vae_ckpt=None, text_encoder_ckpt=None)
    assert downloaded == []


def test_joyai_hooks_single_orientation_skip_ref_compile_and_eager_ref_encode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify compile hooks skip 49-shape dynamic warmup, portrait orientation, and double-wrap."""
    from metamorph_engine_video.pipelines.video_joyai import _patch_joyai_compile_and_warmup

    compile_calls: list[dict[str, Any]] = []
    decode_warmups: list[tuple[int, int]] = []
    encode_warmups: list[tuple[int, int]] = []
    dynamic_warmups: list[Any] = []
    full_warmups: list[tuple[int, int]] = []
    eager_encode_calls: list[str] = []

    class _FakeWeightData:
        def __init__(self) -> None:
            self.formats: list[Any] = []

        def to(self, **kw: Any) -> _FakeWeightData:
            self.formats.append(kw.get("memory_format"))
            return self

    class _FakeConv3d:
        def __init__(self) -> None:
            self.weight = types.SimpleNamespace(data=_FakeWeightData())

    class _FakeVAE:
        def __init__(self) -> None:
            self._conv = _FakeConv3d()

        def modules(self) -> list[Any]:
            return [self._conv]

        def _encode(self, x: Any) -> str:
            eager_encode_calls.append(f"eager:{x}")
            return f"lat:{x}"

        def _decode(self, z: Any) -> str:
            return f"dec:{z}"

    def _fake_compile(fn: Any, *, mode: str, dynamic: bool) -> Any:
        compile_calls.append({"fn": fn, "mode": mode, "dynamic": dynamic})

        def _compiled(x: Any) -> str:
            return f"compiled({mode},{dynamic}):{x}"

        return _compiled

    fake_torch = _make_module(
        "torch",
        nn=types.SimpleNamespace(Conv3d=_FakeConv3d),
        channels_last_3d="channels_last_3d",
        compile=_fake_compile,
    )
    fake_vae_mod = _make_module(
        "xvideo.models.vae.vae",
        DiagonalGaussianDistribution=lambda h: ("dist", h),
        EncoderOutput=lambda latent_dist: types.SimpleNamespace(latent_dist=latent_dist),
    )
    fake_vc = _make_module(
        "xvideo.models.vae.vae_compile",
        _configured=set(),
        _configured_encode=set(),
        _configured_encode_dynamic=set(),
        prep_input=lambda x: f"prep({x})",
        maybe_setup_decode=lambda vae: None,
        maybe_setup_encode=lambda vae: None,
        maybe_setup_encode_dynamic=lambda vae: None,
        encode_via_dynamic=lambda vae, x: "orig_dyn",
        warmup_decode=lambda vae, c, h, w, *a, **kw: decode_warmups.append((h, w)),
        warmup_encode=lambda vae, c, h, w, *a, **kw: encode_warmups.append((h, w)),
        warmup_encode_dynamic=lambda vae, c, hw, *a, **kw: dynamic_warmups.append(hw),
    )

    class _FakeRuntime:
        def warmup_full_pipeline(self, *, height: int = 720, width: int = 1248, **kw: Any) -> None:
            full_warmups.append((height, width))

    fake_streaming = _make_module("xvideo.serving.joyomni_streaming", JoyOmniRuntime=_FakeRuntime)

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "xvideo.models.vae.vae", fake_vae_mod)
    monkeypatch.setitem(sys.modules, "xvideo.models.vae.vae_compile", fake_vc)

    vae = _FakeVAE()
    rt = _FakeRuntime()

    with _patch_joyai_compile_and_warmup(
        streaming_mod=fake_streaming,
        compile_mode="default",
        warmup_height=480,
        warmup_width=840,
        warmup_both_orientations=False,
        skip_ref_image_compile=True,
    ):
        fake_vc.maybe_setup_decode(vae)
        fake_vc.maybe_setup_encode(vae)
        fake_vc.maybe_setup_encode_dynamic(vae)

        # Simulate upstream dual-orientation warmup loop
        for wh, ww in ((480, 840), (840, 480)):
            fake_vc.warmup_decode(vae, 16, wh // 16, ww // 16)
            fake_vc.warmup_encode(vae, 3, wh, ww)
            rt.warmup_full_pipeline(height=wh, width=ww)

        fake_vc.warmup_encode_dynamic(vae, 3, [(384, 1344)] * 49)

    # Compile mode must be "default" (only decode + encode, NEVER dynamic)
    assert len(compile_calls) == 2
    assert all(c["mode"] == "default" and c["dynamic"] is False for c in compile_calls)

    # Only landscape orientation ran; portrait orientation was skipped everywhere
    assert decode_warmups == [(30, 52)]
    assert encode_warmups == [(480, 840)]
    assert full_warmups == [(480, 840)]
    assert dynamic_warmups == []

    # Reference-image encode must run eager on the saved uncompiled _encode
    out = fake_vc.encode_via_dynamic(vae, "ref_img")
    assert eager_encode_calls == ["eager:prep(ref_img)"]
    assert out.latent_dist == ("dist", "lat:prep(ref_img)")


def test_joyai_session_drops_corrupt_jpeg_frame() -> None:
    """Corrupt JPEG payloads return VideoGateEvent(reason='invalid_frame') instead of crashing."""
    inner_calls: list[Any] = []

    class _InnerSess:
        def inflight_chunks(self) -> int:
            return 0

        def push_frame(self, image: Any, **kw: Any) -> None:
            inner_calls.append((image, kw))

    sess = object.__new__(JoyAIVideoSession)
    sess._pipeline = JoyAIVideoPipeline(VideoEngineSettings())
    sess._lock = __import__("threading").Lock()
    sess._session = _InnerSess()

    evt = sess.push_frame(
        VideoFrameIn(b"corrupt-jpeg", VideoCodec.MJPEG, seq=1, pts_us=1000, flags=FrameFlags.NONE)
    )
    assert evt is not None
    assert evt.event_type == "dropped"
    assert evt.reason == "invalid_frame"
    assert inner_calls == []


def test_joyai_warmup_supports_h264_and_profile_timings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify JoyAI warmup, profile_timings, and H.264 encode/decode path."""
    monkeypatch.setattr(sys, "path", list(sys.path))

    model_dir = tmp_path / "models"
    (model_dir / "JoyAI-Video-Edit" / "dit").mkdir(parents=True)
    (model_dir / "JoyAI-Video-Edit" / "dit" / "joyai_video_edit_dit_1101_face++.pth").write_bytes(
        b"dit"
    )
    (model_dir / "JoyAI-Video-Edit" / "vae").mkdir(parents=True)
    (model_dir / "JoyAI-Video-Edit" / "vae" / "config.json").write_text("{}", encoding="utf-8")
    (model_dir / "MiMo-VL-7B-RL-2508").mkdir(parents=True)
    (model_dir / "MiMo-VL-7B-RL-2508" / "config.json").write_text("{}", encoding="utf-8")

    class _FakeGraphRunner:
        def capture(self, *args: Any, **kwargs: Any) -> str:
            return "ok"

    @dataclass(frozen=True)
    class _StreamingSettings:
        height: int = 720
        width: int = 1248
        num_inference_steps: int = 2
        seed: int = 42
        max_temporal_ids: int | None = None
        freeze_kv_on_static: bool = True
        static_diff_thresh: float = 0.5
        profile_timings: bool = False
        output_codec: str = "mjpeg"

    created_settings: list[_StreamingSettings] = []
    pushed_images: list[Image.Image] = []

    class _FakeInnerSession:
        def __init__(self, settings: _StreamingSettings) -> None:
            self.settings = settings
            self.results: list[Any] = []
            created_settings.append(settings)

        def inflight_chunks(self) -> int:
            return 0

        def push_frame(self, frame: Image.Image, **_kwargs: Any) -> list[Any]:
            pushed_images.append(frame)
            return []

        def wait_async_result(self, timeout: float = 0.05) -> Any | None:
            return self.results.pop(0) if self.results else None

        def request_stop(self) -> None:
            pass

        def close(self, timeout: float = 5.0) -> None:
            pass

    class _FakeRuntime:
        def __init__(self) -> None:
            self.pipeline = types.SimpleNamespace(
                vae=types.SimpleNamespace(stem=types.SimpleNamespace(stride=2))
            )
            self.output_quality = 55
            self.lossless_output = False
            self.last_session: _FakeInnerSession | None = None

        @classmethod
        def load(cls, *_args: Any, **_kwargs: Any) -> _FakeRuntime:
            _FakeGraphRunner().capture()
            return cls()

        def create_v2v_session(self, prompt: str, *, settings: _StreamingSettings, **_kw: Any):
            self.last_session = _FakeInnerSession(settings)
            return self.last_session

    fake_modules = {
        "xvideo": _make_module("xvideo"),
        "xvideo.inductor_autotune_fix": _make_module(
            "xvideo.inductor_autotune_fix", install=lambda: None
        ),
        "xvideo.serving": _make_module("xvideo.serving"),
        "xvideo.serving.graph_runner": _make_module(
            "xvideo.serving.graph_runner", StreamingGraphRunner=_FakeGraphRunner
        ),
        "xvideo.serving.joyomni_streaming": _make_module(
            "xvideo.serving.joyomni_streaming",
            StreamingSettings=_StreamingSettings,
            JoyOmniRuntime=_FakeRuntime,
        ),
        "xvideo.serving.serve_joyomni_streaming": _make_module(
            "xvideo.serving.serve_joyomni_streaming",
            _snap_to_align=lambda v, a: max(a, (v + a // 2) // a * a),
        ),
    }
    for name, mod in fake_modules.items():
        monkeypatch.setitem(sys.modules, name, mod)

    import metamorph_engine_video.pipelines.video_joyai as vj

    monkeypatch.setattr(vj, "is_h264_codec_available", lambda: True)

    class _FakeH264Decoder:
        def decode_one(self, annexb_au: bytes) -> Image.Image | None:
            return Image.new("RGB", (64, 48), color=(10, 20, 30)) if annexb_au else None

        def reset(self) -> None:
            pass

    class _FakeH264Encoder:
        def __init__(self, quality: int = 55) -> None:
            self.quality = quality

        def set_quality(self, quality: int) -> None:
            self.quality = quality

        def encode(self, frames: list[np.ndarray]) -> list[tuple[bytes, bool]]:
            return [(b"\x00\x00\x00\x01\x65h264", i == 0) for i in range(len(frames))]

        def reset(self) -> None:
            pass

    monkeypatch.setattr(vj, "_H264Decoder", _FakeH264Decoder)
    monkeypatch.setattr(vj, "_H264Encoder", _FakeH264Encoder)

    settings = VideoEngineSettings(
        video_profile_timings=True,
        video_model_dir=str(model_dir),
        video_cache_dir=str(tmp_path / "cache"),
    )
    pipe = vj.JoyAIVideoPipeline(settings)
    pipe.warmup()

    cfg = VideoSessionConfig(
        prompt="test",
        input_codec="h264",
        output_codec="h264",
        profile_timings=True,
    )
    sess = pipe.create_session(cfg)
    assert created_settings[-1].profile_timings is True
    assert created_settings[-1].output_codec == "h264"

    # Empty AU (SPS/PPS waiting for IDR) is swallowed without error
    assert sess.push_frame(VideoFrameIn(b"", VideoCodec.H264_ANNEXB, seq=1, pts_us=1000)) is None
    assert len(pushed_images) == 0

    # Valid AU decodes and forwards to JoyAI session
    assert (
        sess.push_frame(
            VideoFrameIn(b"\x00\x00\x00\x01\x65slice", VideoCodec.H264_ANNEXB, seq=2, pts_us=2000)
        )
        is None
    )
    assert len(pushed_images) == 1

    # Output RGB ndarray chunk encodes into H.264 Annex-B packets
    inner = pipe.require_modules().runtime.last_session
    assert inner is not None
    inner.results.append(
        types.SimpleNamespace(
            jpegs=[np.zeros((48, 64, 3), dtype=np.uint8), np.zeros((48, 64, 3), dtype=np.uint8)],
            source_metas=[{"pts_us": 2000}, {"pts_us": 42000}],
            valid_count=2,
        )
    )
    outs = sess.poll_outputs(timeout=0.01)
    assert len(outs) == 2
    assert outs[0].codec == VideoCodec.H264_ANNEXB
    assert outs[0].flags & FrameFlags.KEYFRAME
    assert not (outs[1].flags & FrameFlags.KEYFRAME)
    assert outs[1].flags & FrameFlags.END_OF_CHUNK


def test_joyai_compile_cache_streams_tar_without_temp_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify compile cache download pipes bytes directly into tar --zstd stdin."""
    import subprocess as sp

    from metamorph_engine_video.pipelines.video_joyai import _configure_and_seed_compile_cache

    piped_bytes = bytearray()

    class _FakeStdin:
        closed = False

        def write(self, data: bytes) -> int:
            piped_bytes.extend(data)
            return len(data)

        def close(self) -> None:
            self.closed = True

    class _FakePopen:
        def __init__(self, cmd: list[str], **_kw: Any) -> None:
            assert cmd[:4] == ["tar", "--zstd", "-xf", "-"]
            self.stdin = _FakeStdin()
            self.stderr = io.BytesIO(b"")
            self.args = cmd

        def poll(self) -> int:
            return 0

        def wait(self) -> int:
            return 0

    class _FakeResp:
        def raise_for_status(self) -> None:
            pass

        def iter_bytes(self) -> Any:
            yield b"zstd-"
            yield b"payload"

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *_a: object) -> None:
            pass

    class _FakeClient:
        def __init__(self, **_kw: Any) -> None:
            pass

        def stream(self, method: str, url: str) -> _FakeResp:
            assert method == "GET" and url == "https://cdn.example.com/cache.tar.zst"
            return _FakeResp()

        def __enter__(self) -> _FakeClient:
            return self

        def __exit__(self, *_a: object) -> None:
            pass

    monkeypatch.setattr(sp, "Popen", _FakePopen)
    monkeypatch.setattr("httpx.Client", _FakeClient)
    assert (
        _configure_and_seed_compile_cache(
            tmp_path / "cache", "https://cdn.example.com/cache.tar.zst"
        )
        is True
    )
    assert bytes(piped_bytes) == b"zstd-payload"


def test_joyai_accel_hooks_broadcast_static_graph_and_latent_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify joyai_accel broadcast norm fallback, static graph runner, and cached stats."""
    from metamorph_engine_video.pipelines import joyai_accel

    calls: list[tuple[Any, ...]] = []
    tensor_calls = 0

    class _FakeArr:
        def __init__(self, data: np.ndarray) -> None:
            self.arr = np.asarray(data, dtype=np.float32)

        @property
        def shape(self) -> tuple[int, ...]:
            return self.arr.shape

        @property
        def dtype(self) -> Any:
            return np.float32

        @property
        def device(self) -> Any:
            return "cuda:0"

        def dim(self) -> int:
            return self.arr.ndim

        def reshape(self, *s: int) -> _FakeArr:
            return _FakeArr(self.arr.reshape(*s))

        def view(self, *s: int) -> _FakeArr:
            return _FakeArr(self.arr.reshape(*s))

        def unsqueeze(self, dim: int) -> _FakeArr:
            return _FakeArr(np.expand_dims(self.arr, axis=dim))

        def expand(self, *s: int) -> _FakeArr:
            return _FakeArr(np.broadcast_to(self.arr, s).copy())

        def contiguous(self) -> _FakeArr:
            return self

        def __sub__(self, other: _FakeArr) -> _FakeArr:
            return _FakeArr(self.arr - other.arr)

        def __truediv__(self, other: _FakeArr) -> _FakeArr:
            return _FakeArr(self.arr / other.arr)

        def __mul__(self, other: _FakeArr) -> _FakeArr:
            return _FakeArr(self.arr * other.arr)

        def __add__(self, other: _FakeArr) -> _FakeArr:
            return _FakeArr(self.arr + other.arr)

    fake_torch = _make_module(
        "torch",
        bfloat16=np.float32,
        float16=np.float16,
        float32=np.float32,
        uint8=np.uint8,
        long=np.int64,
        device=lambda d: types.SimpleNamespace(type="cpu" if "cpu" in str(d) else "cuda"),
        cuda=_make_module("torch.cuda", is_available=lambda: False),
        nn=_make_module("torch.nn", functional=_make_module("torch.nn.functional")),
        is_tensor=lambda _v: False,
        tensor=lambda vals, **_kw: (
            globals().setdefault("_tc", []),
            _FakeArr(np.asarray(vals, dtype=np.float32)),
        )[1],
    )

    def _counting_tensor(vals: Any, **_kw: Any) -> _FakeArr:
        nonlocal tensor_calls
        tensor_calls += 1
        return _FakeArr(np.asarray(vals, dtype=np.float32))

    fake_torch.tensor = _counting_tensor

    raise_on_broadcast = True

    def _norm_kernel(x_2d: Any, w: Any, b: Any, sc: Any, sh: Any, nt: str, eps: float) -> _FakeArr:
        del w, b, sh, nt, eps
        calls.append(sc.shape)
        if raise_on_broadcast and sc.shape[0] == 1:
            raise RuntimeError("scale rows must equal M")
        return _FakeArr(x_2d.arr + sc.arr)

    fake_sgl = _make_module(
        "xvideo.models.dit.sgl_fused_ops",
        _try_import=lambda: True,
        _FUSED_NORM_SCALE_SHIFT=_norm_kernel,
        fused_layernorm_modulate=lambda *_a, **_kw: None,
        fused_qk_norm_rope_3d=lambda q, k, *_a, **_kw: (q, k),
    )

    class _FakePipe:
        def __init__(self) -> None:
            self.vae = types.SimpleNamespace(
                config=types.SimpleNamespace(latents_mean=[1.0], latents_std=[2.0])
            )

        def normalize_latents(self, x: Any) -> Any:
            return x

        def denormalize_latents(self, x: Any) -> Any:
            return x

    fake_runner = types.SimpleNamespace(
        ready=True,
        bound_token=1,
        pool_dirty=False,
        last_graph_chunk=4,
        seed_calls=[],
        pos_calls=[],
        seed_prev1_only=lambda store, *, prev1_mem_id, prev1_pos: fake_runner.seed_calls.append(
            (prev1_mem_id, prev1_pos)
        ),
        set_positions=lambda cid: fake_runner.pos_calls.append(cid),
    )

    class _FakeStreamSess:
        chunk_size = 1
        _session_serial = 1
        ref_image_kv_prefilled = False
        settings = types.SimpleNamespace(
            max_temporal_ids=8, num_inference_steps=2, store_clean_self_only=True
        )
        runtime = types.SimpleNamespace(graph_runners={("k",): fake_runner})
        pipeline = types.SimpleNamespace(
            transformer=types.SimpleNamespace(_inference_kv_cache={"cond": {("clean", 2): {}}}),
            _kv_cache_memory_id=lambda kind, cid=None: (kind, cid),
        )

        def _graph_key(self) -> tuple[str, ...]:
            return ("k",)

        def _graph_runner_for_chunk(self, **_kw: Any) -> Any:
            return None

        def _pack_decoded_pixels(self, *_a: Any, **_kw: Any) -> list[Any]:
            return []

        def _resize_frame(self, f: Any) -> Any:
            return f

        def _frames_to_tensor(self, f: Any) -> Any:
            return f

        @staticmethod
        def _chunk_last_frame_gray(f: Any) -> Any:
            return None

        def _encode_streaming_prompt(self, f: Any) -> None:
            pass

    fake_mods = {
        "torch": fake_torch,
        "xvideo.models.dit.sgl_fused_ops": fake_sgl,
        "xvideo.models.pipeline": _make_module("xvideo.models.pipeline", Pipeline=_FakePipe),
        "xvideo.serving.joyomni_streaming": _make_module(
            "xvideo.serving.joyomni_streaming",
            JoyOmniV2VStreamingSession=_FakeStreamSess,
            GRAPH_WINDOW_CHUNKS=3,
            graph_env_enabled=lambda: True,
        ),
    }
    for name, mod in fake_mods.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(joyai_accel, "_BROADCAST_NORM_OK", None)

    joyai_accel.install_joyai_runtime_hooks(use_nvenc_pack=False)

    # Fallback probe triggers on RuntimeError and falls back to expanded (M, D)
    out = fake_sgl.fused_layernorm_modulate(
        _FakeArr(np.ones((1, 4, 8))),
        _FakeArr(np.zeros((1, 8))),
        _FakeArr(np.full((1, 8), 2.0)),
    )
    assert calls == [(1, 8), (4, 8)]
    assert out.shape == (1, 4, 8)
    # Subsequent call remembers probe failure and passes (4, 8) directly
    calls.clear()
    fake_sgl.fused_layernorm_modulate(
        _FakeArr(np.ones((1, 4, 8))),
        _FakeArr(np.zeros((1, 8))),
        _FakeArr(np.full((1, 8), 2.0)),
    )
    assert calls == [(4, 8)]

    # When broadcast kernel succeeds, passes (1, 8) without expansion
    calls.clear()
    raise_on_broadcast = False
    monkeypatch.setattr(joyai_accel, "_BROADCAST_NORM_OK", None)
    fake_sgl.fused_layernorm_modulate(
        _FakeArr(np.ones((1, 4, 8))),
        _FakeArr(np.zeros((1, 8))),
        _FakeArr(np.full((1, 8), 2.0)),
    )
    assert calls == [(1, 8)]

    # Static-scene window [0, anchor=2, chunk=5] uses CUDA graph + seed_prev1_only
    sess = _FakeStreamSess()
    got_runner = sess._graph_runner_for_chunk(
        chunk_idx=5, selected_chunk_ids=[0, 2, 5], gather_chunk_ids=[0, 4, 5]
    )
    assert got_runner is fake_runner
    assert fake_runner.seed_calls == [(("clean", 2), 4)]
    assert fake_runner.pos_calls == [5]

    # Pipeline latent stats cached across repeated calls
    pipe_obj = _FakePipe()
    pipe_obj.normalize_latents(_FakeArr(np.full((1, 1, 1, 1, 1), 5.0)))
    norm2 = pipe_obj.normalize_latents(_FakeArr(np.full((1, 1, 1, 1, 1), 7.0)))
    denorm = pipe_obj.denormalize_latents(norm2)
    assert tensor_calls == 2  # only mean and std created once!
    np.testing.assert_allclose(denorm.arr, 7.0)


def test_joyai_session_inplace_hotswap_and_h264_dpb_backpressure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify non-structural config updates stay in place and H.264 decodes before backpressure."""
    import metamorph_engine_video.pipelines.video_joyai as vj
    from metamorph_engine_video.config import VideoEngineSettings
    from metamorph_engine_video.pipelines.base import VideoFrameIn, VideoSessionConfig
    from metamorph_engine_video.pipelines.video_joyai import JoyAIVideoPipeline

    sessions: list[Any] = []
    decode_calls: list[bytes] = []
    encoder_qualities: list[int] = []

    class _InnerSess:
        def __init__(self, prompt: str, settings: Any, ref: Any) -> None:
            self.prompt = prompt
            self.settings = settings
            self.ref = ref
            self.inflight = 0
            self.pushed: list[Any] = []
            self.stopped = False
            self.closed = False
            sessions.append(self)

        def inflight_chunks(self) -> int:
            return self.inflight

        def push_frame(self, img: Any, **_kw: Any) -> list[Any]:
            self.pushed.append(img)
            return []

        def request_stop(self) -> None:
            self.stopped = True

        def close(self, timeout: float = 5.0) -> None:
            del timeout
            self.closed = True

    class _Rt:
        output_quality = 55
        lossless_output = False
        pipeline = types.SimpleNamespace(
            vae=types.SimpleNamespace(stem=types.SimpleNamespace(stride=2))
        )

        @classmethod
        def load(cls, *_a: Any, **_kw: Any) -> _Rt:
            return cls()

        def create_v2v_session(
            self,
            prompt: str,
            *,
            settings: Any,
            ref_image: Any = None,
        ) -> _InnerSess:
            return _InnerSess(prompt, settings, ref_image)

    monkeypatch.setitem(sys.modules, "xvideo", _make_module("xvideo"))
    monkeypatch.setitem(
        sys.modules,
        "xvideo.inductor_autotune_fix",
        _make_module("xvideo.inductor_autotune_fix", install=lambda: None),
    )
    monkeypatch.setitem(
        sys.modules,
        "xvideo.serving.joyomni_streaming",
        _make_module(
            "xvideo.serving.joyomni_streaming",
            StreamingSettings=lambda **kw: types.SimpleNamespace(**kw),
            JoyOmniRuntime=_Rt,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "xvideo.serving.serve_joyomni_streaming",
        _make_module("xvideo.serving.serve_joyomni_streaming", _snap_to_align=lambda v, _a: v),
    )
    monkeypatch.setattr(vj, "is_h264_codec_available", lambda: True)

    class _FakeDec:
        def decode_one(self, au: bytes) -> np.ndarray:
            decode_calls.append(au)
            return np.zeros((48, 64, 3), dtype=np.uint8)

        def reset(self) -> None:
            pass

    monkeypatch.setattr(vj, "_H264Decoder", _FakeDec)

    model_dir = tmp_path / "models"
    dit_dir = model_dir / "JoyAI-Video-Edit" / "dit"
    dit_dir.mkdir(parents=True)
    (dit_dir / "joyai_video_edit_dit_1101_face++.pth").write_bytes(b"d")
    (model_dir / "JoyAI-Video-Edit" / "vae").mkdir(parents=True)
    (model_dir / "JoyAI-Video-Edit" / "vae" / "config.json").write_text("{}", encoding="utf-8")
    (model_dir / "MiMo-VL-7B-RL-2508").mkdir(parents=True)
    (model_dir / "MiMo-VL-7B-RL-2508" / "config.json").write_text("{}", encoding="utf-8")

    pipe = JoyAIVideoPipeline(
        VideoEngineSettings(video_max_inflight_chunks=1, video_model_dir=str(model_dir))
    )
    pipe.warmup()
    base_cfg = VideoSessionConfig(
        prompt="initial",
        output_quality=55,
        freeze_kv_on_static=True,
        input_codec="h264",
        output_codec="h264",
    )
    sess = pipe.create_session(base_cfg, None)
    cast(Any, sess)._h264_encoder = types.SimpleNamespace(
        set_quality=lambda q: encoder_qualities.append(q),
        reset=lambda: None,
    )
    first_inner = sessions[-1]

    # Updating only output_quality and freeze_kv_on_static stays in place without closing session
    sess.update_config(
        VideoSessionConfig(
            prompt="initial",
            output_quality=85,
            freeze_kv_on_static=False,
            input_codec="h264",
            output_codec="h264",
        ),
        None,
    )
    assert first_inner.stopped is False and first_inner.closed is False
    assert len(sessions) == 1
    assert pipe.require_modules().runtime.output_quality == 85
    assert first_inner.settings.freeze_kv_on_static is False
    assert encoder_qualities == [85]

    # H.264 backpressure MUST still advance decoder state before returning dropped event
    first_inner.inflight = 1
    evt = sess.push_frame(
        VideoFrameIn(b"\x00\x00\x00\x01\x65idr", VideoCodec.H264_ANNEXB, seq=1, pts_us=1000)
    )
    assert decode_calls == [b"\x00\x00\x00\x01\x65idr"]
    assert evt is not None and evt.event_type == "dropped" and evt.reason == "backpressure"
    assert len(first_inner.pushed) == 0

    # Structural change (prompt) recreates the underlying streaming session
    sess.update_config(
        VideoSessionConfig(prompt="changed prompt", input_codec="h264", output_codec="h264"), None
    )
    assert first_inner.stopped is True and first_inner.closed is True
    assert len(sessions) == 2


def test_quantize_dit_fp8_state_dict_and_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify scripts/quantize_dit_fp8.py quantizes double-block linears & records metadata."""
    import importlib.util as iu

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "quantize_dit_fp8.py"
    spec = iu.spec_from_file_location("quantize_dit_fp8", script_path)
    assert spec is not None and spec.loader is not None
    q_mod = iu.module_from_spec(spec)
    spec.loader.exec_module(q_mod)

    class _QTensor:
        def __init__(self, arr: np.ndarray, dt: Any = np.float32) -> None:
            self.arr = np.asarray(arr, dtype=np.float32 if dt == "fp8" else dt)
            self._dt = dt

        def to(self, *_a: Any, dtype: Any = None, device: Any = None) -> _QTensor:
            del device
            if dtype == "fp8":
                return _QTensor(self.arr, "fp8")
            if dtype is not None:
                return _QTensor(self.arr.astype(dtype), dtype)
            return self

        def t(self) -> _QTensor:
            return _QTensor(self.arr.T, self._dt)

        def contiguous(self) -> _QTensor:
            return _QTensor(self.arr.copy(), self._dt)

        def abs(self) -> _QTensor:
            return _QTensor(np.abs(self.arr), self._dt)

        def amax(self, dim: int = 0) -> _QTensor:
            return _QTensor(np.amax(self.arr, axis=dim), self._dt)

        def clamp_min(self, val: builtins.float) -> _QTensor:
            return _QTensor(np.maximum(self.arr, val), self._dt)

        def clamp(self, lo: builtins.float, hi: builtins.float) -> _QTensor:
            return _QTensor(np.clip(self.arr, lo, hi), self._dt)

        def float(self) -> _QTensor:
            return _QTensor(self.arr.astype(np.float32), np.float32)

        def cpu(self) -> _QTensor:
            return self

        def unsqueeze(self, dim: int) -> _QTensor:
            return _QTensor(np.expand_dims(self.arr, axis=dim), self._dt)

        def is_floating_point(self) -> bool:
            return True

        def __truediv__(self, other: Any) -> _QTensor:
            rhs = other.arr if isinstance(other, _QTensor) else other
            return _QTensor(self.arr / rhs, self._dt)

    fake_torch = _make_module(
        "torch",
        bfloat16=np.float32,
        float32=np.float32,
        float8_e4m3fn="fp8",
        finfo=lambda _dt: types.SimpleNamespace(max=448.0),
        device=lambda d: d,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    w_qkv = np.array([[7.0, -3.5], [1.0, 2.0], [-7.0, 0.0]], dtype=np.float32)
    raw = {
        "model": {
            "transformer.double_blocks.0.img_attn_qkv.weight": _QTensor(w_qkv),
            "transformer.double_blocks.0.img_attn_qkv.bias": _QTensor(np.array([0.1, -0.2, 0.3])),
            "transformer.proj_out.weight": _QTensor(np.ones((2, 2), dtype=np.float32)),
        }
    }
    quantized, meta = q_mod.quantize_dit_state_dict(raw, fast_accum=True, device="cpu")
    assert meta["metamorph_fp8_format"] == "1"
    assert meta["metamorph_fp8_fast_accum"] == "1"
    assert meta["metamorph_fp8_qmax_w"] == "14.0"
    assert meta["metamorph_fp8_layers"] == "1"
    assert "double_blocks.0.img_attn_qkv.weight_fp8" in quantized
    assert "double_blocks.0.img_attn_qkv.weight_scale" in quantized
    assert quantized["double_blocks.0.img_attn_qkv.weight_fp8"].arr.shape == (3, 2)
    np.testing.assert_allclose(
        quantized["double_blocks.0.img_attn_qkv.weight_scale"].arr,
        np.array([7.0 / 14.0, 2.0 / 14.0, 7.0 / 14.0], dtype=np.float32),
    )
    assert "proj_out.weight" in quantized


def test_joyai_load_dit_pth_uses_meta_assign_and_stages_blocks_low_ram(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `.pth` load_dit builds on meta, assigns mmap tensors zero-copy, and stages blocks."""
    from metamorph_engine_video.pipelines.joyai_accel import _patch_load_dit

    ckpt = tmp_path / "joyai_dit.pth"
    ckpt.write_bytes(b"stub")

    load_calls: list[dict[str, Any]] = []
    meta_ctx_devices: list[str] = []
    model_init_devices: list[Any] = []
    assign_calls: list[tuple[dict[str, Any], bool, bool]] = []
    staged_children: list[tuple[str, str, Any]] = []
    staged_blocks: list[tuple[int, str, Any]] = []
    fp8_installed: list[tuple[int, str]] = []
    orig_called = False
    empty_cache_calls = 0

    class _DevCtx:
        def __init__(self, spec: str) -> None:
            self._spec = str(spec)
            self.type = "cuda" if "cuda" in self._spec else "cpu"

        def __enter__(self) -> None:
            meta_ctx_devices.append(self._spec)

        def __exit__(self, *_a: object) -> None:
            pass

    class _Child:
        def __init__(self, name: str) -> None:
            self.name = name

        def to(self, *, device: Any, dtype: Any) -> _Child:
            staged_children.append((self.name, device.type, dtype))
            return self

    class _Block:
        def __init__(self, idx: int) -> None:
            self.idx = idx

        def to(self, *, device: Any, dtype: Any) -> _Block:
            staged_blocks.append((self.idx, device.type, dtype))
            return self

    class _FakeDiT:
        def __init__(self, *, dtype: Any, device: Any, **_kw: Any) -> None:
            del dtype
            model_init_devices.append(device)
            self.proj_out = _Child("proj_out")
            self.double_blocks = [_Block(0), _Block(1)]

        def load_state_dict(
            self,
            sd: dict[str, Any],
            *,
            strict: bool = False,
            assign: bool = False,
        ) -> tuple[list[str], list[str]]:
            assign_calls.append((sd, strict, assign))
            return [], []

        def named_children(self) -> list[tuple[str, Any]]:
            return [("proj_out", self.proj_out), ("double_blocks", self.double_blocks)]

        def requires_grad_(self, flag: bool) -> _FakeDiT:
            assert flag is False
            return self

        def eval(self) -> _FakeDiT:
            return self

    def _fake_torch_load(
        path: str,
        *,
        map_location: str,
        weights_only: bool,
        mmap: bool = False,
    ) -> dict[str, Any]:
        load_calls.append(
            {"path": path, "map_location": map_location, "weights_only": weights_only, "mmap": mmap}
        )
        return {"model": {"transformer.proj_out.weight": "w0"}}

    def _inc_empty_cache() -> None:
        nonlocal empty_cache_calls
        empty_cache_calls += 1

    fake_torch = _make_module(
        "torch",
        device=lambda d: _DevCtx(d),
        load=_fake_torch_load,
        cuda=_make_module("torch.cuda", empty_cache=_inc_empty_cache),
    )

    def _orig_load_dit(*_a: Any, **_kw: Any) -> None:
        nonlocal orig_called
        orig_called = True

    models_mod = _make_module(
        "xvideo.models.models",
        Transformer3DModel=_FakeDiT,
        _arch_params=lambda cfg: cfg,
        load_dit=_orig_load_dit,
    )
    stream_mod = _make_module("xvideo.serving.joyomni_streaming", load_dit=_orig_load_dit)

    monkeypatch.setitem(sys.modules, "xvideo", _make_module("xvideo"))
    monkeypatch.setitem(
        sys.modules, "xvideo.lowvram", _make_module("xvideo.lowvram", low_vram_enabled=lambda: True)
    )
    monkeypatch.setitem(
        sys.modules,
        "xvideo.models.pipeline",
        _make_module("xvideo.models.pipeline", PRECISION_TO_TYPE={"bf16": "bf16_dt"}),
    )
    monkeypatch.setitem(
        sys.modules,
        "xvideo.models.dit.dit",
        _make_module(
            "xvideo.models.dit.dit",
            _fp8_stream_wanted=lambda s: s in ("img", "txt"),
            _maybe_install_fp8_stream=lambda b, s: fp8_installed.append((b.idx, s)),
        ),
    )
    monkeypatch.setitem(sys.modules, "xvideo.models.models", models_mod)
    monkeypatch.setitem(sys.modules, "xvideo.serving.joyomni_streaming", stream_mod)

    _patch_load_dit(fake_torch)
    cfg = types.SimpleNamespace(dit_ckpt=str(ckpt), dit_precision="bf16", dit_arch_config={})
    models_mod.load_dit(cfg, "cuda:0")

    assert orig_called is False
    assert load_calls == [
        {"path": str(ckpt), "map_location": "cpu", "weights_only": True, "mmap": True}
    ]
    assert meta_ctx_devices == ["meta"]
    assert model_init_devices == ["meta"]
    assert len(assign_calls) == 1
    assigned_sd, strict_flag, assign_flag = assign_calls[0]
    assert strict_flag is True and assign_flag is True
    assert "proj_out.weight" in assigned_sd
    assert staged_children == [("proj_out", "cuda", "bf16_dt")]
    assert staged_blocks == [(0, "cuda", "bf16_dt"), (1, "cuda", "bf16_dt")]
    assert fp8_installed == [(0, "img"), (0, "txt"), (1, "img"), (1, "txt")]
    assert empty_cache_calls == 1


def test_joyai_accel_audit_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify ring-buffer detach in seed_prev1_only and frame resizing in prompt/tensor hooks."""
    from metamorph_engine_video.pipelines import joyai_accel

    class _BufTensor:
        def __init__(self, arr: np.ndarray, ptr: int) -> None:
            self.arr = arr
            self._ptr = ptr

        @property
        def shape(self) -> tuple[int, ...]:
            return self.arr.shape

        @property
        def dtype(self) -> Any:
            return np.float32

        def untyped_storage(self) -> Any:
            return types.SimpleNamespace(data_ptr=lambda: self._ptr)

        def clone(self) -> _BufTensor:
            return _BufTensor(self.arr.copy(), self._ptr + 999)

        def to(self, *_a: Any, **_kw: Any) -> _BufTensor:
            return self

        def permute(self, *axes: int) -> _BufTensor:
            return _BufTensor(np.transpose(self.arr, axes), self._ptr)

        def unsqueeze(self, dim: int) -> _BufTensor:
            return _BufTensor(np.expand_dims(self.arr, axis=dim), self._ptr)

        def __truediv__(self, other: float) -> _BufTensor:
            return _BufTensor(self.arr / other, self._ptr)

        def __sub__(self, other: float) -> _BufTensor:
            return _BufTensor(self.arr - other, self._ptr)

    class _Ctx:
        def __enter__(self) -> None:
            pass

        def __exit__(self, *_a: object) -> None:
            pass

    fake_torch = _make_module(
        "torch",
        bfloat16=np.float32,
        float32=np.float32,
        uint8=np.uint8,
        no_grad=lambda: _Ctx(),
        is_tensor=lambda x: isinstance(x, _BufTensor),
        from_numpy=lambda arr: _BufTensor(np.asarray(arr), 10),
        device=lambda d: types.SimpleNamespace(type="cpu"),
        cuda=_make_module("torch.cuda", is_available=lambda: False),
        nn=_make_module("torch.nn", functional=_make_module("torch.nn.functional")),
    )

    class _FakeRunner:
        def __init__(self) -> None:
            self.prev1_off = 0
            self.chunk_tokens = 2
            self.pool_dirty = True
            self._metamorph_last_prev1_id = None
            self.pub_k = _BufTensor(np.full((1, 2, 4), 7.0, dtype=np.float32), ptr=12345)
            self.seeded: list[Any] = []

        def bind_session(self, *_a: Any) -> None:
            pass

        def seed_from_cache(self, *_a: Any, **_kw: Any) -> None:
            pass

        def _pos_freqs(self, pos: int) -> int:
            return pos

        def _seed_segment(self, store: dict[int, Any], *_a: Any) -> None:
            self.seeded.append(store[0]["key"])

    encode_prompt_images: list[Any] = []

    class _FakeStreamSess:
        settings = types.SimpleNamespace(width=8, height=4, max_sequence_length=16)
        cfg = types.SimpleNamespace(text_token_max_length=16)
        device = types.SimpleNamespace(type="cpu")
        prompt = "edit"

        def __init__(self) -> None:
            self.pipeline = types.SimpleNamespace(
                vae=types.SimpleNamespace(device=self.device),
                encode_prompt=lambda *, images, **_kw: (
                    encode_prompt_images.extend(images) or ("embeds", None)
                ),
            )
            self.streaming_cond_embeds = None

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(
        sys.modules,
        "xvideo.serving.graph_runner",
        _make_module("xvideo.serving.graph_runner", StreamingGraphRunner=_FakeRunner),
    )
    monkeypatch.setitem(
        sys.modules,
        "xvideo.serving.joyomni_streaming",
        _make_module(
            "xvideo.serving.joyomni_streaming",
            JoyOmniV2VStreamingSession=_FakeStreamSess,
            _module_device=lambda m: m.device,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "cv2",
        _make_module(
            "cv2",
            INTER_LINEAR=1,
            COLOR_YUV2RGB_I420=2,
            resize=lambda arr, sz, **_kw: np.zeros((sz[1], sz[0], 3), dtype=np.uint8),
            cvtColor=lambda _arr, _code: np.zeros((6, 12, 3), dtype=np.uint8),
        ),
    )

    joyai_accel._patch_graph_runner(fake_torch)
    joyai_accel._patch_streaming_session(fake_torch, use_nvenc_pack=False)

    # 1. Verify _seed_prev1_only detaches aliased pub_k/pub_v buffers before pub_k mutates
    runner = _FakeRunner()
    aliased_k = _BufTensor(runner.pub_k.arr, ptr=12345)
    aliased_v = _BufTensor(np.full((1, 2, 4), 5.0, dtype=np.float32), ptr=12345)
    scope_store: dict[Any, Any] = {("clean", 1): {0: {"key": aliased_k, "value": aliased_v}}}
    cast(Any, runner).seed_prev1_only(scope_store, prev1_mem_id=("clean", 1), prev1_pos=1)
    runner.pub_k.arr[:] = -1.0
    assert np.all(scope_store[("clean", 1)][0]["key"].arr == 7.0)
    assert scope_store[("clean", 1)][0]["key"]._ptr != runner.pub_k._ptr

    # 2. Verify _frames_to_tensor and _encode_streaming_prompt resize mismatched inputs
    sess = _FakeStreamSess()
    pil_big = Image.new("RGB", (16, 10), color=(10, 20, 30))
    tensor_out = cast(Any, sess)._frames_to_tensor([pil_big])
    assert tensor_out.shape == (1, 3, 1, 4, 8)

    cast(Any, sess)._encode_streaming_prompt(np.zeros((10, 16, 3), dtype=np.uint8))
    cast(Any, sess)._encode_streaming_prompt(
        joyai_accel._Yuv420Frame(i420=np.zeros((9, 12), dtype=np.uint8), width=12, height=6)
    )
    assert len(encode_prompt_images) == 2
    assert all(img.size == (8, 4) for img in encode_prompt_images)


def test_video_accel_audit_fixes_round2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify round-2 audit fixes across joyai_accel, video_joyai, and session codecs."""
    import metamorph_engine_video.pipelines.joyai_accel as joyai_accel
    import metamorph_engine_video.pipelines.video_joyai as vj
    from PIL import Image as PilImage

    # 1. seed_from_cache detaches aliased pub_k/pub_v on sink and prev1
    class _AliasT:
        def __init__(self, arr: np.ndarray, ptr: int) -> None:
            self.arr = arr
            self._ptr = ptr

        def untyped_storage(self) -> Any:
            return types.SimpleNamespace(data_ptr=lambda: self._ptr)

        def clone(self) -> _AliasT:
            return _AliasT(self.arr.copy(), self._ptr + 100)

    class _Runner:
        def __init__(self) -> None:
            self.prev1_off = 0
            self.chunk_tokens = 2
            self.pool_dirty = True
            self._metamorph_last_prev1_id = None
            self.pub_k = _AliasT(np.full((1, 2, 4), 3.0, dtype=np.float32), ptr=777)

        def bind_session(self, *_a: Any) -> None:
            pass

        def seed_from_cache(self, *_a: Any, **_kw: Any) -> None:
            pass

        def _pos_freqs(self, pos: int) -> int:
            return pos

        def _seed_segment(self, *_a: Any) -> None:
            pass

    monkeypatch.setitem(
        sys.modules,
        "xvideo.serving.graph_runner",
        _make_module("xvideo.serving.graph_runner", StreamingGraphRunner=_Runner),
    )
    joyai_accel._patch_graph_runner(types.SimpleNamespace())
    runner = _Runner()
    scope_store: dict[Any, Any] = {
        ("clean", 0): {
            0: {"key": _AliasT(np.ones((1, 2)), 777), "value": _AliasT(np.ones((1, 2)), 777)}
        },
        ("clean", 1): {
            0: {"key": _AliasT(np.ones((1, 2)), 777), "value": _AliasT(np.ones((1, 2)), 777)}
        },
    }
    runner.seed_from_cache(
        scope_store,
        sink_mem_id=("clean", 0),
        prev1_mem_id=("clean", 1),
        prev1_pos=1,
        ref_mem_id=None,
    )
    assert scope_store[("clean", 0)][0]["key"]._ptr != 777
    assert scope_store[("clean", 1)][0]["key"]._ptr != 777

    # 2. _decode_jpeg syncs CUDA stream and does not poison nvJPEG on a progressive frame
    sync_calls: list[Any] = []
    monkeypatch.setattr(vj, "_NVJPEG_DECODE_OK", None)
    monkeypatch.setattr(vj, "_NVJPEG_CONSECUTIVE_ERRORS", 0)

    class _FakeCudaImg:
        device = "cuda:0"

    decode_mode = "ok"

    def _tv_decode_jpeg(_buf: Any, mode: Any = None, device: Any = None) -> Any:
        del mode, device
        if decode_mode == "prog":
            raise RuntimeError("Progressive JPEG unsupported by nvJPEG")
        return _FakeCudaImg()

    fake_torch_j = _make_module(
        "torch",
        uint8=np.uint8,
        frombuffer=lambda b, dtype=None: b,
        cuda=_make_module(
            "torch.cuda",
            is_available=lambda: True,
            current_stream=lambda dev: types.SimpleNamespace(
                synchronize=lambda: sync_calls.append(dev)
            ),
        ),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch_j)
    monkeypatch.setitem(
        sys.modules,
        "torchvision.io",
        _make_module(
            "torchvision.io",
            ImageReadMode=types.SimpleNamespace(RGB="RGB"),
            decode_jpeg=_tv_decode_jpeg,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "cv2",
        _make_module(
            "cv2",
            IMREAD_COLOR=1,
            COLOR_BGR2RGB=2,
            imdecode=lambda _b, _f: np.zeros((4, 4, 3), dtype=np.uint8),
            cvtColor=lambda arr, _c: arr,
        ),
    )
    res_ok = vj._decode_jpeg(b"jpg1", use_nvjpeg=True)
    assert isinstance(res_ok, _FakeCudaImg)
    assert sync_calls == ["cuda:0"]

    decode_mode = "prog"
    res_prog = vj._decode_jpeg(b"prog", use_nvjpeg=True)
    assert isinstance(res_prog, np.ndarray)
    assert vj._NVJPEG_DECODE_OK is True  # Not poisoned on single progressive JPEG

    decode_mode = "ok"
    vj._decode_jpeg(b"jpg2", use_nvjpeg=True)
    assert vj._NVJPEG_CONSECUTIVE_ERRORS == 0

    # 3. _NvencH264Encoder EndEncode cleanup + partial-chunk libx264 fallback (no duplicate frames)
    end_encode_calls = 0

    class _FakeEncCtx:
        def Encode(self, tensor: Any) -> bytes:
            if getattr(tensor, "fail", False):
                raise RuntimeError("NVENC mid-chunk failure")
            return b"\x00\x00\x00\x01\x65idr"

        def EndEncode(self) -> None:
            nonlocal end_encode_calls
            end_encode_calls += 1

    monkeypatch.setitem(
        sys.modules,
        "PyNvVideoCodec",
        _make_module("PyNvVideoCodec", CreateEncoder=lambda **_kw: _FakeEncCtx()),
    )
    monkeypatch.setattr(vj, "is_nvenc_available", lambda: True)
    monkeypatch.setattr(vj, "is_h264_codec_available", lambda: True)

    nv_enc = vj._NvencH264Encoder(quality=60)
    ok_item = joyai_accel._GpuNv12Chunk(
        tensor=types.SimpleNamespace(device="cuda:0", fail=False), width=8, height=4, event=None
    )
    bad_item = joyai_accel._GpuNv12Chunk(
        tensor=types.SimpleNamespace(device="cuda:0", fail=True), width=8, height=4, event=None
    )
    fallback_items: list[Any] = []

    class _StubCpuEnc:
        def set_quality(self, _q: int) -> None:
            pass

        def reset(self) -> None:
            pass

        def encode_one(self, item: Any) -> list[tuple[bytes, bool]]:
            fallback_items.append(item)
            return [(b"\x00\x00\x00\x01\x65fb", True)]

    fake_sess_inner = types.SimpleNamespace(
        wait_async_result=lambda timeout=0.05: types.SimpleNamespace(
            jpegs=[ok_item, bad_item],
            source_metas=[{"pts_us": 1000}, {"pts_us": 2000}],
            valid_count=2,
        ),
        request_stop=lambda: None,
        close=lambda timeout=5.0: None,
    )
    vid_sess = object.__new__(vj.JoyAIVideoSession)
    vid_sess._pipeline = cast(
        Any,
        types.SimpleNamespace(
            settings=VideoEngineSettings(video_use_nvenc=True, video_session_close_timeout_s=1.0),
            require_modules=lambda: types.SimpleNamespace(
                runtime=types.SimpleNamespace(output_quality=60)
            ),
        ),
    )
    vid_sess._config = VideoSessionConfig(output_codec="h264", output_quality=60)
    vid_sess._raw_ref_image = None
    vid_sess._ref_image = None
    vid_sess._lock = vj.threading.Lock()
    vid_sess._decode_lock = vj.threading.Lock()
    vid_sess._encode_lock = vj.threading.Lock()
    vid_sess._h264_decoder = None
    vid_sess._h264_encoder = _StubCpuEnc()
    vid_sess._nvenc_encoder = nv_enc
    vid_sess._nvenc_failed = False
    vid_sess._output_codec = VideoCodec.H264_ANNEXB
    vid_sess._out_seq = 0
    vid_sess._session = fake_sess_inner

    emitted: list[Any] = []
    n_emitted = vid_sess.poll_outputs_stream(emitted.append, timeout=0.01)
    assert n_emitted == 2
    assert len(emitted) == 2
    assert len(fallback_items) == 1 and fallback_items[0] is bad_item
    assert end_encode_calls == 1  # close() called on NVENC failure fallback

    # 4. RGBA ref_image does not defeat in-place update_config
    rgba_ref = PilImage.new("RGBA", (8, 8), color=(10, 20, 30, 128))
    vid_sess._raw_ref_image = rgba_ref
    vid_sess._ref_image = rgba_ref.convert("RGB")
    vid_sess._config = VideoSessionConfig(prompt="p", output_codec="h264", output_quality=60)
    vid_sess._session = types.SimpleNamespace(
        settings=None,
        request_stop=lambda: (_ for _ in ()).throw(AssertionError("should update in place")),
    )
    vid_sess.update_config(
        VideoSessionConfig(prompt="p", output_codec="h264", output_quality=85),
        rgba_ref,
    )
    assert vid_sess._config.output_quality == 85

    # 5. _configure_and_seed_compile_cache drains large stderr without deadlocking
    class _FakeHttpResp:
        def raise_for_status(self) -> None:
            pass

        def iter_bytes(self) -> Any:
            yield b"payload"

        def __enter__(self) -> _FakeHttpResp:
            return self

        def __exit__(self, *_a: object) -> None:
            pass

    class _FakeHttpClient:
        def __init__(self, **_kw: Any) -> None:
            pass

        def stream(self, _m: str, _u: str) -> _FakeHttpResp:
            return _FakeHttpResp()

        def __enter__(self) -> _FakeHttpClient:
            return self

        def __exit__(self, *_a: object) -> None:
            pass

    class _FakeProc:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            self.args = ["tar"]
            self.stdin = io.BytesIO()
            self.stderr = io.BytesIO(b"warning\n" * 20000)

        def poll(self) -> int:
            return 0

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            return 0

    monkeypatch.setattr(vj.httpx, "Client", _FakeHttpClient)
    monkeypatch.setattr(vj.subprocess, "Popen", _FakeProc)
    cache_dir = tmp_path / "cache"
    assert vj._configure_and_seed_compile_cache(cache_dir, "https://example.com/c.tar.zst") is True


def test_nvenc_dlpack_adapter_forwards_positional_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    from metamorph_engine_video.pipelines import joyai_accel
    from metamorph_engine_video.pipelines import video_joyai as vj

    seen_streams: list[int | None] = []

    class _KwOnlyTensor:
        device = "cuda:0"

        def __dlpack__(self, *, stream: int | None = None) -> str:
            seen_streams.append(stream)
            return "capsule"

        def __dlpack_device__(self) -> tuple[int, int]:
            return (2, 0)

    class _PositionalDlpackEnc:
        def Encode(self, tensor: Any) -> bytes:
            # Simulates PyNvVideoCodec calling tensor.__dlpack__(stream) positionally
            assert tensor.__dlpack__(42) == "capsule"
            assert tensor.__dlpack_device__() == (2, 0)
            return b"\x00\x00\x00\x01\x65idr"

        def EndEncode(self) -> None:
            pass

    monkeypatch.setitem(
        sys.modules,
        "PyNvVideoCodec",
        _make_module("PyNvVideoCodec", CreateEncoder=lambda **_kw: _PositionalDlpackEnc()),
    )
    monkeypatch.setitem(sys.modules, "torch", _make_module("torch"))
    enc = vj._NvencH264Encoder(quality=60)
    pkts = enc.encode_one(
        joyai_accel._GpuNv12Chunk(tensor=_KwOnlyTensor(), width=8, height=4, event=None)
    )
    assert pkts == [(b"\x00\x00\x00\x01\x65idr", True)]
    assert seen_streams == [42]


def test_pack_and_upload_compile_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from metamorph_engine_video.pipelines import video_joyai as vj

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    (cache_dir / "torchinductor").mkdir()
    assert vj._resolve_video_compile_mode("auto", cache_dir=cache_dir, build_for_upload=True) == (
        "max-autotune-no-cudagraphs"
    )

    posts: list[tuple[str, dict[str, Any]]] = []
    puts: list[tuple[str, bytes]] = []

    class _Resp:
        def __init__(self, payload: dict[str, Any] | None = None) -> None:
            self._payload = payload or {}

        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict[str, Any]:
            return self._payload

    class _Client:
        def __init__(self, **_kw: Any) -> None:
            pass

        def post(self, url: str, *, headers: dict[str, str], json: dict[str, Any]) -> _Resp:
            assert headers["Authorization"] == "Bearer sec-1"
            posts.append((url, json))
            return _Resp({"uploadUrl": "https://s3.example.com/put-cache"})

        def put(self, url: str, *, headers: dict[str, str], content: Any) -> _Resp:
            assert headers["Content-Type"] == "application/zstd"
            puts.append((url, content.read()))
            return _Resp()

        def __enter__(self) -> _Client:
            return self

        def __exit__(self, *_a: object) -> None:
            pass

    def _fake_run(cmd: list[str], **_kw: Any) -> None:
        # Write dummy archive bytes to the target path (index 3 in tar --zstd -cf <path> ...)
        Path(cmd[3]).write_bytes(b"zstd-archive")

    monkeypatch.setattr(vj.httpx, "Client", _Client)
    monkeypatch.setattr(vj.subprocess, "run", _fake_run)

    ok = vj._pack_and_upload_compile_cache(
        cache_dir,
        width=840,
        height=480,
        compile_mode="max-autotune-no-cudagraphs",
        api_url="https://api.example.com/",
        secret="sec-1",
    )
    assert ok is True
    assert (cache_dir / ".metamorph_compile_mode").read_text(encoding="utf-8").strip() == (
        "max-autotune-no-cudagraphs"
    )
    assert posts == [
        ("https://api.example.com/internal/engine/cache/upload-url", {"width": 840, "height": 480})
    ]
    assert puts == [("https://s3.example.com/put-cache", b"zstd-archive")]
