"""Real-time JoyAI-Video-Edit (RV2V / V2V) pipeline wrapper."""

from __future__ import annotations

import contextlib
import dataclasses
import importlib
import importlib.util
import io
import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Generator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from metamorph_shared.protocol import FrameFlags, VideoCodec, video_codec_from_name
from PIL import Image, UnidentifiedImageError

from metamorph_engine_video.config import VideoEngineSettings
from metamorph_engine_video.pipelines.base import (
    VideoFrameIn,
    VideoFrameOut,
    VideoGateEvent,
    VideoPipeline,
    VideoSession,
    VideoSessionConfig,
)
from metamorph_engine_video.pipelines.joyai_accel import (
    _CpuI420Chunk,
    _GpuNv12Chunk,
    _Yuv420Frame,
    install_joyai_runtime_hooks,
    is_nvenc_available,
)

logger = logging.getLogger("metamorph_engine_video.pipelines.video_joyai")

_CACHE_MODE_MARKER = ".metamorph_compile_mode"
_VALID_COMPILE_MODES = frozenset(
    {"none", "default", "reduce-overhead", "max-autotune-no-cudagraphs"}
)
_NVJPEG_DECODE_OK: bool | None = None
_NVJPEG_CONSECUTIVE_ERRORS: int = 0
_NVJPEG_MAX_CONSECUTIVE_ERRORS = 5


def _dir_has_files(path: Path) -> bool:
    try:
        return path.is_dir() and any(path.iterdir())
    except OSError:
        return False


def _read_compile_mode_marker(path: Path) -> str | None:
    try:
        val = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return val if val in _VALID_COMPILE_MODES else None


def _resolve_video_compile_mode(
    setting: str,
    *,
    cache_dir: Path | None = None,
    build_for_upload: bool = False,
) -> str:
    """Resolve effective `torch.compile` mode for xVAE.

    In `auto` mode, reuse `max-autotune-no-cudagraphs` or `reduce-overhead` only when a
    pre-warmed Inductor cache was seeded on disk (or when building a fresh cache to upload);
    otherwise use `default`.
    """
    if setting != "auto":
        return setting

    root = cache_dir or Path(os.environ.get("JOYOMNI_CACHE_ROOT", "/tmp/metamorph-cache"))
    inductor_dir = root / "torchinductor"
    if _dir_has_files(inductor_dir):
        return _read_compile_mode_marker(root / _CACHE_MODE_MARKER) or "max-autotune-no-cudagraphs"

    if build_for_upload:
        return "max-autotune-no-cudagraphs"

    return "default"


def _configure_compile_cache_env(cache_dir: Path) -> Path:
    """Create local compile cache directories and configure Inductor/Triton/CUDA env vars."""
    inductor_dir = cache_dir / "torchinductor"
    triton_dir = cache_dir / "triton"
    nv_dir = cache_dir / "nv_compute"
    for d in (inductor_dir, triton_dir, nv_dir):
        d.mkdir(parents=True, exist_ok=True)

    os.environ["JOYOMNI_CACHE_ROOT"] = str(cache_dir)
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(inductor_dir)
    os.environ["TRITON_CACHE_DIR"] = str(triton_dir)
    os.environ["CUDA_CACHE_PATH"] = str(nv_dir)
    os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
    return inductor_dir


def _configure_and_seed_compile_cache(cache_dir: Path, cache_url: str | None) -> bool:
    """Configure local compile cache dirs and stream-extract an S3 prewarm archive if provided."""
    inductor_dir = _configure_compile_cache_env(cache_dir)

    if cache_url:
        proc: subprocess.Popen[bytes] | None = None
        err_thread: threading.Thread | None = None
        stderr_chunks: list[bytes] = []
        try:
            t0 = time.monotonic()
            proc = subprocess.Popen(
                ["tar", "--zstd", "-xf", "-", "-C", str(cache_dir)],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            assert proc.stdin is not None

            def _drain_stderr(pipe: Any) -> None:
                remaining = 65536
                with contextlib.suppress(OSError, ValueError):
                    while True:
                        buf = pipe.read(4096)
                        if not buf:
                            break
                        if remaining > 0:
                            take = buf[:remaining]
                            stderr_chunks.append(take)
                            remaining -= len(take)

            if proc.stderr is not None:
                err_thread = threading.Thread(
                    target=_drain_stderr,
                    args=(proc.stderr,),
                    daemon=True,
                    name="tar-stderr-drain",
                )
                err_thread.start()

            with (
                httpx.Client(timeout=120.0, follow_redirects=True) as client,
                client.stream("GET", cache_url) as resp,
            ):
                resp.raise_for_status()
                for chunk in resp.iter_bytes():
                    proc.stdin.write(chunk)
            proc.stdin.close()
            rc = proc.wait()
            if err_thread is not None:
                err_thread.join(timeout=2.0)
            stderr_bytes = b"".join(stderr_chunks)
            if rc != 0:
                raise subprocess.CalledProcessError(rc, proc.args, stderr=stderr_bytes)
            logger.info(
                "Streamed and extracted RTX 5090 compile cache into %s in %.1fs",
                cache_dir,
                time.monotonic() - t0,
            )
            return True
        except Exception as exc:
            logger.warning("Failed seeding compile cache from %s: %s", cache_url, exc)
            if proc is not None and proc.poll() is None:
                with contextlib.suppress(Exception):
                    proc.kill()
                    proc.wait(timeout=5)
            if err_thread is not None and err_thread.is_alive():
                err_thread.join(timeout=1.0)
        finally:
            if proc is not None:
                if proc.stdin is not None and not proc.stdin.closed:
                    with contextlib.suppress(OSError):
                        proc.stdin.close()
                if proc.stderr is not None and not proc.stderr.closed:
                    with contextlib.suppress(OSError):
                        proc.stderr.close()

    return _dir_has_files(inductor_dir)


def _pack_and_upload_compile_cache(
    cache_dir: Path,
    *,
    width: int,
    height: int,
    compile_mode: str,
    api_url: str,
    secret: str,
) -> bool:
    """Pack `cache_dir` as `.tar.zst` and upload it to S3 via an API-issued presigned PUT URL."""
    archive_path: Path | None = None
    try:
        t0 = time.monotonic()
        (cache_dir / _CACHE_MODE_MARKER).write_text(f"{compile_mode}\n", encoding="utf-8")

        with tempfile.NamedTemporaryFile(
            prefix=f"rtx5090-{width}x{height}-", suffix=".tar.zst", delete=False
        ) as tmp:
            archive_path = Path(tmp.name)

        subprocess.run(
            ["tar", "--zstd", "-cf", str(archive_path), "-C", str(cache_dir), "."],
            check=True,
            capture_output=True,
        )

        endpoint = f"{api_url.rstrip('/')}/internal/engine/cache/upload-url"
        with httpx.Client(timeout=30.0, follow_redirects=True) as client:
            res = client.post(
                endpoint,
                headers={"Authorization": f"Bearer {secret}"},
                json={"width": width, "height": height},
            )
            res.raise_for_status()
            upload_url = res.json()["uploadUrl"]

        with (
            archive_path.open("rb") as fh,
            httpx.Client(timeout=300.0, follow_redirects=True) as upload_client,
        ):
            put_res = upload_client.put(
                upload_url,
                headers={"Content-Type": "application/zstd"},
                content=fh,
            )
            put_res.raise_for_status()

        logger.info(
            "Uploaded RTX 5090 compile cache (%sx%s, %.1f MiB) to S3 in %.1fs",
            width,
            height,
            archive_path.stat().st_size / (1024 * 1024),
            time.monotonic() - t0,
        )
        return True
    except Exception as exc:
        logger.warning("Failed uploading RTX 5090 compile cache (%sx%s): %s", width, height, exc)
        return False
    finally:
        if archive_path is not None:
            with contextlib.suppress(OSError):
                archive_path.unlink()


def _snapshot_download_compat(
    hf_hub: Any,
    *,
    repo_id: str,
    local_dir: str,
    allow_patterns: list[str] | None = None,
) -> Any:
    """Call `hf_hub.snapshot_download` with `allow_patterns` when supported by the callable."""
    if allow_patterns is not None:
        try:
            return hf_hub.snapshot_download(
                repo_id=repo_id, local_dir=local_dir, allow_patterns=allow_patterns
            )
        except TypeError:
            pass
    return hf_hub.snapshot_download(repo_id=repo_id, local_dir=local_dir)


def _ensure_video_models_downloaded(
    model_dir: Path,
    *,
    dit_ckpt: str | None,
    vae_ckpt: str | None,
    text_encoder_ckpt: str | None,
) -> tuple[str, str, str]:
    """Ensure JoyAI-Video-Edit & MiMo-VL weights exist under `model_dir`, downloading if needed."""
    joy_dir = model_dir / "JoyAI-Video-Edit"
    mimo_dir = model_dir / "MiMo-VL-7B-RL-2508"

    resolved_dit = dit_ckpt or str(joy_dir / "dit" / "joyai_video_edit_dit_1101_face++.pth")
    resolved_vae = vae_ckpt or str(joy_dir / "vae")
    resolved_text = text_encoder_ckpt or str(mimo_dir)

    explicit_missing: list[str] = []
    if dit_ckpt and not Path(dit_ckpt).is_file():
        explicit_missing.append(f"DiT checkpoint ({dit_ckpt})")
    if vae_ckpt and not Path(vae_ckpt).exists():
        explicit_missing.append(f"VAE checkpoint ({vae_ckpt})")
    if text_encoder_ckpt and not Path(text_encoder_ckpt).exists():
        explicit_missing.append(f"MiMo-VL text encoder ({text_encoder_ckpt})")
    if explicit_missing:
        raise FileNotFoundError(
            "Missing required JoyAI video checkpoints: " + ", ".join(explicit_missing)
        )

    need_joy = (not dit_ckpt and not Path(resolved_dit).is_file()) or (
        not vae_ckpt and not _dir_has_files(Path(resolved_vae))
    )
    need_mimo = not text_encoder_ckpt and not _dir_has_files(Path(resolved_text))

    if need_joy or need_mimo:
        hf_hub = importlib.import_module("huggingface_hub")
        jobs: list[Callable[[], Any]] = []
        if need_joy:

            def _dl_joy() -> Any:
                logger.info("Downloading jdopensource/JoyAI-Video-Edit to %s", joy_dir)
                joy_dir.mkdir(parents=True, exist_ok=True)
                return _snapshot_download_compat(
                    hf_hub,
                    repo_id="jdopensource/JoyAI-Video-Edit",
                    local_dir=str(joy_dir),
                    allow_patterns=[
                        "dit/joyai_video_edit_dit_1101_face++.pth",
                        "vae/*",
                    ],
                )

            jobs.append(_dl_joy)

        if need_mimo:

            def _dl_mimo() -> Any:
                logger.info("Downloading XiaomiMiMo/MiMo-VL-7B-RL-2508 to %s", mimo_dir)
                mimo_dir.mkdir(parents=True, exist_ok=True)
                return _snapshot_download_compat(
                    hf_hub,
                    repo_id="XiaomiMiMo/MiMo-VL-7B-RL-2508",
                    local_dir=str(mimo_dir),
                )

            jobs.append(_dl_mimo)

        if len(jobs) == 1:
            jobs[0]()
        else:
            with ThreadPoolExecutor(
                max_workers=len(jobs), thread_name_prefix="hf-download"
            ) as pool:
                futs = [pool.submit(fn) for fn in jobs]
                for fut in futs:
                    fut.result()

    os.environ["JOYOMNI_DIT_CKPT"] = resolved_dit
    os.environ["JOYOMNI_VAE_CKPT"] = resolved_vae
    os.environ["JOYOMNI_TEXT_ENCODER_CKPT"] = resolved_text
    return resolved_dit, resolved_vae, resolved_text


@contextlib.contextmanager
def _patch_joyai_compile_and_warmup(
    *,
    streaming_mod: Any,
    compile_mode: str,
    warmup_height: int,
    warmup_width: int,
    warmup_both_orientations: bool,
    skip_ref_image_compile: bool,
    initial_prompt: str | None = None,
    initial_ref_image: Image.Image | None = None,
) -> Generator[None]:
    """Configure upstream JoyAI xVAE compilation and warmup without modifying `vendor/`.

    Applies persistent runtime hooks on `xvideo.models.vae.vae_compile` (`compile_mode`
    selection and eager one-shot reference-image encoding) and temporary load-time filters
    that skip the transposed orientation and 49-shape dynamic warmup.
    """
    load_time_restorers: list[Any] = []

    vc: Any
    try:
        vc = importlib.import_module("xvideo.models.vae.vae_compile")
    except Exception:
        vc = None

    if vc is not None:
        vc_mod: Any = vc
        torch_mod: Any = importlib.import_module("torch")
        nn_mod = torch_mod.nn

        def _convert_conv3d_channels_last(vae: Any) -> int:
            n_conv = 0
            for m in vae.modules():
                if isinstance(m, nn_mod.Conv3d):
                    m.weight.data = m.weight.data.to(memory_format=torch_mod.channels_last_3d)
                    n_conv += 1
            return n_conv

        def _save_orig_encode(vae: Any) -> None:
            if hasattr(vae, "_metamorph_orig_encode"):
                return
            if hasattr(vae, "_encode"):
                vae._metamorph_orig_encode = vae._encode
                vae._metamorph_orig_encode_is_raw = True
            elif hasattr(vae, "encode"):
                vae._metamorph_orig_encode = vae.encode
                vae._metamorph_orig_encode_is_raw = False

        def _maybe_setup_decode(vae: Any) -> None:
            if id(vae) in vc_mod._configured:
                return
            n_conv = _convert_conv3d_channels_last(vae)
            if hasattr(vae, "_decode"):
                target = "_decode"
            elif hasattr(vae, "decode"):
                target = "decode"
            else:
                raise RuntimeError("VAE has neither _decode nor decode; cannot compile")
            if compile_mode != "none":
                setattr(
                    vae,
                    target,
                    torch_mod.compile(getattr(vae, target), mode=compile_mode, dynamic=False),
                )
            vc_mod._configured.add(id(vae))
            logger.info(
                "[vae_compile] %d Conv3d weights -> channels_last_3d (decode=%s, mode=%s)",
                n_conv,
                target,
                compile_mode,
            )

        def _maybe_setup_encode(vae: Any) -> None:
            if id(vae) in vc_mod._configured_encode:
                return
            _save_orig_encode(vae)
            n_conv = _convert_conv3d_channels_last(vae)
            if hasattr(vae, "_encode"):
                target = "_encode"
            elif hasattr(vae, "encode"):
                target = "encode"
            else:
                raise RuntimeError("VAE has neither _encode nor encode; cannot compile")
            if compile_mode != "none":
                setattr(
                    vae,
                    target,
                    torch_mod.compile(getattr(vae, target), mode=compile_mode, dynamic=False),
                )
            vc_mod._configured_encode.add(id(vae))
            logger.info(
                "[vae_compile] %d Conv3d weights -> channels_last_3d (encode=%s, mode=%s)",
                n_conv,
                target,
                compile_mode,
            )

        def _maybe_setup_encode_dynamic(vae: Any) -> None:
            if id(vae) in vc_mod._configured_encode_dynamic:
                return
            _save_orig_encode(vae)
            if skip_ref_image_compile or compile_mode == "none":
                vc_mod._configured_encode_dynamic.add(id(vae))
                logger.info(
                    "[vae_compile] skipping dynamic reference-image compile (eager one-shot encode)"
                )
                return
            core = getattr(vae, "_metamorph_orig_encode", None)
            if core is None:
                if hasattr(vae, "_encode"):
                    core = vae._encode
                elif hasattr(vae, "encode"):
                    core = vae.encode
                else:
                    raise RuntimeError("VAE has neither _encode nor encode; cannot compile")
            vae._encode_dynamic = torch_mod.compile(core, mode=compile_mode, dynamic=True)
            vc_mod._configured_encode_dynamic.add(id(vae))
            logger.info(
                "[vae_compile] compiled vae._encode_dynamic (mode=%s, dynamic=True)",
                compile_mode,
            )

        orig_encode_via_dynamic = vc_mod.encode_via_dynamic

        def _encode_via_dynamic(vae: Any, x: Any) -> Any:
            if skip_ref_image_compile or compile_mode == "none":
                orig_fn = getattr(vae, "_metamorph_orig_encode", None)
                if orig_fn is not None:
                    prepped = vc_mod.prep_input(x)
                    if getattr(vae, "_metamorph_orig_encode_is_raw", True):
                        vae_mod = importlib.import_module("xvideo.models.vae.vae")
                        h = orig_fn(prepped)
                        return vae_mod.EncoderOutput(
                            latent_dist=vae_mod.DiagonalGaussianDistribution(h)
                        )
                    return orig_fn(prepped)
            return orig_encode_via_dynamic(vae, x)

        vc_mod.maybe_setup_decode = _maybe_setup_decode
        vc_mod.maybe_setup_encode = _maybe_setup_encode
        vc_mod.maybe_setup_encode_dynamic = _maybe_setup_encode_dynamic
        vc_mod.encode_via_dynamic = _encode_via_dynamic

        if skip_ref_image_compile:
            orig_warmup_encode_dynamic = vc_mod.warmup_encode_dynamic

            def _skip_warmup_encode_dynamic(
                _vae: Any,
                _in_channels: int,
                hw_list: Any,
                *_args: Any,
                **_kwargs: Any,
            ) -> None:
                count = len(hw_list) if hasattr(hw_list, "__len__") else 0
                logger.info(
                    "[vae_compile] skipping warmup_encode_dynamic across %d reference-image shapes",
                    count,
                )

            vc_mod.warmup_encode_dynamic = _skip_warmup_encode_dynamic
            load_time_restorers.append(
                lambda: setattr(vc_mod, "warmup_encode_dynamic", orig_warmup_encode_dynamic)
            )

        if not warmup_both_orientations and warmup_height != warmup_width:
            orig_warmup_decode = vc_mod.warmup_decode
            orig_warmup_encode = vc_mod.warmup_encode
            want_portrait = warmup_height > warmup_width

            def _single_orientation_warmup_decode(
                vae: Any,
                latent_channels: int,
                h_lat: int,
                w_lat: int,
                *args: Any,
                **kwargs: Any,
            ) -> None:
                if h_lat != w_lat and (h_lat > w_lat) != want_portrait:
                    logger.info(
                        "[vae_compile] skipping transposed decode warmup (%sx%s)",
                        w_lat,
                        h_lat,
                    )
                    return
                orig_warmup_decode(vae, latent_channels, h_lat, w_lat, *args, **kwargs)

            def _single_orientation_warmup_encode(
                vae: Any,
                in_channels: int,
                h_px: int,
                w_px: int,
                *args: Any,
                **kwargs: Any,
            ) -> None:
                if (h_px, w_px) == (warmup_width, warmup_height):
                    logger.info(
                        "[vae_compile] skipping transposed encode warmup (%sx%s)",
                        w_px,
                        h_px,
                    )
                    return
                orig_warmup_encode(vae, in_channels, h_px, w_px, *args, **kwargs)

            vc_mod.warmup_decode = _single_orientation_warmup_decode
            vc_mod.warmup_encode = _single_orientation_warmup_encode
            load_time_restorers.append(lambda: setattr(vc_mod, "warmup_decode", orig_warmup_decode))
            load_time_restorers.append(lambda: setattr(vc_mod, "warmup_encode", orig_warmup_encode))

    runtime_cls = getattr(streaming_mod, "JoyOmniRuntime", None)
    need_warmup_wrap = runtime_cls is not None and hasattr(runtime_cls, "warmup_full_pipeline")
    if need_warmup_wrap:
        assert runtime_cls is not None
        orig_warmup_full = runtime_cls.warmup_full_pipeline
        skip_transposed = not warmup_both_orientations and warmup_height != warmup_width
        has_custom_assets = initial_prompt is not None or initial_ref_image is not None

        def _wrapped_warmup_full(
            self_rt: Any,
            *,
            height: int = 720,
            width: int = 1248,
            **kwargs: Any,
        ) -> None:
            if skip_transposed and (height, width) == (warmup_width, warmup_height):
                logger.info(
                    "Skipping transposed full-pipeline warmup (%sx%s) to preserve CUDA graph",
                    width,
                    height,
                )
                return
            if not has_custom_assets:
                orig_warmup_full(self_rt, height=height, width=width, **kwargs)
                return

            orig_create_sess = self_rt.create_v2v_session

            def _warmup_create_v2v_session(
                prompt: str,
                *,
                settings: Any = None,
                ref_image: Image.Image | None = None,
            ) -> Any:
                effective_prompt = (
                    initial_prompt
                    if (initial_prompt is not None and prompt == "warmup")
                    else prompt
                )
                effective_ref = (
                    initial_ref_image
                    if (initial_ref_image is not None and ref_image is None)
                    else ref_image
                )
                return orig_create_sess(
                    effective_prompt, settings=settings, ref_image=effective_ref
                )

            self_rt.create_v2v_session = _warmup_create_v2v_session
            try:
                orig_warmup_full(self_rt, height=height, width=width, **kwargs)
            finally:
                self_rt.create_v2v_session = orig_create_sess

        runtime_cls.warmup_full_pipeline = _wrapped_warmup_full
        load_time_restorers.append(
            lambda: setattr(runtime_cls, "warmup_full_pipeline", orig_warmup_full)
        )

    try:
        yield
    finally:
        for restore in reversed(load_time_restorers):
            with contextlib.suppress(Exception):
                restore()


def is_h264_codec_available() -> bool:
    """Return True when PyAV (`av`) and OpenCV (`cv2`) are installed for H.264 transcoding."""
    return (
        importlib.util.find_spec("av") is not None and importlib.util.find_spec("cv2") is not None
    )


def _decode_jpeg(
    data: bytes,
    *,
    use_nvjpeg: bool = False,
    device: str = "cuda:0",
) -> Any:
    global _NVJPEG_DECODE_OK, _NVJPEG_CONSECUTIVE_ERRORS
    if use_nvjpeg and _NVJPEG_DECODE_OK is not False:
        try:
            torch_mod = importlib.import_module("torch")
            if torch_mod.cuda.is_available():
                tv_io = importlib.import_module("torchvision.io")
                buf_t = torch_mod.frombuffer(bytearray(data), dtype=torch_mod.uint8)
                rgb_chw = tv_io.decode_jpeg(buf_t, mode=tv_io.ImageReadMode.RGB, device=device)
                cuda_mod = getattr(torch_mod, "cuda", None)
                if cuda_mod is not None and hasattr(cuda_mod, "current_stream"):
                    cuda_mod.current_stream(rgb_chw.device).synchronize()
                _NVJPEG_DECODE_OK = True
                _NVJPEG_CONSECUTIVE_ERRORS = 0
                return rgb_chw
        except (ImportError, TypeError, AttributeError):
            _NVJPEG_DECODE_OK = False
        except Exception as exc:
            # Verify via CPU decode so corrupt or progressive/CMYK frames do not permanently
            # disable nvJPEG for subsequent baseline frames.
            try:
                cv2 = importlib.import_module("cv2")
                bgr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
                if bgr is None:
                    raise ValueError("Corrupt JPEG frame") from exc
                _NVJPEG_CONSECUTIVE_ERRORS += 1
                if _NVJPEG_CONSECUTIVE_ERRORS >= _NVJPEG_MAX_CONSECUTIVE_ERRORS:
                    _NVJPEG_DECODE_OK = False
                return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            except ImportError:
                with Image.open(io.BytesIO(data)) as img:
                    rgb_img = img.convert("RGB")
                _NVJPEG_CONSECUTIVE_ERRORS += 1
                if _NVJPEG_CONSECUTIVE_ERRORS >= _NVJPEG_MAX_CONSECUTIVE_ERRORS:
                    _NVJPEG_DECODE_OK = False
                return rgb_img

    try:
        cv2 = importlib.import_module("cv2")
        buf = np.frombuffer(data, dtype=np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("cv2.imdecode returned None")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    except ImportError:
        with Image.open(io.BytesIO(data)) as img:
            return img.convert("RGB")


class _H264Decoder:
    """Stateful H.264 Annex-B decoder returning I420 frames for GPU BT.709->RGB or CPU RGB."""

    def __init__(self, *, use_gpu_yuv: bool | None = None) -> None:
        self._av: Any = importlib.import_module("av")
        self._cv2: Any = importlib.import_module("cv2")
        self._dec = self._av.CodecContext.create("h264", "r")
        if use_gpu_yuv is None:
            try:
                torch_mod = importlib.import_module("torch")
                use_gpu_yuv = bool(torch_mod.cuda.is_available())
            except Exception:
                use_gpu_yuv = False
        self._use_gpu_yuv = bool(use_gpu_yuv)
        self._bt601_to_bt709 = np.array(
            [
                [1.086529, -0.072448, -0.014080],
                [0.096451, 0.844939, 0.058610],
                [-0.014082, -0.027645, 1.041727],
            ],
            dtype=np.float32,
        )

    def decode_one(self, annexb_au: bytes) -> Any | None:
        """Decode one H.264 Annex-B access unit; returns None while waiting for IDR/SPS/PPS."""
        try:
            frames = self._dec.decode(self._av.Packet(annexb_au))
        except self._av.error.InvalidDataError:
            return None
        if not frames:
            return None
        vframe = frames[-1]
        i420 = vframe.to_ndarray(format="yuv420p")
        if self._use_gpu_yuv:
            return _Yuv420Frame(i420=i420, width=int(vframe.width), height=int(vframe.height))
        rgb = self._cv2.cvtColor(i420, self._cv2.COLOR_YUV2RGB_I420)
        return self._cv2.transform(rgb, self._bt601_to_bt709)

    def reset(self) -> None:
        """Reset decoder state after stream discontinuity."""
        self._dec = self._av.CodecContext.create("h264", "r")


def _annexb_contains_idr(bitstream: bytes) -> bool:
    """Return True if an Annex-B H.264 bitstream contains an IDR slice (NAL type 5)."""
    mv = memoryview(bitstream)
    n = len(mv)
    i = 0
    while i + 3 < n:
        if mv[i] == 0 and mv[i + 1] == 0:
            if mv[i + 2] == 1:
                if i + 3 < n and (mv[i + 3] & 0x1F) == 5:
                    return True
                i += 3
                continue
            if i + 4 < n and mv[i + 2] == 0 and mv[i + 3] == 1:
                if (mv[i + 4] & 0x1F) == 5:
                    return True
                i += 4
                continue
        i += 1
    return False


class _DlpackTensorAdapter:
    """Adapts PyTorch keyword-only `__dlpack__` for PyNvVideoCodec's positional call."""

    def __init__(self, tensor: Any) -> None:
        self._tensor = tensor

    def __dlpack__(self, stream: int | None = None) -> Any:
        return self._tensor.__dlpack__(stream=stream)

    def __dlpack_device__(self) -> Any:
        return self._tensor.__dlpack_device__()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._tensor, name)


class _NvencH264Encoder:
    """Zero-copy GPU-resident NVENC H.264 Annex-B encoder via PyNvVideoCodec."""

    def __init__(self, quality: int = 55) -> None:
        self._nvc: Any = importlib.import_module("PyNvVideoCodec")
        self._torch: Any = importlib.import_module("torch")
        self._enc: Any | None = None
        self._size: tuple[int, int] | None = None
        self._bound_stream_ptr: int | None = None
        self._qp = self.crf_for_quality(quality)
        self._want_qp = self._qp
        self._want_reset = False

    @staticmethod
    def crf_for_quality(quality: int) -> int:
        return max(15, min(30, round((35 - int(quality) / 4) / 5) * 5))

    def set_quality(self, quality: int) -> None:
        self._want_qp = self.crf_for_quality(quality)

    def reset(self) -> None:
        self._want_reset = True

    def close(self) -> None:
        """Flush and release the underlying NVENC hardware encoder session."""
        if self._enc is not None:
            with contextlib.suppress(Exception):
                end_fn = getattr(self._enc, "EndEncode", None)
                if callable(end_fn):
                    end_fn()
            self._enc = None
            self._size = None
            self._bound_stream_ptr = None

    def _ensure_encoder(self, width: int, height: int, *, device: Any = None) -> None:
        want_qp = int(self._want_qp)
        if (
            self._enc is not None
            and self._size == (width, height)
            and not self._want_reset
            and want_qp == self._qp
        ):
            return
        self.close()
        self._want_reset = False
        self._qp = want_qp
        stream_ptr: int | None = None
        cuda_mod = getattr(self._torch, "cuda", None)
        if device is not None and cuda_mod is not None and hasattr(cuda_mod, "current_stream"):
            with contextlib.suppress(Exception):
                cur_stream = cuda_mod.current_stream(device)
                raw_ptr = getattr(cur_stream, "cuda_stream", None)
                if isinstance(raw_ptr, int) and raw_ptr > 0:
                    stream_ptr = raw_ptr

        enc_kwargs: dict[str, Any] = {
            "width": width,
            "height": height,
            "fmt": "NV12",
            "usecpuinputbuffer": False,
            "codec": "h264",
            "preset": "P1",
            "tuning_info": "ultra_low_latency",
            "rc": "constqp",
            "initqp": self._qp,
            "gop": 16,
            "idrperiod": 16,
            "repeatspspps": 1,
        }
        if stream_ptr is not None:
            try:
                self._enc = self._nvc.CreateEncoder(**enc_kwargs, cudastream=stream_ptr)
                self._bound_stream_ptr = stream_ptr
                self._size = (width, height)
                return
            except TypeError:
                pass
        self._enc = self._nvc.CreateEncoder(**enc_kwargs)
        self._bound_stream_ptr = None
        self._size = (width, height)

    def encode_one(self, frame: _GpuNv12Chunk) -> list[tuple[bytes, bool]]:
        """Encode one CUDA NV12 frame via DLPack into Annex-B `(payload, is_keyframe)` packets."""
        self._ensure_encoder(frame.width, frame.height, device=frame.tensor.device)
        assert self._enc is not None
        if frame.event is not None:
            cuda_mod = getattr(self._torch, "cuda", None)
            cur_stream = (
                cuda_mod.current_stream(frame.tensor.device)
                if cuda_mod is not None and hasattr(cuda_mod, "current_stream")
                else None
            )
            if (
                self._bound_stream_ptr is not None
                and cur_stream is not None
                and getattr(cur_stream, "cuda_stream", None) == self._bound_stream_ptr
            ):
                cur_stream.wait_event(frame.event)
            else:
                frame.event.synchronize()
        bitstream = self._enc.Encode(_DlpackTensorAdapter(frame.tensor))
        if not bitstream:
            return []
        raw = bytes(bitstream)
        return [(raw, _annexb_contains_idr(raw))]

    def encode(self, frames: Sequence[_GpuNv12Chunk]) -> list[tuple[bytes, bool]]:
        out: list[tuple[bytes, bool]] = []
        for frame in frames:
            out.extend(self.encode_one(frame))
        return out


class _H264Encoder:
    """Low-latency libx264 Annex-B encoder accepting GPU-converted I420 or RGB frames."""

    def __init__(self, quality: int = 55) -> None:
        self._av: Any = importlib.import_module("av")
        self._cv2: Any = importlib.import_module("cv2")
        self._enc: Any | None = None
        self._size: tuple[int, int] | None = None
        self._crf = self.crf_for_quality(quality)
        self._want_crf = self._crf
        self._want_reset = False

    @staticmethod
    def crf_for_quality(quality: int) -> int:
        """Map 1-100 quality slider to x264 CRF in [15, 30]."""
        return max(15, min(30, round((35 - int(quality) / 4) / 5) * 5))

    def set_quality(self, quality: int) -> None:
        """Update target CRF for subsequent chunks."""
        self._want_crf = self.crf_for_quality(quality)

    def reset(self) -> None:
        """Force encoder re-initialization on the next chunk."""
        self._want_reset = True

    @staticmethod
    def _frame_dims(frame: Any) -> tuple[int, int]:
        if isinstance(frame, (_CpuI420Chunk, _GpuNv12Chunk)):
            return frame.width, frame.height
        h, w = frame.shape[:2]
        return int(w), int(h)

    def _to_i420(self, frame: Any) -> np.ndarray:
        if isinstance(frame, _CpuI420Chunk):
            return frame.planes
        if isinstance(frame, _GpuNv12Chunk):
            if frame.event is not None:
                torch_mod: Any = importlib.import_module("torch")

                torch_mod.cuda.current_stream(frame.tensor.device).wait_event(frame.event)
            nv12 = frame.tensor.cpu().numpy()
            h, w = frame.height, frame.width
            y = nv12[:h, :]
            uv = nv12[h:, :].reshape(h // 2, w // 2, 2)
            u = np.ascontiguousarray(uv[:, :, 0])
            v = np.ascontiguousarray(uv[:, :, 1])
            return np.concatenate([y.reshape(-1), u.reshape(-1), v.reshape(-1)], axis=0).reshape(
                h + h // 2, w
            )
        return self._cv2.cvtColor(frame, self._cv2.COLOR_RGB2YUV_I420)

    def encode_one(self, frame: Any) -> list[tuple[bytes, bool]]:
        """Encode one RGB or I420 frame into Annex-B `(payload, is_keyframe)` packets."""
        w, h = self._frame_dims(frame)
        want_crf = int(self._want_crf)
        if self._enc is None or self._size != (w, h) or self._want_reset or want_crf != self._crf:
            self._want_reset = False
            self._crf = want_crf
            self._enc = None
            enc = self._av.CodecContext.create("libx264", "w")
            enc.width = w
            enc.height = h
            enc.pix_fmt = "yuv420p"
            enc.thread_count = min(4, os.cpu_count() or 4)
            with contextlib.suppress(Exception):
                enc.thread_type = "SLICE"
            enc.options = {
                "preset": "ultrafast",
                "tune": "zerolatency",
                "crf": str(self._crf),
                "g": "16",
                "x264-params": (
                    "scenecut=0:repeat-headers=1:"
                    "colorprim=smpte170m:transfer=smpte170m:colormatrix=smpte170m:range=tv"
                ),
            }
            enc.open()
            self._enc = enc
            self._size = (w, h)

        i420 = self._to_i420(frame)
        vframe = self._av.VideoFrame.from_ndarray(i420, format="yuv420p")
        return [(bytes(pkt), bool(pkt.is_keyframe)) for pkt in self._enc.encode(vframe)]

    def encode(self, frames: Sequence[Any]) -> list[tuple[bytes, bool]]:
        """Encode RGB/I420 uint8 frames into Annex-B `(payload, is_keyframe)` packets."""
        if not frames:
            return []
        out: list[tuple[bytes, bool]] = []
        for frame in frames:
            out.extend(self.encode_one(frame))
        return out


def _as_rgb_pil(img: Image.Image | None) -> Image.Image | None:
    if img is None:
        return None
    return img if img.mode == "RGB" else img.convert("RGB")


class JoyAIVideoSession(VideoSession):
    """Wraps `JoyOmniV2VStreamingSession` with MJPEG/H.264 codecs & PTS propagation."""

    def __init__(
        self,
        pipeline: JoyAIVideoPipeline,
        config: VideoSessionConfig,
        ref_image: Image.Image | None,
    ) -> None:
        self._pipeline = pipeline
        self._config = config
        self._raw_ref_image: Image.Image | None = ref_image
        self._ref_image = _as_rgb_pil(ref_image)
        self._lock = threading.Lock()
        self._decode_lock = threading.Lock()
        self._encode_lock = threading.Lock()
        self._h264_decoder: _H264Decoder | None = None
        self._h264_encoder: Any | None = None
        self._nvenc_encoder: _NvencH264Encoder | None = None
        self._nvenc_failed = False
        self._output_codec = self._resolve_output_codec(config)
        self._out_seq = 0
        self._session: Any | None = None
        self._create_streaming_session(config, self._ref_image)

    @staticmethod
    def _resolve_output_codec(config: VideoSessionConfig) -> VideoCodec:
        requested = video_codec_from_name(config.output_codec)
        if requested == VideoCodec.H264_ANNEXB and not is_h264_codec_available():
            logger.warning("H.264 requested but av/cv2 unavailable; falling back to MJPEG output.")
            return VideoCodec.MJPEG
        return requested

    def _create_streaming_session(
        self,
        config: VideoSessionConfig,
        ref_image: Image.Image | None,
    ) -> None:
        mods = self._pipeline.require_modules()
        runtime = mods.runtime
        streaming_mod = mods.streaming
        serving_mod = mods.serving

        align = int(runtime.pipeline.vae.stem.stride) * 8
        snap = serving_mod._snap_to_align
        height = snap(config.height, align)
        width = snap(config.width, align)

        self._output_codec = self._resolve_output_codec(config)
        out_codec_str = "h264" if self._output_codec == VideoCodec.H264_ANNEXB else "mjpeg"

        runtime.output_quality = config.output_quality
        runtime.lossless_output = False

        settings = streaming_mod.StreamingSettings(
            height=height,
            width=width,
            num_inference_steps=config.num_inference_steps,
            seed=config.seed,
            max_temporal_ids=config.max_temporal_ids,
            freeze_kv_on_static=config.freeze_kv_on_static,
            static_diff_thresh=config.static_diff_thresh,
            profile_timings=config.profile_timings,
            output_codec=out_codec_str,
        )
        self._session = runtime.create_v2v_session(
            prompt=config.prompt,
            settings=settings,
            ref_image=ref_image,
        )

    def _decode_frame(self, frame: VideoFrameIn) -> Any | None:
        if frame.codec == VideoCodec.H264_ANNEXB:
            with self._decode_lock:
                if self._h264_decoder is None:
                    self._h264_decoder = _H264Decoder()
                return self._h264_decoder.decode_one(frame.payload)
        return _decode_jpeg(
            frame.payload,
            use_nvjpeg=self._pipeline.settings.video_use_nvjpeg_decode,
            device=self._pipeline.settings.device,
        )

    def push_frame(self, frame: VideoFrameIn) -> VideoGateEvent | None:
        is_h264 = frame.codec == VideoCodec.H264_ANNEXB
        max_inflight = self._pipeline.settings.video_max_inflight_chunks

        with self._lock:
            session = self._session
            if session is None:
                return None
            # For MJPEG, gate before decoding; H.264 must decode first to keep DPB intact.
            if not is_h264 and max_inflight and session.inflight_chunks() >= max_inflight:
                return VideoGateEvent(event_type="dropped", reason="backpressure")

        try:
            image = self._decode_frame(frame)
        except (UnidentifiedImageError, OSError, ValueError):
            logger.warning("Dropping corrupt/undecodable video frame seq=%s", frame.seq)
            return VideoGateEvent(event_type="dropped", reason="invalid_frame")
        if image is None:
            return None

        meta = {
            "seq": frame.seq,
            "pts_us": frame.pts_us,
            "t_capture_ms": frame.pts_us / 1000.0,
        }
        with self._lock:
            if self._session is not session:
                return None
            if is_h264 and max_inflight and session.inflight_chunks() >= max_inflight:
                return VideoGateEvent(event_type="dropped", reason="backpressure")
            with self._pipeline.infer_lock:
                session.push_frame(image, frame_meta=meta, drain_results=False)
        return None

    def _emit_h264_packet(
        self,
        *,
        nal_bytes: bytes,
        is_key: bool,
        meta: dict[str, Any],
        is_last: bool,
        on_frame: Callable[[VideoFrameOut], None],
    ) -> None:
        pts_us = int(meta.get("pts_us", round(float(meta.get("t_capture_ms", 0.0)) * 1000.0)))
        self._out_seq += 1
        flags = FrameFlags.KEYFRAME if is_key else FrameFlags.NONE
        if is_last:
            flags |= FrameFlags.END_OF_CHUNK
        on_frame(
            VideoFrameOut(
                payload=nal_bytes,
                codec=VideoCodec.H264_ANNEXB,
                seq=self._out_seq,
                pts_us=pts_us,
                flags=flags,
            )
        )

    def _emit_h264_with_encoder(
        self,
        encoder: Any,
        items: Sequence[Any],
        metas: Sequence[dict[str, Any]],
        on_frame: Callable[[VideoFrameOut], None],
        *,
        progress_out: list[int] | None = None,
    ) -> int:
        emitted = 0
        total_items = len(items)
        encode_one_fn = getattr(encoder, "encode_one", None)
        if callable(encode_one_fn):
            for idx, item in enumerate(items):
                pkts = encode_one_fn(item)
                meta = metas[min(idx, len(metas) - 1)]
                for pkt_i, (nal_bytes, is_key) in enumerate(pkts):
                    self._emit_h264_packet(
                        nal_bytes=nal_bytes,
                        is_key=is_key,
                        meta=meta,
                        is_last=(idx == total_items - 1 and pkt_i == len(pkts) - 1),
                        on_frame=on_frame,
                    )
                    emitted += 1
                if progress_out is not None:
                    progress_out[0] = idx + 1
                    progress_out[1] = emitted
            return emitted

        packets = encoder.encode(items)
        total_pkts = len(packets)
        for idx, (nal_bytes, is_key) in enumerate(packets):
            meta = metas[min(idx, len(metas) - 1)]
            self._emit_h264_packet(
                nal_bytes=nal_bytes,
                is_key=is_key,
                meta=meta,
                is_last=(idx == total_pkts - 1),
                on_frame=on_frame,
            )
            emitted += 1
        if progress_out is not None:
            progress_out[0] = total_items
            progress_out[1] = emitted
        return emitted

    def poll_outputs_stream(
        self,
        on_frame: Callable[[VideoFrameOut], None],
        timeout: float = 0.05,
    ) -> int:
        """Wait for one decoded chunk and invoke `on_frame` immediately per encoded packet."""
        with self._lock:
            session = self._session
        if session is None:
            time.sleep(timeout)
            return 0

        try:
            result = session.wait_async_result(timeout=timeout)
        except RuntimeError as exc:
            with self._lock:
                replaced = self._session is not session
            if replaced and "stopped" in str(exc).lower():
                return 0
            raise
        if result is None:
            return 0

        items = result.jpegs or []
        metas = result.source_metas or [{} for _ in items]
        if result.valid_count is not None:
            items = items[: result.valid_count]
            metas = metas[: result.valid_count]

        if not items:
            return 0

        if self._output_codec == VideoCodec.H264_ANNEXB and not isinstance(
            items[0], (bytes, bytearray, memoryview)
        ):
            with self._encode_lock:
                want_nvenc = (
                    isinstance(items[0], _GpuNv12Chunk)
                    and self._pipeline.settings.video_use_nvenc
                    and not self._nvenc_failed
                    and is_nvenc_available()
                )
                if want_nvenc:
                    progress = [0, 0]
                    try:
                        if self._nvenc_encoder is None:
                            self._nvenc_encoder = _NvencH264Encoder(self._config.output_quality)
                        else:
                            self._nvenc_encoder.set_quality(self._config.output_quality)
                        return self._emit_h264_with_encoder(
                            self._nvenc_encoder,
                            items,
                            metas,
                            on_frame,
                            progress_out=progress,
                        )
                    except Exception as exc:
                        logger.warning(
                            "NVENC H.264 encode failed (%s); falling back to libx264.", exc
                        )
                        self._nvenc_failed = True
                        if self._nvenc_encoder is not None:
                            self._nvenc_encoder.close()
                            self._nvenc_encoder = None
                        done_idx, done_pkts = progress
                        rem_items = items[done_idx:]
                        rem_metas = metas[done_idx:] if done_idx < len(metas) else metas[-1:]
                        if not rem_items:
                            return done_pkts
                        if self._h264_encoder is None:
                            self._h264_encoder = _H264Encoder(self._config.output_quality)
                        else:
                            self._h264_encoder.set_quality(self._config.output_quality)
                        return done_pkts + self._emit_h264_with_encoder(
                            self._h264_encoder, rem_items, rem_metas, on_frame
                        )

                if self._h264_encoder is None:
                    self._h264_encoder = _H264Encoder(self._config.output_quality)
                else:
                    self._h264_encoder.set_quality(self._config.output_quality)
                return self._emit_h264_with_encoder(self._h264_encoder, items, metas, on_frame)

        total = len(items)
        emitted = 0
        for idx, raw_jpeg in enumerate(items):
            meta = metas[min(idx, len(metas) - 1)]
            pts_us = int(meta.get("pts_us", round(float(meta.get("t_capture_ms", 0.0)) * 1000.0)))
            self._out_seq += 1
            flags = FrameFlags.KEYFRAME
            if idx == total - 1:
                flags |= FrameFlags.END_OF_CHUNK
            on_frame(
                VideoFrameOut(
                    payload=raw_jpeg if isinstance(raw_jpeg, bytes) else bytes(raw_jpeg),
                    codec=VideoCodec.MJPEG,
                    seq=self._out_seq,
                    pts_us=pts_us,
                    flags=flags,
                )
            )
            emitted += 1
        return emitted

    def poll_outputs(self, timeout: float = 0.05) -> list[VideoFrameOut]:
        out_frames: list[VideoFrameOut] = []
        self.poll_outputs_stream(out_frames.append, timeout=timeout)
        return out_frames

    def update_config(self, config: VideoSessionConfig, ref_image: Image.Image | None) -> None:
        with self._lock:
            same_ref = (ref_image is self._raw_ref_image) or (ref_image is self._ref_image)
            norm_ref = self._ref_image if same_ref else _as_rgb_pil(ref_image)
            structural_unchanged = (
                self._session is not None
                and config.prompt == self._config.prompt
                and config.width == self._config.width
                and config.height == self._config.height
                and config.fps == self._config.fps
                and config.num_inference_steps == self._config.num_inference_steps
                and config.seed == self._config.seed
                and config.max_temporal_ids == self._config.max_temporal_ids
                and config.input_codec == self._config.input_codec
                and config.output_codec == self._config.output_codec
                and norm_ref is self._ref_image
            )
            if structural_unchanged and self._session is not None:
                mods = self._pipeline.require_modules()
                mods.runtime.output_quality = config.output_quality
                sess_settings = getattr(self._session, "settings", None)
                if sess_settings is not None:
                    if dataclasses.is_dataclass(sess_settings):
                        self._session.settings = dataclasses.replace(
                            sess_settings,
                            freeze_kv_on_static=config.freeze_kv_on_static,
                            static_diff_thresh=config.static_diff_thresh,
                            profile_timings=config.profile_timings,
                        )
                    else:
                        with contextlib.suppress(AttributeError):
                            sess_settings.freeze_kv_on_static = config.freeze_kv_on_static
                            sess_settings.static_diff_thresh = config.static_diff_thresh
                            sess_settings.profile_timings = config.profile_timings
                with self._encode_lock:
                    if self._nvenc_encoder is not None:
                        self._nvenc_encoder.set_quality(config.output_quality)
                    if self._h264_encoder is not None:
                        self._h264_encoder.set_quality(config.output_quality)
                self._config = config
                return

            old = self._session
            self._session = None
            if old is not None:
                old.request_stop()
                old.close(timeout=self._pipeline.settings.video_session_close_timeout_s)
            with self._decode_lock:
                if self._h264_decoder is not None:
                    self._h264_decoder.reset()
            with self._encode_lock:
                if self._nvenc_encoder is not None:
                    self._nvenc_encoder.reset()
                if self._h264_encoder is not None:
                    self._h264_encoder.reset()
            self._config = config
            self._raw_ref_image = ref_image
            self._ref_image = norm_ref
            self._create_streaming_session(config, self._ref_image)

    def close(self) -> None:
        with self._lock:
            session = self._session
            self._session = None
        if session is not None:
            session.request_stop()
            session.close(timeout=self._pipeline.settings.video_session_close_timeout_s)
        with self._encode_lock:
            if self._nvenc_encoder is not None:
                self._nvenc_encoder.close()
                self._nvenc_encoder = None
            self._h264_encoder = None


class _JoyAIModules:
    def __init__(
        self,
        *,
        runtime: Any,
        streaming: Any,
        serving: Any,
    ) -> None:
        self.runtime = runtime
        self.streaming = streaming
        self.serving = serving


class JoyAIVideoPipeline(VideoPipeline):
    """JoyAI-Video-Edit streaming RV2V/V2V runtime wrapper."""

    def __init__(self, settings: VideoEngineSettings) -> None:
        self.settings = settings
        self.infer_lock = threading.Lock()
        self._modules: _JoyAIModules | None = None

    def require_modules(self) -> _JoyAIModules:
        """Return loaded JoyAI runtime & serving modules."""
        if self._modules is None:
            raise RuntimeError("JoyAI video pipeline is not loaded; call warmup() first.")
        return self._modules

    def warmup(
        self,
        *,
        initial_prompt: str | None = None,
        initial_ref_image: Image.Image | None = None,
    ) -> None:
        if self._modules is not None:
            return

        deploy_dir = self.settings.resolved_vendor_dir / "JoyAI-Video-Edit" / "deploy"
        if not deploy_dir.is_dir():
            raise FileNotFoundError(
                f"vendor/JoyAI-Video-Edit/deploy directory not found at {deploy_dir}"
            )
        if str(deploy_dir) not in sys.path:
            sys.path.insert(0, str(deploy_dir))

        cache_dir = Path(self.settings.video_cache_dir)
        model_dir = Path(self.settings.video_model_dir)
        _configure_compile_cache_env(cache_dir)

        cache_seeded = False
        if self.settings.video_compile_cache_url:
            with ThreadPoolExecutor(max_workers=2, thread_name_prefix="video-coldstart") as pool:
                fut_cache = pool.submit(
                    _configure_and_seed_compile_cache,
                    cache_dir,
                    self.settings.video_compile_cache_url,
                )
                fut_models = pool.submit(
                    _ensure_video_models_downloaded,
                    model_dir,
                    dit_ckpt=self.settings.video_dit_ckpt,
                    vae_ckpt=self.settings.video_vae_ckpt,
                    text_encoder_ckpt=self.settings.video_text_encoder_ckpt,
                )
                cache_seeded = bool(fut_cache.result())
                dit_ckpt, vae_ckpt, text_encoder_ckpt = fut_models.result()
        else:
            dit_ckpt, vae_ckpt, text_encoder_ckpt = _ensure_video_models_downloaded(
                model_dir,
                dit_ckpt=self.settings.video_dit_ckpt,
                vae_ckpt=self.settings.video_vae_ckpt,
                text_encoder_ckpt=self.settings.video_text_encoder_ckpt,
            )

        with contextlib.suppress(Exception):
            torch_mod = importlib.import_module("torch")
            if torch_mod.cuda.is_available():
                torch_mod.backends.cuda.matmul.allow_tf32 = True
                torch_mod.backends.cudnn.allow_tf32 = True

        try:
            inductor_fix = importlib.import_module("xvideo.inductor_autotune_fix")
            inductor_fix.install()
        except Exception:
            pass

        streaming_mod = importlib.import_module("xvideo.serving.joyomni_streaming")
        serving_mod = importlib.import_module("xvideo.serving.serve_joyomni_streaming")
        install_joyai_runtime_hooks(use_nvenc_pack=self.settings.video_use_nvenc)

        if not self.settings.warmup_on_startup:
            os.environ.setdefault("JOYOMNI_SKIP_LOAD_WARMUP", "1")

        # Snap warmup dimensions to xVAE 24px alignment (stem.stride=3 * 8) so warmup never asserts
        snap = getattr(serving_mod, "_snap_to_align", None)
        warmup_h = (
            snap(self.settings.video_height, 24) if callable(snap) else self.settings.video_height
        )
        warmup_w = (
            snap(self.settings.video_width, 24) if callable(snap) else self.settings.video_width
        )

        can_upload_cache = bool(
            not cache_seeded
            and self.settings.warmup_on_startup
            and self.settings.prewarm_api_url
            and self.settings.prewarm_secret
        )
        effective_compile_mode = _resolve_video_compile_mode(
            self.settings.video_compile_mode,
            cache_dir=cache_dir,
            build_for_upload=can_upload_cache,
        )

        extra_load_kwargs: dict[str, Any] = {}
        if self.settings.video_split_vae_instances:
            extra_load_kwargs["vae_decode_device"] = self.settings.device
            extra_load_kwargs["vae_pseudo_device"] = self.settings.device

        t0 = time.monotonic()
        logger.info(
            "Loading JoyAI runtime (dit=%s, warmup=%sx%s, compile_mode=%s, "
            "both_orientations=%s, skip_ref_compile=%s, fp8_img=%s, fp8_txt=%s, low_vram=%s)",
            dit_ckpt,
            warmup_w,
            warmup_h,
            effective_compile_mode,
            self.settings.video_warmup_both_orientations,
            self.settings.video_skip_ref_image_compile,
            os.environ.get("JOYOMNI_FP8_IMG", ""),
            os.environ.get("JOYOMNI_FP8_TXT", ""),
            os.environ.get("JOYOMNI_LOW_VRAM", ""),
        )
        with _patch_joyai_compile_and_warmup(
            streaming_mod=streaming_mod,
            compile_mode=effective_compile_mode,
            warmup_height=warmup_h,
            warmup_width=warmup_w,
            warmup_both_orientations=self.settings.video_warmup_both_orientations,
            skip_ref_image_compile=self.settings.video_skip_ref_image_compile,
            initial_prompt=initial_prompt,
            initial_ref_image=initial_ref_image,
        ):
            runtime = streaming_mod.JoyOmniRuntime.load(
                dit_ckpt,
                vae_ckpt=vae_ckpt,
                text_encoder_ckpt=text_encoder_ckpt,
                device=self.settings.device,
                seed=self.settings.video_seed,
                warmup_height=warmup_h,
                warmup_width=warmup_w,
                **extra_load_kwargs,
            )

        logger.info("JoyAI runtime loaded and warmed up in %.1fs", time.monotonic() - t0)

        if (
            can_upload_cache
            and effective_compile_mode != "none"
            and self.settings.prewarm_api_url
            and self.settings.prewarm_secret
        ):
            threading.Thread(
                target=_pack_and_upload_compile_cache,
                kwargs={
                    "cache_dir": cache_dir,
                    "width": warmup_w,
                    "height": warmup_h,
                    "compile_mode": effective_compile_mode,
                    "api_url": self.settings.prewarm_api_url,
                    "secret": self.settings.prewarm_secret,
                },
                daemon=True,
                name="compile-cache-upload",
            ).start()

        self._modules = _JoyAIModules(
            runtime=runtime,
            streaming=streaming_mod,
            serving=serving_mod,
        )

    def create_session(
        self,
        config: VideoSessionConfig,
        ref_image: Image.Image | None = None,
    ) -> VideoSession:
        return JoyAIVideoSession(self, config, ref_image)

    def close(self) -> None:
        self._modules = None
