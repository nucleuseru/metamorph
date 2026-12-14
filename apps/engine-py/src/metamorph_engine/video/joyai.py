"""Real-time JoyAI-Video-Edit (RV2V / V2V) pipeline wrapper."""

from __future__ import annotations

import contextlib
import dataclasses
import importlib
import logging
import os
import sys
import threading
import time
from collections.abc import Callable, Generator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from PIL import Image

from metamorph_engine.config import EngineSettings
from metamorph_engine.server.protocol import FrameFlags, VideoCodec
from metamorph_engine.video import cache as video_cache
from metamorph_engine.video import codecs as video_codecs
from metamorph_engine.video.accel import (
    _GpuNv12Chunk,
    install_joyai_runtime_hooks,
)
from metamorph_engine.video.base import (
    VideoFrameIn,
    VideoFrameOut,
    VideoGateEvent,
    VideoPipeline,
    VideoSession,
    VideoSessionConfig,
)
from metamorph_engine.video.upscaler import SpanVideoUpscaler

logger = logging.getLogger("metamorph_engine.video.joyai")

VIDEO_WARMUP_BOTH_ORIENTATIONS = False
VIDEO_SKIP_REF_IMAGE_COMPILE = True
VIDEO_SPLIT_VAE_INSTANCES = True
VIDEO_SESSION_CLOSE_TIMEOUT_S = 5.0
VIDEO_MAX_INFLIGHT_CHUNKS = 4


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


class JoyAIVideoSession(VideoSession):
    """Wraps `JoyOmniV2VStreamingSession` with H.264 Annex-B codecs & PTS propagation."""

    def __init__(
        self,
        pipeline: JoyAIVideoPipeline,
        config: VideoSessionConfig,
        ref_image: Image.Image | None,
    ) -> None:
        self._pipeline = pipeline
        self._config = config
        self._raw_ref_image: Image.Image | None = ref_image
        self._ref_image = video_codecs._as_rgb_pil(ref_image)
        self._lock = threading.Lock()
        self._decode_lock = threading.Lock()
        self._encode_lock = threading.Lock()
        self._h264_decoder: video_codecs._H264Decoder | None = None
        self._h264_encoder: Any | None = None
        self._nvenc_encoder: video_codecs._NvencH264Encoder | None = None
        self._nvenc_failed = False
        self._output_codec = VideoCodec.H264_ANNEXB
        self._out_seq = 0
        self._session: Any | None = None
        self._create_streaming_session(config, self._ref_image)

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

        self._output_codec = VideoCodec.H264_ANNEXB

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
            output_codec="h264",
        )
        self._session = runtime.create_v2v_session(
            prompt=config.prompt,
            settings=settings,
            ref_image=ref_image,
        )

    def _decode_frame(self, frame: VideoFrameIn) -> Any | None:
        if frame.codec != VideoCodec.H264_ANNEXB:
            raise ValueError(f"Unsupported video codec {frame.codec}; expected H264_ANNEXB.")
        with self._decode_lock:
            if self._h264_decoder is None:
                self._h264_decoder = video_codecs._H264Decoder()
            return self._h264_decoder.decode_one(frame.payload)

    def push_frame(self, frame: VideoFrameIn) -> VideoGateEvent | None:
        with self._lock:
            session = self._session
            if session is None:
                return None

        try:
            image = self._decode_frame(frame)
        except (OSError, ValueError):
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
            if VIDEO_MAX_INFLIGHT_CHUNKS and session.inflight_chunks() >= VIDEO_MAX_INFLIGHT_CHUNKS:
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

        if not isinstance(items[0], (bytes, bytearray, memoryview)):
            with self._encode_lock:
                want_nvenc = (
                    isinstance(items[0], _GpuNv12Chunk)
                    and self._pipeline.settings.video_use_nvenc
                    and not self._nvenc_failed
                    and video_codecs.is_nvenc_available()
                )
                if want_nvenc:
                    progress = [0, 0]
                    try:
                        if self._nvenc_encoder is None:
                            self._nvenc_encoder = video_codecs._NvencH264Encoder(
                                self._config.output_quality,
                                bitrate=self._config.output_bitrate,
                                fps=self._config.fps,
                            )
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
                        with contextlib.suppress(Exception):
                            streaming_mod = self._pipeline.require_modules().streaming
                            streaming_mod.JoyOmniV2VStreamingSession._metamorph_use_nvenc_pack = (
                                False
                            )
                        if self._nvenc_encoder is not None:
                            self._nvenc_encoder.close()
                            self._nvenc_encoder = None
                        done_idx, done_pkts = progress
                        rem_items = items[done_idx:]
                        rem_metas = metas[done_idx:] if done_idx < len(metas) else metas[-1:]
                        if not rem_items:
                            return done_pkts
                        if self._h264_encoder is None:
                            self._h264_encoder = video_codecs._H264Encoder(
                                self._config.output_quality,
                                bitrate=self._config.output_bitrate,
                                fps=self._config.fps,
                            )
                        else:
                            self._h264_encoder.set_quality(self._config.output_quality)
                        return done_pkts + self._emit_h264_with_encoder(
                            self._h264_encoder, rem_items, rem_metas, on_frame
                        )

                if self._h264_encoder is None:
                    self._h264_encoder = video_codecs._H264Encoder(
                        self._config.output_quality,
                        bitrate=self._config.output_bitrate,
                        fps=self._config.fps,
                    )
                else:
                    self._h264_encoder.set_quality(self._config.output_quality)
                return self._emit_h264_with_encoder(self._h264_encoder, items, metas, on_frame)

        return 0

    def poll_outputs(self, timeout: float = 0.05) -> list[VideoFrameOut]:
        out_frames: list[VideoFrameOut] = []
        self.poll_outputs_stream(out_frames.append, timeout=timeout)
        return out_frames

    def update_config(self, config: VideoSessionConfig, ref_image: Image.Image | None) -> None:
        with self._lock:
            same_ref = (ref_image is self._raw_ref_image) or (ref_image is self._ref_image)
            norm_ref = self._ref_image if same_ref else video_codecs._as_rgb_pil(ref_image)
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
                old.close(timeout=VIDEO_SESSION_CLOSE_TIMEOUT_S)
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
            session.close(timeout=VIDEO_SESSION_CLOSE_TIMEOUT_S)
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


def _configure_gpu_joyomni_env() -> None:
    """Auto-select per-GPU JoyOmni defaults without overriding explicit env vars."""
    is_geforce = False
    total_vram_gib = 0.0
    with contextlib.suppress(Exception):
        torch_mod = importlib.import_module("torch")
        if torch_mod.cuda.is_available():
            device_name = str(torch_mod.cuda.get_device_name(0)).lower()
            is_geforce = "geforce" in device_name
            total_vram_gib = float(torch_mod.cuda.get_device_properties(0).total_memory) / (
                1024.0**3
            )

    os.environ.setdefault("JOYOMNI_FA4_ATTN", "0")
    os.environ.setdefault("JOYOMNI_SAGE_ATTN", "1" if is_geforce else "0")
    os.environ.setdefault("JOYOMNI_FP8_FAST_ACCUM", "1" if is_geforce else "0")
    os.environ.setdefault("JOYOMNI_LOW_VRAM", "0" if total_vram_gib >= 64.0 else "1")


@dataclasses.dataclass(frozen=True, slots=True)
class _PreparedVideoAssets:
    """Zero-CUDA cold-start assets resolved before GPU model loading."""

    dit_ckpt: str
    vae_ckpt: str
    text_encoder_ckpt: str
    cache_dir: Path
    cache_seeded: bool


class JoyAIVideoPipeline(VideoPipeline):
    """JoyAI-Video-Edit streaming RV2V/V2V runtime wrapper."""

    def __init__(self, settings: EngineSettings) -> None:
        self.settings = settings
        self.infer_lock = threading.Lock()
        self._modules: _JoyAIModules | None = None
        self._upscaler: SpanVideoUpscaler | None = None
        self._prepared: _PreparedVideoAssets | None = None

    def require_modules(self) -> _JoyAIModules:
        """Return loaded JoyAI runtime & serving modules."""
        if self._modules is None:
            raise RuntimeError("JoyAI video pipeline is not loaded; call warmup() first.")
        return self._modules

    def prepare(self) -> _PreparedVideoAssets:
        """Resolve vendor path, seed compile cache, and download checkpoints without CUDA work."""
        if self._prepared is not None:
            return self._prepared

        deploy_dir = self.settings.resolved_vendor_dir / "JoyAI-Video-Edit" / "deploy"
        if not deploy_dir.is_dir():
            raise FileNotFoundError(
                f"vendor/JoyAI-Video-Edit/deploy directory not found at {deploy_dir}"
            )
        if str(deploy_dir) not in sys.path:
            sys.path.insert(0, str(deploy_dir))

        _configure_gpu_joyomni_env()
        cache_dir = Path(self.settings.video_cache_dir)
        model_dir = Path(self.settings.video_model_dir)
        inductor_dir = video_cache._configure_compile_cache_env(cache_dir)

        cache_url = self.settings.video_compile_cache_url
        cache_seeded = video_cache._dir_has_files(inductor_dir)
        if cache_url and not cache_seeded:
            with ThreadPoolExecutor(max_workers=2, thread_name_prefix="video-coldstart") as pool:
                fut_cache = pool.submit(
                    video_cache._configure_and_seed_compile_cache,
                    cache_dir,
                    cache_url,
                )
                fut_models = pool.submit(
                    video_cache._ensure_video_models_downloaded,
                    model_dir,
                )
                cache_seeded = bool(fut_cache.result())
                dit_ckpt, vae_ckpt, text_encoder_ckpt = fut_models.result()
        else:
            dit_ckpt, vae_ckpt, text_encoder_ckpt = video_cache._ensure_video_models_downloaded(
                model_dir,
            )

        self._prepared = _PreparedVideoAssets(
            dit_ckpt=dit_ckpt,
            vae_ckpt=vae_ckpt,
            text_encoder_ckpt=text_encoder_ckpt,
            cache_dir=cache_dir,
            cache_seeded=cache_seeded,
        )
        return self._prepared

    def warmup(
        self,
        *,
        initial_prompt: str | None = None,
        initial_ref_image: Image.Image | None = None,
    ) -> None:
        if self._modules is not None:
            return

        prepared = self.prepare()
        dit_ckpt = prepared.dit_ckpt
        vae_ckpt = prepared.vae_ckpt
        text_encoder_ckpt = prepared.text_encoder_ckpt
        cache_dir = prepared.cache_dir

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

        # Snap warmup dimensions to xVAE 24px alignment (stem.stride=3 * 8) so warmup never asserts
        snap = getattr(serving_mod, "_snap_to_align", None)
        warmup_h = (
            snap(self.settings.video_height, 24) if callable(snap) else self.settings.video_height
        )
        warmup_w = (
            snap(self.settings.video_width, 24) if callable(snap) else self.settings.video_width
        )

        if self.settings.video_upscale and (
            warmup_w < self.settings.video_output_width
            or warmup_h < self.settings.video_output_height
        ):
            self._upscaler = SpanVideoUpscaler(
                model_path=self.settings.video_upscaler_model_path,
                target_width=self.settings.video_output_width,
                target_height=self.settings.video_output_height,
                device=self.settings.device,
            )
        else:
            self._upscaler = None

        install_joyai_runtime_hooks(
            use_nvenc_pack=self.settings.video_use_nvenc,
            upscaler=self._upscaler,
        )

        if not self.settings.warmup_on_startup:
            os.environ.setdefault("JOYOMNI_SKIP_LOAD_WARMUP", "1")

        upload_url = self.settings.video_compile_cache_upload_url
        build_for_upload = bool(upload_url and not prepared.cache_seeded)
        effective_compile_mode = video_cache._resolve_video_compile_mode(
            self.settings.video_compile_mode,
            cache_dir=cache_dir,
            build_for_upload=build_for_upload,
        )

        extra_load_kwargs: dict[str, Any] = {}
        if VIDEO_SPLIT_VAE_INSTANCES:
            extra_load_kwargs["vae_decode_device"] = self.settings.device
            extra_load_kwargs["vae_pseudo_device"] = self.settings.device

        t0 = time.monotonic()
        logger.info(
            "Loading JoyAI runtime (dit=%s, warmup=%sx%s, compile_mode=%s, "
            "both_orientations=%s, skip_ref_compile=%s, fp8_img=%s, fp8_txt=%s, "
            "sage_attn=%s, fp8_fast_accum=%s, low_vram=%s)",
            dit_ckpt,
            warmup_w,
            warmup_h,
            effective_compile_mode,
            VIDEO_WARMUP_BOTH_ORIENTATIONS,
            VIDEO_SKIP_REF_IMAGE_COMPILE,
            os.environ.get("JOYOMNI_FP8_IMG", ""),
            os.environ.get("JOYOMNI_FP8_TXT", ""),
            os.environ.get("JOYOMNI_SAGE_ATTN", ""),
            os.environ.get("JOYOMNI_FP8_FAST_ACCUM", ""),
            os.environ.get("JOYOMNI_LOW_VRAM", ""),
        )
        with _patch_joyai_compile_and_warmup(
            streaming_mod=streaming_mod,
            compile_mode=effective_compile_mode,
            warmup_height=warmup_h,
            warmup_width=warmup_w,
            warmup_both_orientations=VIDEO_WARMUP_BOTH_ORIENTATIONS,
            skip_ref_image_compile=VIDEO_SKIP_REF_IMAGE_COMPILE,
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

        if upload_url and not prepared.cache_seeded and effective_compile_mode != "none":
            threading.Thread(
                target=video_cache._pack_and_upload_compile_cache,
                args=(cache_dir, upload_url, effective_compile_mode),
                daemon=True,
                name="compile-cache-s3-upload",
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
