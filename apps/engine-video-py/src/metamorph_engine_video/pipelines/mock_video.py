"""Full CPU simulation of the JoyAI-Video-Edit real-time RV2V/V2V pipeline.

Mirrors `JoyAIVideoPipeline` and `JoyAIVideoSession` (24px VAE alignment,
1-frame anchor + 4-frame chunking, backpressure gating, static-scene KV cache
freeze, rolling `max_temporal_ids` window, prompt/seed/ref-image conditioning,
streaming egress callback, structural vs in-place hot-swap, and realistic
RTX 5090 latency scaling) using only Pillow + NumPy — no GPU, PyTorch, or model
weights required.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import logging
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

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
from metamorph_engine_video.pipelines.video_joyai import is_h264_codec_available

logger = logging.getLogger("metamorph_engine_video.pipelines.mock_video")

_VAE_ALIGN_PX = 24
_REF_PIXELS_480P = 840 * 480


def snap_to_align(value: int, align: int = _VAE_ALIGN_PX) -> int:
    """Snap a spatial dimension to the nearest positive multiple of `align`."""
    return max(align, round(value / align) * align)


def _as_rgb_pil(img: Image.Image | None) -> Image.Image | None:
    if img is None:
        return None
    return img if img.mode == "RGB" else img.convert("RGB")


@dataclass(frozen=True, slots=True)
class _RefStyleStats:
    """Color transfer statistics + cached thumbnail extracted from reference image."""

    mean_rgb: np.ndarray  # shape (1, 1, 3) float32
    std_rgb: np.ndarray  # shape (1, 1, 3) float32
    thumb: Image.Image


@dataclass(frozen=True, slots=True)
class _QueuedChunk:
    """One decoded chunk queued for simulated GPU inference."""

    chunk_idx: int
    frames: list[tuple[Image.Image, VideoFrameIn]]


def _extract_ref_style(ref_image: Image.Image | None) -> _RefStyleStats | None:
    if ref_image is None:
        return None
    small = ref_image.resize((96, 96), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.float32)
    mean_rgb = np.mean(arr, axis=(0, 1), keepdims=True).astype(np.float32)
    std_rgb = np.maximum(np.std(arr, axis=(0, 1), keepdims=True), 12.0).astype(np.float32)
    thumb = ref_image.copy()
    thumb.thumbnail((72, 72), Image.Resampling.BILINEAR)
    return _RefStyleStats(mean_rgb=mean_rgb, std_rgb=std_rgb, thumb=thumb)


def _prompt_tint_rgb(prompt: str, seed: int) -> np.ndarray:
    """Derive a subtle, deterministic RGB color-grade multiplier from `(prompt, seed)`."""
    digest = hashlib.blake2b(f"{prompt.strip()}|{seed}".encode(), digest_size=6).digest()
    # Gentle multiplier in [0.90, 1.12] per channel so edits look distinct without washing out video
    channels = np.array(
        [0.90 + (digest[i] / 255.0) * 0.22 for i in range(3)],
        dtype=np.float32,
    )
    return channels.reshape((1, 1, 3))


class SimulatedVideoSession(VideoSession):
    """Stateful CPU simulation of `JoyAIVideoSession` with real chunking & KV tracking."""

    def __init__(
        self,
        pipeline: SimulatedVideoPipeline,
        config: VideoSessionConfig,
        ref_image: Image.Image | None,
    ) -> None:
        self._pipeline = pipeline
        self._config = config
        self._raw_ref_image: Image.Image | None = ref_image
        self._ref_image = _as_rgb_pil(ref_image)
        self._chunk_size = max(1, pipeline.chunk_frames)

        self._lock = threading.Lock()
        self._out_seq = 0
        self._closed = threading.Event()
        self._in_queue: queue.Queue[_QueuedChunk | None] = queue.Queue()
        self._out_queue: queue.Queue[list[VideoFrameOut]] = queue.Queue()

        # Per-stream state (reset on structural hot-swap)
        self._width = snap_to_align(config.width)
        self._height = snap_to_align(config.height)
        self._output_codec = self._resolve_output_codec(config)
        self._ref_style = _extract_ref_style(self._ref_image)
        self._prompt_tint = _prompt_tint_rgb(config.prompt, config.seed)
        self._chunk_idx = 0
        self._pending: list[tuple[Image.Image, VideoFrameIn]] = []
        self._inflight = 0
        self._prev_last_gray: np.ndarray | None = None
        self._kv_len = 0
        self._frozen_chunks = 0
        self._generation = 0

        self._worker = threading.Thread(
            target=self._worker_loop,
            name="sim-video-worker",
            daemon=True,
        )
        self._worker.start()

    @staticmethod
    def _resolve_output_codec(config: VideoSessionConfig) -> VideoCodec:
        requested = video_codec_from_name(config.output_codec)
        if requested == VideoCodec.H264_ANNEXB and not is_h264_codec_available():
            logger.warning("H.264 requested but av/cv2 unavailable; falling back to MJPEG output.")
            return VideoCodec.MJPEG
        # CPU simulator emits MJPEG frames directly even if H.264 packages exist,
        # keeping zero-dependency portability while respecting codec validation.
        return VideoCodec.MJPEG

    def inflight_chunks(self) -> int:
        """Return number of chunks currently queued or executing in the worker."""
        with self._lock:
            return self._inflight

    def push_frame(self, frame: VideoFrameIn) -> VideoGateEvent | None:
        if self._closed.is_set():
            return None

        max_inflight = self._pipeline.settings.video_max_inflight_chunks
        with self._lock:
            if max_inflight and self._inflight >= max_inflight:
                return VideoGateEvent(event_type="dropped", reason="backpressure")

        try:
            with Image.open(io.BytesIO(frame.payload)) as im:
                rgb_img = im.convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError):
            logger.warning("Dropping corrupt/undecodable video frame seq=%s", frame.seq)
            return VideoGateEvent(event_type="dropped", reason="invalid_frame")

        with self._lock:
            if self._closed.is_set():
                return None
            if max_inflight and self._inflight >= max_inflight:
                return VideoGateEvent(event_type="dropped", reason="backpressure")

            self._pending.append((rgb_img, frame))
            needed = 1 if self._chunk_idx == 0 else self._chunk_size
            if len(self._pending) >= needed:
                batch = self._pending[:needed]
                del self._pending[:needed]
                chunk = _QueuedChunk(chunk_idx=self._chunk_idx, frames=batch)
                self._chunk_idx += 1
                self._inflight += 1
                self._in_queue.put(chunk)
        return None

    def _worker_loop(self) -> None:
        while not self._closed.is_set():
            try:
                item = self._in_queue.get(timeout=0.05)
            except queue.Empty:
                continue
            if item is None:
                return

            t_start = time.monotonic()
            try:
                with self._lock:
                    cfg = self._config
                    width = self._width
                    height = self._height
                    ref_style = self._ref_style
                    prompt_tint = self._prompt_tint
                    generation = self._generation

                out_chunk = self._process_chunk(
                    item,
                    cfg=cfg,
                    width=width,
                    height=height,
                    ref_style=ref_style,
                    prompt_tint=prompt_tint,
                    t_start=t_start,
                )

                with self._lock:
                    still_current = generation == self._generation and not self._closed.is_set()
                if still_current and out_chunk:
                    self._out_queue.put(out_chunk)
            finally:
                with self._lock:
                    self._inflight = max(0, self._inflight - 1)

    def _process_chunk(
        self,
        chunk: _QueuedChunk,
        *,
        cfg: VideoSessionConfig,
        width: int,
        height: int,
        ref_style: _RefStyleStats | None,
        prompt_tint: np.ndarray,
        t_start: float,
    ) -> list[VideoFrameOut]:
        # 1. Resize incoming frames to snapped (width, height) and evaluate static-scene diff
        resized_imgs = [
            img
            if img.size == (width, height)
            else img.resize((width, height), Image.Resampling.BILINEAR)
            for img, _ in chunk.frames
        ]
        last_gray = np.asarray(resized_imgs[-1].convert("L"), dtype=np.float32)

        static_frozen = False
        diff_val = 255.0
        if self._prev_last_gray is not None and self._prev_last_gray.shape == last_gray.shape:
            diff_val = float(np.mean(np.abs(last_gray - self._prev_last_gray)))
            if (
                cfg.freeze_kv_on_static
                and chunk.chunk_idx > 0
                and diff_val < cfg.static_diff_thresh
            ):
                static_frozen = True

        if static_frozen:
            self._frozen_chunks += 1
        else:
            self._prev_last_gray = last_gray
            max_kv = cfg.max_temporal_ids if cfg.max_temporal_ids is not None else 64
            self._kv_len = min(max_kv, self._kv_len + 1)

        est_ms = self._pipeline.estimate_chunk_latency_ms(
            width=width,
            height=height,
            num_inference_steps=cfg.num_inference_steps,
            chunk_idx=chunk.chunk_idx,
            static_frozen=static_frozen,
        )

        # 2. Render visually distinct RV2V/V2V output frames in pure Pillow + NumPy
        max_kv_label = str(cfg.max_temporal_ids) if cfg.max_temporal_ids is not None else "inf"
        hud_line1 = (
            f"SIM GPU | {width}x{height} | {cfg.num_inference_steps}st | "
            f"KV {self._kv_len}/{max_kv_label} | {est_ms:.0f}ms"
            + (" [FROZEN]" if static_frozen else "")
        )
        prompt_short = cfg.prompt.strip()
        if len(prompt_short) > 48:
            prompt_short = prompt_short[:45] + "..."

        total = len(chunk.frames)
        outputs: list[VideoFrameOut] = []
        quality = max(10, min(95, cfg.output_quality))

        for idx, (resized, frame_in) in enumerate(zip(resized_imgs, chunk.frames, strict=True)):
            del frame_in
            orig_frame = chunk.frames[idx][1]
            jpeg_bytes = self._render_frame(
                resized,
                ref_style=ref_style,
                prompt_tint=prompt_tint,
                hud_line1=hud_line1,
                hud_line2=prompt_short,
                quality=quality,
            )
            self._out_seq += 1
            flags = FrameFlags.KEYFRAME
            if idx == total - 1:
                flags |= FrameFlags.END_OF_CHUNK
            outputs.append(
                VideoFrameOut(
                    payload=jpeg_bytes,
                    codec=self._output_codec,
                    seq=self._out_seq,
                    pts_us=orig_frame.pts_us,
                    flags=flags,
                )
            )

        # 3. Pace total chunk turnaround to match realistic RTX 5090 latency
        if self._pipeline.simulate_latency:
            elapsed_s = time.monotonic() - t_start
            remaining_s = (est_ms / 1000.0) - elapsed_s
            if remaining_s > 0.0:
                self._closed.wait(timeout=remaining_s)

        if cfg.profile_timings:
            total_ms = (time.monotonic() - t_start) * 1000.0
            logger.info(
                "[sim-video] chunk=%d frames=%d res=%dx%d steps=%d kv=%d/%s "
                "diff=%.2f frozen=%s total=%.1fms (target=%.1fms)",
                chunk.chunk_idx,
                total,
                width,
                height,
                cfg.num_inference_steps,
                self._kv_len,
                max_kv_label,
                diff_val,
                static_frozen,
                total_ms,
                est_ms,
            )

        return outputs

    @staticmethod
    def _render_frame(
        img: Image.Image,
        *,
        ref_style: _RefStyleStats | None,
        prompt_tint: np.ndarray,
        hud_line1: str,
        hud_line2: str,
        quality: int,
    ) -> bytes:
        arr = np.asarray(img, dtype=np.float32)

        # Apply subtle prompt/seed color grade
        styled = arr * prompt_tint

        # If reference image is set, blend its RGB color statistics (fast RV2V visual cue)
        if ref_style is not None:
            src_mean = np.mean(styled, axis=(0, 1), keepdims=True)
            src_std = np.maximum(np.std(styled, axis=(0, 1), keepdims=True), 12.0)
            transferred = (styled - src_mean) * (ref_style.std_rgb / src_std) + ref_style.mean_rgb
            styled = 0.65 * styled + 0.35 * transferred

        out_img = Image.fromarray(np.clip(styled, 0.0, 255.0).astype(np.uint8), mode="RGB")

        buf = io.BytesIO()
        out_img.save(buf, format="JPEG", quality=quality)
        return buf.getvalue()

    def poll_outputs_stream(
        self,
        on_frame: Callable[[VideoFrameOut], None],
        timeout: float = 0.05,
    ) -> int:
        """Wait for one decoded chunk and invoke `on_frame` per output frame."""
        try:
            batch = self._out_queue.get(timeout=timeout)
        except queue.Empty:
            return 0
        for frame in batch:
            on_frame(frame)
        return len(batch)

    def poll_outputs(self, timeout: float = 0.05) -> list[VideoFrameOut]:
        out_frames: list[VideoFrameOut] = []
        self.poll_outputs_stream(out_frames.append, timeout=timeout)
        return out_frames

    def update_config(self, config: VideoSessionConfig, ref_image: Image.Image | None) -> None:
        with self._lock:
            same_ref = (ref_image is self._raw_ref_image) or (ref_image is self._ref_image)
            norm_ref = self._ref_image if same_ref else _as_rgb_pil(ref_image)
            structural_unchanged = (
                config.prompt == self._config.prompt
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
            if structural_unchanged:
                self._config = config
                return

            # Structural hot-swap: reset chunking & KV cache (mirrors JoyAIVideoSession)
            self._config = config
            self._raw_ref_image = ref_image
            self._ref_image = norm_ref
            self._width = snap_to_align(config.width)
            self._height = snap_to_align(config.height)
            self._output_codec = self._resolve_output_codec(config)
            self._ref_style = _extract_ref_style(self._ref_image)
            self._prompt_tint = _prompt_tint_rgb(config.prompt, config.seed)
            self._chunk_idx = 0
            self._pending.clear()
            self._prev_last_gray = None
            self._kv_len = 0
            self._frozen_chunks = 0
            self._generation += 1

        if self._pipeline.simulate_latency:
            # Brief re-conditioning pause for new prompt / reference image encoding
            time.sleep(0.04)

    def close(self) -> None:
        if self._closed.is_set():
            return
        self._closed.set()
        with contextlib.suppress(queue.Full):
            self._in_queue.put_nowait(None)
        self._worker.join(timeout=min(2.0, self._pipeline.settings.video_session_close_timeout_s))


class SimulatedVideoPipeline(VideoPipeline):
    """Full CPU simulator for JoyAI-Video-Edit streaming RV2V/V2V inference."""

    def __init__(
        self,
        settings: VideoEngineSettings,
        *,
        chunk_frames: int = 4,
        simulate_latency: bool = True,
    ) -> None:
        self.settings = settings
        self.chunk_frames = max(1, chunk_frames)
        self.simulate_latency = simulate_latency
        self.infer_lock = threading.Lock()
        self._warmed = False

    def estimate_chunk_latency_ms(
        self,
        *,
        width: int,
        height: int,
        num_inference_steps: int,
        chunk_idx: int,
        static_frozen: bool,
    ) -> float:
        """Estimate RTX 5090 JoyAI-Video-Edit chunk latency (ms) from current settings."""
        res_scale = (width * height) / float(_REF_PIXELS_480P)
        compile_mode = self.settings.video_compile_mode
        if compile_mode == "none":
            compile_scale = 1.40
        elif compile_mode == "default":
            compile_scale = 1.08
        else:
            compile_scale = 1.0

        # At 840x480, 2 steps, compiled xVAE: ~35ms/step DiT + ~28ms VAE + ~12ms overhead ≈ 110ms
        dit_ms = num_inference_steps * 35.0 * res_scale
        vae_ms = 28.0 * res_scale * compile_scale
        overhead_ms = 12.0

        total_ms = dit_ms + vae_ms + overhead_ms
        if chunk_idx == 0:
            # Chunk 0 is 1 frame (faster VAE/DiT) + text/ref-image conditioning
            total_ms = total_ms * 0.65 + 40.0
        elif static_frozen:
            # Static KV cache reuse skips KV append overhead
            total_ms *= 0.85

        return max(10.0, total_ms)

    def warmup(
        self,
        *,
        initial_prompt: str | None = None,
        initial_ref_image: Image.Image | None = None,
    ) -> None:
        if self._warmed:
            return
        t0 = time.monotonic()
        warmup_w = snap_to_align(self.settings.video_width)
        warmup_h = snap_to_align(self.settings.video_height)

        if self.settings.warmup_on_startup and self.simulate_latency:
            # Short simulated warmup (slightly longer if warming both orientations)
            base_s = 0.25 if not self.settings.video_warmup_both_orientations else 0.40
            if not self.settings.video_skip_ref_image_compile:
                base_s += 0.15
            time.sleep(base_s)

        self._warmed = True
        est_ms = self.estimate_chunk_latency_ms(
            width=warmup_w,
            height=warmup_h,
            num_inference_steps=self.settings.video_num_inference_steps,
            chunk_idx=1,
            static_frozen=False,
        )
        logger.info(
            "Simulated JoyAI video pipeline warmed up in %.2fs (res=%dx%d, fps=%d, "
            "steps=%d, chunk=%d, compile_mode=%s, has_prompt=%s, has_ref=%s, est_chunk=%.0fms)",
            time.monotonic() - t0,
            warmup_w,
            warmup_h,
            self.settings.video_fps,
            self.settings.video_num_inference_steps,
            self.chunk_frames,
            self.settings.video_compile_mode,
            bool(initial_prompt),
            initial_ref_image is not None,
            est_ms,
        )

    def create_session(
        self,
        config: VideoSessionConfig,
        ref_image: Image.Image | None = None,
    ) -> VideoSession:
        return SimulatedVideoSession(self, config, ref_image)

    def close(self) -> None:
        self._warmed = False
