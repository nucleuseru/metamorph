"""Active multiplexed voice + video WebRTC stream workers and engine-side A/V alignment."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
import time
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
from PIL import Image

from metamorph_engine.config import EngineSettings
from metamorph_engine.server.protocol import (
    FrameFlags,
    SyncTelemetry,
    Track,
)
from metamorph_engine.session.telemetry import TrackLatencyTracker
from metamorph_engine.video.base import (
    VideoFrameIn,
    VideoFrameOut,
    VideoGateEvent,
    VideoPipeline,
    VideoSession,
    VideoSessionConfig,
)
from metamorph_engine.voice.base import (
    VOICE_BLOCK_TIME_S,
    VOICE_SAMPLE_RATE,
    AudioChunkIn,
    AudioChunkOut,
    AudioSessionConfig,
    VoicePipeline,
    VoiceSession,
)
from metamorph_engine.webrtc.av_sync import (
    AUDIO_PUSH_CB,
    AV_SYNC_MAX_HOLD_MS,
    AV_SYNC_SAFETY_MARGIN_MS,
    VIDEO_PUSH_CB,
    EngineAVSyncAligner,
)
from metamorph_engine.webrtc.gst_peer import WEBRTC_OPUS_FRAME_SIZE_MS

logger = logging.getLogger("metamorph_engine.session.stream")

STATS_INTERVAL_S = 1.0


class ModalityForbiddenError(PermissionError):
    """Raised when a user targets a modality that is disabled or unauthorized."""


DEFAULT_VIDEO_PROMPT = (
    "Keep the person and scene temporally consistent while applying the requested edit."
)


class EngineStreamSession:
    """Manages one active multiplexed voice + video inference stream session."""

    def __init__(
        self,
        *,
        session_id: str,
        settings: EngineSettings,
        voice_pipeline: VoicePipeline | None = None,
        video_pipeline: VideoPipeline | None = None,
        voice_config: AudioSessionConfig | None = None,
        video_config: VideoSessionConfig | None = None,
        ref_image: Image.Image | None = None,
        on_video_out: VIDEO_PUSH_CB | None = None,
        on_audio_out: AUDIO_PUSH_CB | None = None,
        send_control_cb: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> None:
        self.session_id = session_id
        self._settings = settings
        self._voice_pipeline = voice_pipeline
        self._video_pipeline = video_pipeline
        self.voice_config = voice_config
        self.video_config = video_config
        self.ref_image = ref_image
        self._on_video_out = on_video_out
        self._on_audio_out = on_audio_out
        self._send_control_cb = send_control_cb

        self.voice_active = voice_pipeline is not None and voice_config is not None
        self.video_active = video_pipeline is not None and video_config is not None
        self._voice_session: VoiceSession | None = None
        self._video_session: VideoSession | None = None

        self._voice_executor = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="voice-worker")
            if self.voice_active
            else None
        )
        self._video_executor = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="video-worker")
            if self.video_active
            else None
        )
        self._egress_executor = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="video-egress")
            if self.video_active
            else None
        )

        block_time_s = voice_config.block_time_s if voice_config is not None else VOICE_BLOCK_TIME_S
        audio_chunks_per_s = 1000.0 / float(WEBRTC_OPUS_FRAME_SIZE_MS)
        self._voice_block_chunks = max(16, round(block_time_s * audio_chunks_per_s))
        self._voice_in_q: asyncio.Queue[AudioChunkIn | None] = asyncio.Queue(
            maxsize=self._voice_block_chunks + 12
        )
        self._video_in_q: asyncio.Queue[tuple[VideoFrameIn, float] | None] = asyncio.Queue(
            maxsize=8
        )

        self._voice_latency = TrackLatencyTracker(Track.AUDIO)
        self._video_latency = TrackLatencyTracker(Track.VIDEO)

        async def _emit_video(frame: VideoFrameOut, pts_ns: int, duration_ns: int) -> None:
            if self._closed or self._on_video_out is None:
                return
            self.frames_out_video += 1
            await self._on_video_out(frame, pts_ns, duration_ns)

        async def _emit_audio(
            samples: np.ndarray, sample_rate: int, pts_ns: int, duration_ns: int
        ) -> None:
            if self._closed or self._on_audio_out is None:
                return
            self.frames_out_audio += 1
            await self._on_audio_out(samples, sample_rate, pts_ns, duration_ns)

        video_chunk_frames = int(getattr(video_pipeline, "chunk_frames", 8))
        self._aligner = EngineAVSyncAligner(
            video_tracker=self._video_latency,
            audio_tracker=self._voice_latency,
            on_video_ready=_emit_video if self.video_active else None,
            on_audio_ready=_emit_audio if self.voice_active else None,
            video_enabled=self.video_active,
            audio_enabled=self.voice_active,
            video_fps=video_config.fps if video_config is not None else settings.video_fps,
            video_chunk_frames=video_chunk_frames,
            audio_slice_ms=WEBRTC_OPUS_FRAME_SIZE_MS,
            enabled=True,
            safety_margin_ms=AV_SYNC_SAFETY_MARGIN_MS,
            max_hold_ms=AV_SYNC_MAX_HOLD_MS,
        )

        self._last_speech_active: bool | None = None
        self._tasks: list[asyncio.Task[None]] = []
        self._egress_slots = threading.Semaphore(32)
        self._egress_poll_future: asyncio.Future[Any] | None = None
        self._closed = False
        self.frames_in_audio = 0
        self.frames_out_audio = 0
        self.frames_in_video = 0
        self.frames_out_video = 0

    def set_track_paused(
        self,
        *,
        video_paused: bool | None = None,
        audio_paused: bool | None = None,
    ) -> None:
        """Inform the engine-side A/V aligner when the browser pauses camera or mutes mic."""
        self._aligner.set_track_paused(video_paused=video_paused, audio_paused=audio_paused)

    async def start(self) -> None:
        """Create underlying streaming session(s) and launch worker tasks."""
        loop = asyncio.get_running_loop()
        self._aligner.start()

        if (
            self.video_active
            and self._video_pipeline is not None
            and self.video_config is not None
            and self._video_executor is not None
        ):
            vid_pipe = self._video_pipeline
            v_cfg = self.video_config
            r_img = self.ref_image
            self._video_session = await loop.run_in_executor(
                self._video_executor,
                lambda: vid_pipe.create_session(v_cfg, r_img),
            )
            self._tasks.append(
                asyncio.create_task(self._video_ingest_loop(), name="rtc-video-ingest")
            )
            self._tasks.append(
                asyncio.create_task(self._video_egress_loop(), name="rtc-video-egress")
            )

        if (
            self.voice_active
            and self._voice_pipeline is not None
            and self.voice_config is not None
            and self._voice_executor is not None
        ):
            self._voice_session = await loop.run_in_executor(
                self._voice_executor,
                self._voice_pipeline.create_session,
                self.voice_config,
            )
            self._tasks.append(
                asyncio.create_task(self._voice_worker_loop(), name="rtc-voice-worker")
            )

        self._tasks.append(asyncio.create_task(self._telemetry_loop(), name="rtc-telemetry"))

    async def submit_video_frame(self, frame: VideoFrameIn) -> None:
        """Route an incoming raw I420 video frame from GStreamer without blocking."""
        if self._closed or not self.video_active or self._video_session is None:
            return
        now_s = time.monotonic()
        self.frames_in_video += 1
        if self._video_in_q.full():
            with contextlib.suppress(asyncio.QueueEmpty):
                self._video_in_q.get_nowait()
        await self._video_in_q.put((frame, now_s))

    async def submit_audio_chunk(self, chunk: AudioChunkIn) -> None:
        """Route an incoming raw float32 PCM audio chunk from GStreamer without blocking."""
        if self._closed or not self.voice_active or self._voice_session is None:
            return
        now_s = time.monotonic()
        self._voice_latency.note_ingress(chunk.pts_us, now_s=now_s)
        self.frames_in_audio += 1
        if self._voice_in_q.full():
            # Shed oldest stale chunks down to ~1 block in one jump instead of dropping
            # isolated 20ms fragments on every packet during overload.
            while self._voice_in_q.qsize() >= self._voice_block_chunks:
                try:
                    self._voice_in_q.get_nowait()
                except asyncio.QueueEmpty:
                    break
        await self._voice_in_q.put(chunk)

    async def hot_swap(
        self,
        *,
        voice_config: AudioSessionConfig | None = None,
        ref_audio: np.ndarray | None = None,
        video_config: VideoSessionConfig | None = None,
        ref_image: Image.Image | None = None,
        update_ref_image: bool = False,
    ) -> None:
        """Apply live voice/video config or reference asset changes without interrupting WebRTC."""
        loop = asyncio.get_running_loop()

        if ref_audio is not None and self._voice_session is not None and self._voice_executor:
            v_sess = self._voice_session
            await loop.run_in_executor(
                self._voice_executor,
                lambda: v_sess.update_reference_audio(ref_audio, VOICE_SAMPLE_RATE),
            )

        if voice_config is not None and self._voice_session is not None and self._voice_executor:
            self.voice_config = voice_config
            v_sess = self._voice_session
            await loop.run_in_executor(
                self._voice_executor,
                lambda: v_sess.update_config(voice_config),
            )

        if (
            (video_config is not None or update_ref_image)
            and self._video_session is not None
            and self._video_executor is not None
        ):
            new_v_cfg = video_config if video_config is not None else self.video_config
            if new_v_cfg is not None:
                new_ref = ref_image if update_ref_image else self.ref_image
                self.video_config = new_v_cfg
                self.ref_image = new_ref
                self._aligner.set_video_fps(new_v_cfg.fps)
                vid_sess = self._video_session
                await loop.run_in_executor(
                    self._video_executor,
                    lambda: vid_sess.update_config(new_v_cfg, new_ref),
                )

    def sync_telemetry(self) -> SyncTelemetry:
        """Return live per-track inference latency and engine-side A/V hold telemetry."""
        v_lat = self._video_latency.get_telemetry().video_latency_ms if self.video_active else 0.0
        a_lat = self._voice_latency.get_telemetry().audio_latency_ms if self.voice_active else 0.0
        hold_v, hold_a = self._aligner.hold_ms()
        return SyncTelemetry(
            video_latency_ms=v_lat,
            audio_latency_ms=a_lat,
            av_hold_video_ms=hold_v,
            av_hold_audio_ms=hold_a,
        )

    async def flush_and_close(self) -> None:
        """Stop worker loops, aligner, and release pipeline sessions."""
        if self._closed:
            return
        self._closed = True
        self._egress_slots.release()

        with contextlib.suppress(asyncio.QueueFull):
            self._voice_in_q.put_nowait(None)
        with contextlib.suppress(asyncio.QueueFull):
            self._video_in_q.put_nowait(None)

        poll_fut = self._egress_poll_future
        for task in self._tasks:
            if not task.done():
                task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()

        await self._aligner.stop()

        if poll_fut is not None and not poll_fut.done():
            with contextlib.suppress(TimeoutError, asyncio.CancelledError, Exception):
                await asyncio.wait_for(asyncio.shield(poll_fut), timeout=1.0)

        loop = asyncio.get_running_loop()
        if self._voice_session is not None and self._voice_executor is not None:
            v_sess = self._voice_session
            self._voice_session = None
            await loop.run_in_executor(self._voice_executor, v_sess.close)
        if self._video_session is not None and self._video_executor is not None:
            vid_sess = self._video_session
            self._video_session = None
            await loop.run_in_executor(self._video_executor, vid_sess.close)

        if self._voice_executor is not None:
            self._voice_executor.shutdown(wait=False)
        if self._video_executor is not None:
            self._video_executor.shutdown(wait=False)
        if self._egress_executor is not None:
            self._egress_executor.shutdown(wait=False)

    async def _voice_worker_loop(self) -> None:
        loop = asyncio.get_running_loop()
        assert self._voice_executor is not None
        consecutive_errors = 0
        try:
            while not self._closed:
                chunk = await self._voice_in_q.get()
                if chunk is None or self._voice_session is None:
                    break
                v_sess = self._voice_session
                try:
                    outputs: list[AudioChunkOut] = await loop.run_in_executor(
                        self._voice_executor,
                        v_sess.push_audio,
                        chunk,
                    )
                    done_s = time.monotonic()
                    for out in outputs:
                        if self._closed:
                            break
                        self._voice_latency.note_egress(out.pts_us, completed_at_s=done_s)
                        speech_active = bool(out.flags & FrameFlags.SPEECH_ACTIVE)
                        if speech_active != self._last_speech_active:
                            self._last_speech_active = speech_active
                            await self._send_control_cb(
                                {"type": "speech_active", "active": speech_active}
                            )
                        self._aligner.submit_audio(out, now_s=done_s)
                    consecutive_errors = 0
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    consecutive_errors += 1
                    logger.exception(
                        "Voice worker error (%d/5 consecutive): %s", consecutive_errors, exc
                    )
                    if not self._closed:
                        await self._send_control_cb(
                            {"type": "error", "message": f"Voice error: {exc}"}
                        )
                    if consecutive_errors >= 5:
                        logger.error(
                            "Voice worker failed %d consecutive chunks; disabling voice track.",
                            consecutive_errors,
                        )
                        self.voice_active = False
                        break
        except asyncio.CancelledError:
            return

    async def _video_ingest_loop(self) -> None:
        loop = asyncio.get_running_loop()
        assert self._video_executor is not None
        try:
            while not self._closed:
                item = await self._video_in_q.get()
                if item is None or self._video_session is None:
                    break
                frame, ingress_s = item
                vid_sess = self._video_session
                gate_evt: VideoGateEvent | None = await loop.run_in_executor(
                    self._video_executor,
                    vid_sess.push_frame,
                    frame,
                )
                if gate_evt is None or gate_evt.frame_accepted:
                    self._video_latency.note_ingress(frame.pts_us, now_s=ingress_s)

                if gate_evt is not None and gate_evt.emit and not self._closed:
                    await self._send_control_cb(
                        {
                            "type": gate_evt.event_type,
                            "reason": gate_evt.reason,
                            **gate_evt.details,
                        }
                    )
        except asyncio.CancelledError:
            return
        except Exception as exc:
            logger.exception("Video ingest worker error: %s", exc)
            if not self._closed:
                await self._send_control_cb({"type": "error", "message": f"Video error: {exc}"})

    async def _video_egress_loop(self) -> None:
        loop = asyncio.get_running_loop()
        assert self._egress_executor is not None
        try:
            if self._video_session is None:
                return
            out_q: asyncio.Queue[tuple[VideoFrameOut | None, BaseException | None]] = (
                asyncio.Queue()
            )

            def _emit_cb(out: VideoFrameOut) -> None:
                acquired = False
                while not self._closed:
                    if self._egress_slots.acquire(timeout=0.05):
                        acquired = True
                        break
                if not acquired or self._closed:
                    if acquired:
                        self._egress_slots.release()
                    return
                try:
                    loop.call_soon_threadsafe(out_q.put_nowait, (out, None))
                except RuntimeError:
                    self._egress_slots.release()

            def _poll_thread() -> None:
                try:
                    while not self._closed:
                        active_sess = self._video_session
                        if active_sess is None:
                            break
                        active_sess.poll_outputs_stream(_emit_cb, timeout=0.05)
                except BaseException as exc:
                    with contextlib.suppress(RuntimeError):
                        loop.call_soon_threadsafe(out_q.put_nowait, (None, exc))
                    return
                with contextlib.suppress(RuntimeError):
                    loop.call_soon_threadsafe(out_q.put_nowait, (None, None))

            poll_future = loop.run_in_executor(self._egress_executor, _poll_thread)
            self._egress_poll_future = poll_future
            expect_chunk_start = True
            saw_chunk_flags = False
            try:
                while not self._closed:
                    item, err = await out_q.get()
                    if err is not None:
                        raise err
                    if item is None:
                        break
                    try:
                        if self._closed:
                            break
                        done_s = time.monotonic()
                        has_chunk_flags = bool(
                            item.flags & (FrameFlags.START_OF_CHUNK | FrameFlags.END_OF_CHUNK)
                        )
                        if has_chunk_flags:
                            saw_chunk_flags = True
                        is_chunk_start = (
                            bool(item.flags & FrameFlags.START_OF_CHUNK)
                            or expect_chunk_start
                            or not saw_chunk_flags
                        )
                        if is_chunk_start:
                            self._video_latency.note_egress(item.pts_us, completed_at_s=done_s)
                        if saw_chunk_flags:
                            expect_chunk_start = bool(item.flags & FrameFlags.END_OF_CHUNK)
                        self._aligner.submit_video(item, now_s=done_s)
                    finally:
                        self._egress_slots.release()
            finally:
                if self._egress_poll_future is poll_future:
                    self._egress_poll_future = None
                if not poll_future.done():
                    poll_future.cancel()
        except asyncio.CancelledError:
            return
        except Exception as exc:
            logger.exception("Video egress worker error: %s", exc)
            if not self._closed:
                await self._send_control_cb({"type": "error", "message": f"Video error: {exc}"})

    async def _telemetry_loop(self) -> None:
        interval = STATS_INTERVAL_S
        last_log_s = time.monotonic()
        prev_in_vid = 0
        prev_out_vid = 0
        prev_in_aud = 0
        prev_out_aud = 0
        try:
            while not self._closed:
                await asyncio.sleep(interval)
                if self._closed:
                    break
                telemetry = self.sync_telemetry()
                now_s = time.monotonic()
                dt_s = now_s - last_log_s
                if dt_s >= 5.0:
                    d_in_v = self.frames_in_video - prev_in_vid
                    d_out_v = self.frames_out_video - prev_out_vid
                    d_in_a = self.frames_in_audio - prev_in_aud
                    d_out_a = self.frames_out_audio - prev_out_aud
                    if d_in_v or d_out_v or d_in_a or d_out_a:
                        logger.info(
                            "Stream stats (vid_in_fps=%.1f, vid_out_fps=%.1f, vid_lat_ms=%.0f, "
                            "aud_in=%d, aud_out=%d, aud_lat_ms=%.0f, hold_v=%.0fms, hold_a=%.0fms)",
                            d_in_v / dt_s,
                            d_out_v / dt_s,
                            telemetry.video_latency_ms,
                            d_in_a,
                            d_out_a,
                            telemetry.audio_latency_ms,
                            telemetry.av_hold_video_ms,
                            telemetry.av_hold_audio_ms,
                        )
                    last_log_s = now_s
                    prev_in_vid = self.frames_in_video
                    prev_out_vid = self.frames_out_video
                    prev_in_aud = self.frames_in_audio
                    prev_out_aud = self.frames_out_audio
                await self._send_control_cb(
                    {
                        "type": "sync_stats",
                        "frames_in_video": self.frames_in_video,
                        "frames_in_audio": self.frames_in_audio,
                        "frames_out_video": self.frames_out_video,
                        "frames_out_audio": self.frames_out_audio,
                        **telemetry.model_dump(),
                    }
                )
        except asyncio.CancelledError:
            return
        except Exception:
            return
