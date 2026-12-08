"""Active multiplexed voice + video WebSocket stream workers and egress."""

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
    AudioCodec,
    BootstrapStatus,
    FrameFlags,
    SyncTelemetry,
    Track,
    VideoCodec,
    pack_frame,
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
    AudioChunkIn,
    AudioChunkOut,
    AudioSessionConfig,
    VoicePipeline,
    VoiceSession,
)
from metamorph_engine.voice.dsp import decode_pcm_bytes

logger = logging.getLogger("metamorph_engine.session.stream")


class ModalityForbiddenError(PermissionError):
    """Raised when a user targets a modality that is disabled or unauthorized."""


DEFAULT_VIDEO_PROMPT = (
    "Keep the person and scene temporally consistent while applying the requested edit."
)


class EngineStreamSession:
    """Manages one active multiplexed voice + video WebSocket media session."""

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
        send_bytes_cb: Callable[[bytes], Awaitable[None]],
        send_json_cb: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> None:
        self.session_id = session_id
        self._settings = settings
        self._voice_pipeline = voice_pipeline
        self._video_pipeline = video_pipeline
        self.voice_config = voice_config
        self.video_config = video_config
        self.ref_image = ref_image
        self._send_bytes_cb = send_bytes_cb
        self._send_json_cb = send_json_cb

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

        self._voice_in_q: asyncio.Queue[AudioChunkIn | None] = asyncio.Queue(maxsize=32)
        self._video_in_q: asyncio.Queue[tuple[VideoFrameIn, float] | None] = asyncio.Queue(
            maxsize=24
        )

        self._voice_latency = TrackLatencyTracker(Track.AUDIO)
        self._video_latency = TrackLatencyTracker(Track.VIDEO)
        self._tasks: list[asyncio.Task[None]] = []
        self._egress_slots = threading.Semaphore(32)
        self._egress_poll_future: asyncio.Future[Any] | None = None
        self._closed = False
        self.frames_in_audio = 0
        self.frames_out_audio = 0
        self.frames_in_video = 0
        self.frames_out_video = 0

    def started_payload(self, assets: BootstrapStatus) -> dict[str, Any]:
        """Build the JSON `started` control message for the WebSocket client."""
        v_cfg = self.video_config
        a_cfg = self.voice_config
        return {
            "type": "started",
            "session_id": self.session_id,
            "voice_active": self.voice_active,
            "video_active": self.video_active,
            "video_config": (
                {
                    "input_codec": v_cfg.input_codec,
                    "output_codec": v_cfg.output_codec,
                    "width": v_cfg.width,
                    "height": v_cfg.height,
                    "fps": v_cfg.fps,
                }
                if self.video_active and v_cfg is not None
                else None
            ),
            "audio_config": (
                {
                    "input_codec": a_cfg.input_codec.name.lower(),
                    "output_codec": a_cfg.output_codec.name.lower(),
                    "input_sample_rate": a_cfg.input_sample_rate,
                    "output_sample_rate": a_cfg.output_sample_rate,
                    "block_time_s": a_cfg.block_time_s,
                }
                if self.voice_active and a_cfg is not None
                else None
            ),
            "assets": assets.model_dump(),
        }

    async def start(self) -> None:
        """Create underlying streaming session(s) and launch worker tasks."""
        loop = asyncio.get_running_loop()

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
                asyncio.create_task(self._video_ingest_loop(), name="ws-video-ingest")
            )
            self._tasks.append(
                asyncio.create_task(self._video_egress_loop(), name="ws-video-egress")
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
                asyncio.create_task(self._voice_worker_loop(), name="ws-voice-worker")
            )

        self._tasks.append(asyncio.create_task(self._telemetry_loop(), name="ws-telemetry"))

    async def submit_binary_frame(
        self,
        *,
        track: Track,
        codec: int,
        flags: FrameFlags,
        seq: int,
        pts_us: int,
        payload: memoryview,
    ) -> None:
        """Route an incoming video or audio binary frame without blocking."""
        if self._closed:
            return

        if track == Track.VIDEO:
            if not self.video_active or self._video_session is None:
                await self._send_json_cb(
                    {"type": "error", "message": "Video modality is not active in this session."}
                )
                return
            now_s = time.monotonic()
            self.frames_in_video += 1
            v_frame = VideoFrameIn(
                payload=bytes(payload),
                codec=VideoCodec(codec),
                seq=seq,
                pts_us=pts_us,
                flags=flags,
            )
            if self._video_in_q.full():
                if flags & FrameFlags.KEYFRAME:
                    while True:
                        try:
                            self._video_in_q.get_nowait()
                        except asyncio.QueueEmpty:
                            break
                else:
                    return
            await self._video_in_q.put((v_frame, now_s))
            return

        if track == Track.AUDIO:
            if not self.voice_active or self._voice_session is None or self.voice_config is None:
                await self._send_json_cb(
                    {"type": "error", "message": "Voice modality is not active in this session."}
                )
                return
            now_s = time.monotonic()
            self._voice_latency.note_ingress(pts_us, now_s=now_s)
            self.frames_in_audio += 1
            samples = decode_pcm_bytes(payload, AudioCodec(codec))
            a_chunk = AudioChunkIn(
                samples=samples,
                sample_rate=self.voice_config.input_sample_rate,
                codec=AudioCodec(codec),
                seq=seq,
                pts_us=pts_us,
                flags=flags,
            )
            if self._voice_in_q.full():
                with contextlib.suppress(asyncio.QueueEmpty):
                    self._voice_in_q.get_nowait()
            await self._voice_in_q.put(a_chunk)
            return

        await self._send_json_cb({"type": "error", "message": f"Unsupported track: {track}"})

    async def hot_swap(
        self,
        *,
        voice_config: AudioSessionConfig | None = None,
        ref_audio: np.ndarray | None = None,
        video_config: VideoSessionConfig | None = None,
        ref_image: Image.Image | None = None,
        update_ref_image: bool = False,
    ) -> None:
        """Apply live voice/video config or reference asset changes without interrupting WS."""
        loop = asyncio.get_running_loop()

        if ref_audio is not None and self._voice_session is not None and self._voice_executor:
            sr = self._settings.voice_sample_rate
            v_sess = self._voice_session
            await loop.run_in_executor(
                self._voice_executor,
                lambda: v_sess.update_reference_audio(ref_audio, sr),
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
                vid_sess = self._video_session
                await loop.run_in_executor(
                    self._video_executor,
                    lambda: vid_sess.update_config(new_v_cfg, new_ref),
                )

    def sync_telemetry(self) -> SyncTelemetry:
        """Return live per-track latency telemetry (zero server hold)."""
        v_lat = self._video_latency.get_telemetry().video_latency_ms if self.video_active else 0.0
        a_lat = self._voice_latency.get_telemetry().audio_latency_ms if self.voice_active else 0.0
        return SyncTelemetry(video_latency_ms=v_lat, audio_latency_ms=a_lat)

    async def flush_and_close(self) -> None:
        """Stop worker loops, flush pending buffers, and release pipeline sessions."""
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
                        wire = pack_frame(
                            track=Track.AUDIO,
                            codec=int(out.codec),
                            seq=out.seq,
                            pts_us=out.pts_us,
                            payload=out.payload,
                            flags=out.flags,
                        )
                        self.frames_out_audio += 1
                        await self._send_bytes_cb(wire)
                    consecutive_errors = 0
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    consecutive_errors += 1
                    logger.exception(
                        "Voice worker error (%d/5 consecutive): %s", consecutive_errors, exc
                    )
                    if not self._closed:
                        await self._send_json_cb(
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
                    await self._send_json_cb(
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
                await self._send_json_cb({"type": "error", "message": f"Video error: {exc}"})

    async def _send_video_frame_out(self, out: VideoFrameOut, done_s: float) -> None:
        self._video_latency.note_egress(out.pts_us, completed_at_s=done_s)
        wire = pack_frame(
            track=Track.VIDEO,
            codec=int(out.codec),
            seq=out.seq,
            pts_us=out.pts_us,
            payload=out.payload,
            flags=out.flags,
        )
        self.frames_out_video += 1
        await self._send_bytes_cb(wire)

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
                        await self._send_video_frame_out(item, time.monotonic())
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
                await self._send_json_cb({"type": "error", "message": f"Video error: {exc}"})

    async def _telemetry_loop(self) -> None:
        interval = self._settings.stats_interval_s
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
                            "aud_in=%d, aud_out=%d, aud_lat_ms=%.0f)",
                            d_in_v / dt_s,
                            d_out_v / dt_s,
                            telemetry.video_latency_ms,
                            d_in_a,
                            d_out_a,
                            telemetry.audio_latency_ms,
                        )
                    last_log_s = now_s
                    prev_in_vid = self.frames_in_video
                    prev_out_vid = self.frames_out_video
                    prev_in_aud = self.frames_in_audio
                    prev_out_aud = self.frames_out_audio
                await self._send_json_cb(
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
