"""Video-only session orchestration, asset staging, hot-swapping, and stream workers."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
import threading
import time
import uuid
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Any

from metamorph_shared.assets import AssetError
from metamorph_shared.protocol import (
    BootstrapStatus,
    ConfigUpdateResponse,
    FrameFlags,
    Modality,
    SessionConfigPatch,
    SyncTelemetry,
    Track,
    VideoCodec,
    VideoStartConfig,
    pack_frame,
)
from metamorph_shared.session import (
    ModalityForbiddenError,
    TrackLatencyTracker,
    zero_sync_telemetry,
)
from PIL import Image

from metamorph_engine_video.assets import VideoAssetLoader
from metamorph_engine_video.config import VideoEngineSettings
from metamorph_engine_video.pipelines.base import (
    VideoFrameIn,
    VideoFrameOut,
    VideoGateEvent,
    VideoPipeline,
    VideoSession,
    VideoSessionConfig,
)
from metamorph_engine_video.pipelines.mock_video import SimulatedVideoPipeline
from metamorph_engine_video.pipelines.video_joyai import JoyAIVideoPipeline, is_h264_codec_available

logger = logging.getLogger("metamorph_engine_video.session")

DEFAULT_VIDEO_PROMPT = (
    "Keep the person and scene temporally consistent while applying the requested edit."
)


class VideoStreamSession:
    """Manages one active video-only WebSocket media session with direct zero-hold emission."""

    def __init__(
        self,
        *,
        session_id: str,
        settings: VideoEngineSettings,
        video_pipeline: VideoPipeline,
        video_config: VideoSessionConfig,
        ref_image: Image.Image | None,
        send_bytes_cb: Callable[[bytes], Awaitable[None]],
        send_json_cb: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> None:
        self.session_id = session_id
        self._settings = settings
        self._video_pipeline = video_pipeline
        self.video_config = video_config
        self.ref_image = ref_image
        self._send_bytes_cb = send_bytes_cb
        self._send_json_cb = send_json_cb

        self.video_active = True
        self._video_session: VideoSession | None = None
        self._video_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="video-worker")
        self._egress_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="video-egress")
        video_in_maxsize = 24 if video_config.input_codec == "h264" else 8
        self._video_in_q: asyncio.Queue[tuple[VideoFrameIn, float] | None] = asyncio.Queue(
            maxsize=video_in_maxsize
        )

        self._latency = TrackLatencyTracker(Track.VIDEO)
        self._tasks: list[asyncio.Task[None]] = []
        self._egress_slots = threading.Semaphore(32)
        self._egress_poll_future: asyncio.Future[Any] | None = None
        self._closed = False
        self.frames_in_video = 0
        self.frames_out_video = 0

    def started_payload(self, assets: BootstrapStatus) -> dict[str, Any]:
        """Build the JSON `started` control message for the WebSocket client."""
        v_cfg = self.video_config
        return {
            "type": "started",
            "session_id": self.session_id,
            "voice_active": False,
            "video_active": self.video_active,
            "video_config": {
                "input_codec": v_cfg.input_codec,
                "output_codec": v_cfg.output_codec,
                "width": v_cfg.width,
                "height": v_cfg.height,
                "fps": v_cfg.fps,
            },
            "audio_config": None,
            "assets": assets.model_dump(),
        }

    async def start(self) -> None:
        """Create underlying video streaming session and launch worker tasks."""
        loop = asyncio.get_running_loop()
        vid_pipe = self._video_pipeline
        v_cfg = self.video_config
        r_img = self.ref_image
        self._video_session = await loop.run_in_executor(
            self._video_executor,
            lambda: vid_pipe.create_session(v_cfg, r_img),
        )
        self._tasks.append(asyncio.create_task(self._video_ingest_loop(), name="ws-video-ingest"))
        self._tasks.append(asyncio.create_task(self._video_egress_loop(), name="ws-video-egress"))
        self._tasks.append(asyncio.create_task(self._telemetry_loop(), name="ws-video-telemetry"))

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
        """Route an incoming video binary frame to the video queue without blocking."""
        if self._closed:
            return
        if track != Track.VIDEO:
            await self._send_json_cb(
                {"type": "error", "message": "Voice modality is not supported on video engine."}
            )
            return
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
            if VideoCodec(codec) == VideoCodec.H264_ANNEXB:
                if flags & FrameFlags.KEYFRAME:
                    while True:
                        try:
                            self._video_in_q.get_nowait()
                        except asyncio.QueueEmpty:
                            break
                else:
                    # Drop incoming P/B frame instead of popping earlier references out of order
                    return
            else:
                with contextlib.suppress(asyncio.QueueEmpty):
                    self._video_in_q.get_nowait()
        await self._video_in_q.put((v_frame, now_s))

    async def hot_swap(
        self,
        *,
        video_config: VideoSessionConfig | None = None,
        ref_image: Image.Image | None = None,
        update_ref_image: bool = False,
    ) -> None:
        """Apply live prompt/ref-image/video config changes without interrupting WS."""
        if (video_config is not None or update_ref_image) and self._video_session is not None:
            new_v_cfg = video_config if video_config is not None else self.video_config
            new_ref = ref_image if update_ref_image else self.ref_image
            self.video_config = new_v_cfg
            self.ref_image = new_ref
            vid_sess = self._video_session
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(
                self._video_executor,
                lambda: vid_sess.update_config(new_v_cfg, new_ref),
            )

    def sync_telemetry(self) -> SyncTelemetry:
        """Return live video latency telemetry (zero server hold)."""
        return self._latency.get_telemetry()

    async def flush_and_close(self) -> None:
        """Stop worker loops, flush pending buffers, and release pipeline session."""
        if self._closed:
            return
        self._closed = True
        self._egress_slots.release()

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
        if self._video_session is not None:
            vid_sess = self._video_session
            self._video_session = None
            await loop.run_in_executor(self._video_executor, vid_sess.close)

        self._video_executor.shutdown(wait=False)
        self._egress_executor.shutdown(wait=False)

    async def _video_ingest_loop(self) -> None:
        loop = asyncio.get_running_loop()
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
                    self._latency.note_ingress(frame.pts_us, now_s=ingress_s)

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
        self._latency.note_egress(out.pts_us, completed_at_s=done_s)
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
        try:
            vid_sess = self._video_session
            if vid_sess is None:
                return
            stream_fn = getattr(vid_sess, "poll_outputs_stream", None)
            if callable(stream_fn):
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
                            stream_fn = getattr(active_sess, "poll_outputs_stream", None)
                            if stream_fn is None:
                                break
                            stream_fn(_emit_cb, timeout=0.05)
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
                return

            while not self._closed:
                vid_sess = self._video_session
                if vid_sess is None:
                    break
                outputs: list[VideoFrameOut] = await loop.run_in_executor(
                    self._egress_executor, vid_sess.poll_outputs, 0.05
                )
                if not outputs:
                    continue
                done_s = time.monotonic()
                for out in outputs:
                    if self._closed:
                        break
                    await self._send_video_frame_out(out, done_s)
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
        try:
            while not self._closed:
                await asyncio.sleep(interval)
                if self._closed:
                    break
                telemetry = self._latency.get_telemetry()
                now_s = time.monotonic()
                dt_s = now_s - last_log_s
                if dt_s >= 5.0:
                    d_in_v = self.frames_in_video - prev_in_vid
                    d_out_v = self.frames_out_video - prev_out_vid
                    if d_in_v or d_out_v:
                        logger.info(
                            "Video stream stats (vid_in_fps=%.1f, "
                            "vid_out_fps=%.1f, vid_lat_ms=%.0f)",
                            d_in_v / dt_s,
                            d_out_v / dt_s,
                            telemetry.video_latency_ms,
                        )
                    last_log_s = now_s
                    prev_in_vid = self.frames_in_video
                    prev_out_vid = self.frames_out_video
                await self._send_json_cb(
                    {
                        "type": "sync_stats",
                        "frames_in_video": self.frames_in_video,
                        "frames_in_audio": 0,
                        "frames_out_video": self.frames_out_video,
                        "frames_out_audio": 0,
                        **telemetry.model_dump(),
                    }
                )
        except asyncio.CancelledError:
            return
        except Exception:
            return


class VideoSessionManager:
    """Owns loaded video pipeline, staged reference assets, and active stream lifecycle."""

    def __init__(
        self,
        settings: VideoEngineSettings,
        asset_loader: VideoAssetLoader,
        *,
        pipeline_factory: Callable[[VideoEngineSettings], VideoPipeline] | None = None,
    ) -> None:
        self._settings = settings
        self._asset_loader = asset_loader
        default_factory: Callable[[VideoEngineSettings], VideoPipeline] = (
            SimulatedVideoPipeline if settings.backend == "mock" else JoyAIVideoPipeline
        )
        self._pipeline_factory = pipeline_factory or default_factory
        self._video_pipeline: VideoPipeline | None = None

        self._staged_prompt: str = settings.initial_prompt or DEFAULT_VIDEO_PROMPT
        self._has_custom_prompt: bool = bool(settings.initial_prompt)
        self._staged_ref_image: Image.Image | None = None
        self._staged_video_updates: dict[str, Any] = {}
        self._initial_ref_bootstrapped = False

        self._lock = asyncio.Lock()
        self._active_stream: VideoStreamSession | None = None

    @property
    def active_stream(self) -> VideoStreamSession | None:
        """Return the currently running WebSocket stream session, if any."""
        return self._active_stream

    @property
    def video_pipeline(self) -> VideoPipeline | None:
        return self._video_pipeline

    async def load_and_warmup(self) -> None:
        """Instantiate and warm up the video pipeline, seeding real initial assets if available."""
        self._video_pipeline = self._pipeline_factory(self._settings)
        self._initial_ref_bootstrapped = False

        if self._settings.initial_ref_image_url:
            try:
                self._staged_ref_image = await self._asset_loader.load_ref_image(
                    url=self._settings.initial_ref_image_url
                )
                self._initial_ref_bootstrapped = True
            except Exception as exc:
                logger.warning("Prefetching initial ref image before warmup failed: %s", exc)

        warmup_fn: Any = self._video_pipeline.warmup
        try:
            sig_params = inspect.signature(warmup_fn).parameters
        except (TypeError, ValueError):
            sig_params = {}

        if "initial_prompt" in sig_params or "initial_ref_image" in sig_params:
            await asyncio.to_thread(
                warmup_fn,
                initial_prompt=self._staged_prompt if self._has_custom_prompt else None,
                initial_ref_image=self._staged_ref_image,
            )
        else:
            await asyncio.to_thread(warmup_fn)

    async def bootstrap_assets(self) -> None:
        """Optionally load initial ref image configured via env."""
        if (
            not self._initial_ref_bootstrapped
            and self._settings.initial_ref_image_url
            and self._video_pipeline is not None
        ):
            self._staged_ref_image = await self._asset_loader.load_ref_image(
                url=self._settings.initial_ref_image_url
            )
            self._initial_ref_bootstrapped = True

    def get_bootstrap_status(self) -> BootstrapStatus:
        """Return summary of staged reference assets and video pipeline readiness."""
        preview = self._staged_prompt[:80] if self._has_custom_prompt else None
        return BootstrapStatus(
            has_prompt=self._has_custom_prompt,
            prompt_preview=preview,
            has_ref_image=self._staged_ref_image is not None,
            has_ref_audio=False,
            voice_ready=False,
            video_ready=self._video_pipeline is not None,
        )

    def get_sync_telemetry(self) -> SyncTelemetry:
        """Return live latency telemetry from active stream or zeroed defaults."""
        if self._active_stream is not None:
            return self._active_stream.sync_telemetry()
        return zero_sync_telemetry()

    @staticmethod
    def _extract_patch_updates(cfg: VideoStartConfig) -> dict[str, Any]:
        return {
            name: getattr(cfg, name)
            for name in cfg.model_fields_set
            if name != "enabled" and getattr(cfg, name) is not None
        }

    def _build_video_config(self, override: VideoStartConfig | None) -> VideoSessionConfig:
        base = VideoSessionConfig(
            prompt=self._staged_prompt,
            width=self._settings.video_width,
            height=self._settings.video_height,
            fps=self._settings.video_fps,
            num_inference_steps=self._settings.video_num_inference_steps,
            seed=self._settings.video_seed,
            output_quality=self._settings.video_output_quality,
            freeze_kv_on_static=self._settings.video_freeze_kv_on_static,
            static_diff_thresh=self._settings.video_static_diff_thresh,
            max_temporal_ids=self._settings.video_max_temporal_ids,
            profile_timings=self._settings.video_profile_timings,
        )
        if self._staged_video_updates:
            base = replace(base, **self._staged_video_updates)
        if override is not None:
            updates = self._extract_patch_updates(override)
            if updates:
                base = replace(base, **updates)
        if not is_h264_codec_available() and (
            base.input_codec == "h264" or base.output_codec == "h264"
        ):
            base = replace(
                base,
                input_codec="mjpeg" if base.input_codec == "h264" else base.input_codec,
                output_codec="mjpeg" if base.output_codec == "h264" else base.output_codec,
            )
        return base

    async def apply_config_patch(
        self,
        patch: SessionConfigPatch,
        *,
        authorized_modalities: tuple[Modality, ...],
        ref_image_bytes: bytes | None = None,
        ref_audio_bytes: bytes | None = None,
        hot_swap_active: bool = True,
    ) -> ConfigUpdateResponse:
        """Validate, stage, and hot-swap reference image, prompt, & video parameters."""
        touches_voice = any(
            [
                patch.ref_audio_url is not None,
                patch.ref_audio_base64 is not None,
                patch.audio is not None and patch.audio.enabled,
                ref_audio_bytes is not None,
            ]
        )
        if touches_voice:
            raise ModalityForbiddenError("Voice modality is not enabled on video engine.")

        touches_video = any(
            [
                patch.prompt is not None,
                patch.ref_image_url is not None,
                patch.ref_image_base64 is not None,
                patch.clear_ref_image,
                patch.video is not None and patch.video.enabled,
                ref_image_bytes is not None,
            ]
        )
        if touches_video and ("video" not in authorized_modalities or self._video_pipeline is None):
            raise ModalityForbiddenError("Video modality is not enabled or authorized.")

        if patch.ref_image_url and (patch.ref_image_base64 or ref_image_bytes is not None):
            raise AssetError("Provide only one of ref_image_url, ref_image_base64, or file.")

        new_ref_image: Image.Image | None = None
        update_ref_image = False
        if patch.clear_ref_image:
            update_ref_image = True
            new_ref_image = None
        elif (
            ref_image_bytes is not None
            or patch.ref_image_url is not None
            or patch.ref_image_base64 is not None
        ):
            update_ref_image = True
            new_ref_image = await self._asset_loader.load_ref_image(
                url=patch.ref_image_url,
                b64=patch.ref_image_base64,
                raw_bytes=ref_image_bytes,
            )

        async with self._lock:
            if patch.prompt is not None:
                if patch.prompt.strip() == "":
                    self._staged_prompt = DEFAULT_VIDEO_PROMPT
                    self._has_custom_prompt = False
                else:
                    self._staged_prompt = patch.prompt
                    self._has_custom_prompt = True
            if update_ref_image:
                self._staged_ref_image = new_ref_image
            if patch.video is not None:
                self._staged_video_updates.update(self._extract_patch_updates(patch.video))

            hot_swapped = False
            if hot_swap_active and self._active_stream is not None:
                await self._active_stream.hot_swap(
                    video_config=(
                        self._build_video_config(patch.video)
                        if (
                            (
                                patch.prompt is not None
                                or patch.video is not None
                                or update_ref_image
                            )
                            and self._active_stream.video_active
                        )
                        else None
                    ),
                    ref_image=self._staged_ref_image,
                    update_ref_image=update_ref_image,
                )
                hot_swapped = True

        return ConfigUpdateResponse(
            ok=True,
            hot_swapped=hot_swapped,
            assets=self.get_bootstrap_status(),
        )

    async def start_stream(
        self,
        *,
        patch: SessionConfigPatch,
        authorized_modalities: tuple[Modality, ...],
        send_bytes_cb: Callable[[bytes], Awaitable[None]],
        send_json_cb: Callable[[dict[str, Any]], Awaitable[None]],
        session_id: str | None = None,
    ) -> VideoStreamSession:
        """Start or restart the single active video stream session."""
        await self.apply_config_patch(
            patch,
            authorized_modalities=authorized_modalities,
            hot_swap_active=False,
        )

        want_video = (
            "video" in authorized_modalities
            and self._video_pipeline is not None
            and (patch.video.enabled if patch.video is not None else True)
        )
        if not want_video or self._video_pipeline is None:
            raise ValueError("Video modality must be enabled to start streaming.")

        async with self._lock:
            if self._active_stream is not None:
                old_stream = self._active_stream
                self._active_stream = None
                await old_stream.flush_and_close()

            stream = VideoStreamSession(
                session_id=session_id or uuid.uuid4().hex,
                settings=self._settings,
                video_pipeline=self._video_pipeline,
                video_config=self._build_video_config(patch.video),
                ref_image=self._staged_ref_image,
                send_bytes_cb=send_bytes_cb,
                send_json_cb=send_json_cb,
            )
            await stream.start()
            self._active_stream = stream
            return stream

    async def stop_stream(self, stream: Any = None) -> None:
        """Stop the given active stream (or whichever stream is active)."""
        async with self._lock:
            target = stream if stream is not None else self._active_stream
            if target is None:
                return
            if self._active_stream is target:
                self._active_stream = None
        await target.flush_and_close()

    async def shutdown_pipelines(self) -> None:
        """Close active stream and release underlying video model weights."""
        await self.stop_stream(None)
        if self._video_pipeline is not None:
            await asyncio.to_thread(self._video_pipeline.close)
            self._video_pipeline = None
