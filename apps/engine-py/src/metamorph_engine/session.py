"""Session orchestration, asset staging, hot-swapping, and stream workers."""

from __future__ import annotations

import asyncio
import contextlib
import gc
import importlib
import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Any

import numpy as np
from PIL import Image

from metamorph_engine.assets import AssetError, AssetLoader
from metamorph_engine.config import EngineSettings
from metamorph_engine.pipelines.base import (
    AudioChunkIn,
    AudioChunkOut,
    AudioSessionConfig,
    VideoFrameIn,
    VideoFrameOut,
    VideoGateEvent,
    VideoPipeline,
    VideoSession,
    VideoSessionConfig,
    VoicePipeline,
    VoiceSession,
    decode_pcm_bytes,
)
from metamorph_engine.pipelines.mock import MockVideoPipeline, MockVoicePipeline
from metamorph_engine.pipelines.video_joyai import JoyAIVideoPipeline, is_h264_codec_available
from metamorph_engine.pipelines.voice_seedvc import SeedVCVoicePipeline
from metamorph_engine.protocol import (
    AudioCodec,
    AudioStartConfig,
    BootstrapStatus,
    ConfigUpdateResponse,
    FrameFlags,
    Modality,
    SessionConfigPatch,
    SyncTelemetry,
    Track,
    VideoCodec,
    VideoStartConfig,
    audio_codec_from_name,
    pack_frame,
)
from metamorph_engine.sync import AVSyncCoordinator, SyncedOutputItem

logger = logging.getLogger("metamorph_engine.session")

DEFAULT_VIDEO_PROMPT = (
    "Keep the person and scene temporally consistent while applying the requested edit."
)


def _release_cuda_cache() -> None:
    """Reclaim transient GPU allocator blocks between pipeline warmups."""
    gc.collect()
    try:
        torch_mod = importlib.import_module("torch")
        if torch_mod.cuda.is_available():
            torch_mod.cuda.empty_cache()
    except Exception:
        pass


class ModalityForbiddenError(PermissionError):
    """Raised when a user targets a modality that is disabled or unauthorized."""


class ActiveStreamSession:
    """Manages one active WebSocket media session (voice, video, or both) with A/V sync."""

    def __init__(
        self,
        *,
        session_id: str,
        settings: EngineSettings,
        voice_pipeline: VoicePipeline | None,
        video_pipeline: VideoPipeline | None,
        voice_config: AudioSessionConfig | None,
        video_config: VideoSessionConfig | None,
        ref_image: Image.Image | None,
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

        self._voice_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="voice-worker")
        self._video_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="video-worker")
        video_in_maxsize = 24 if (video_config and video_config.input_codec == "h264") else 8
        self._voice_in_q: asyncio.Queue[AudioChunkIn | None] = asyncio.Queue(maxsize=32)
        self._video_in_q: asyncio.Queue[tuple[VideoFrameIn, float] | None] = asyncio.Queue(
            maxsize=video_in_maxsize
        )

        self._sync = AVSyncCoordinator(
            emit_fn=self._emit_synced_item,
            enabled=settings.av_sync_enabled,
            max_hold_s=settings.av_sync_max_hold_s,
            safety_margin_ms=settings.av_sync_safety_margin_ms,
            stale_track_s=settings.av_sync_stale_track_s,
        )
        self._tasks: list[asyncio.Task[None]] = []
        self._closed = False
        self.frames_in_video = 0
        self.frames_in_audio = 0
        self.frames_out_video = 0
        self.frames_out_audio = 0

    async def start(self) -> None:
        """Create underlying voice/video streaming sessions and launch worker tasks."""
        loop = asyncio.get_running_loop()
        if self.voice_active and self._voice_pipeline is not None and self.voice_config is not None:
            self._voice_session = await loop.run_in_executor(
                self._voice_executor,
                self._voice_pipeline.create_session,
                self.voice_config,
            )
        if self.video_active and self._video_pipeline is not None and self.video_config is not None:
            vid_pipe = self._video_pipeline
            v_cfg = self.video_config
            r_img = self.ref_image
            self._video_session = await loop.run_in_executor(
                self._video_executor,
                lambda: vid_pipe.create_session(v_cfg, r_img),
            )

        self._sync.configure_tracks(voice_active=self.voice_active, video_active=self.video_active)
        self._sync.start()

        if self._voice_session is not None:
            self._tasks.append(
                asyncio.create_task(self._voice_worker_loop(), name="ws-voice-worker")
            )
        if self._video_session is not None:
            self._tasks.append(
                asyncio.create_task(self._video_ingest_loop(), name="ws-video-ingest")
            )
            self._tasks.append(
                asyncio.create_task(self._video_egress_loop(), name="ws-video-egress")
            )
        self._tasks.append(asyncio.create_task(self._telemetry_loop(), name="ws-sync-telemetry"))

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
        """Route an incoming binary frame to the matching modality queue without blocking."""
        if self._closed:
            return
        now_s = time.monotonic()

        if track == Track.VIDEO:
            if not self.video_active or self._video_session is None:
                await self._send_json_cb(
                    {"type": "error", "message": "Video modality is not active in this session."}
                )
                return
            self.frames_in_video += 1
            v_frame = VideoFrameIn(
                payload=bytes(payload),
                codec=VideoCodec(codec),
                seq=seq,
                pts_us=pts_us,
                flags=flags,
            )
            if self._video_in_q.full():
                with contextlib.suppress(asyncio.QueueEmpty):
                    self._video_in_q.get_nowait()
            await self._video_in_q.put((v_frame, now_s))
            return

        if track == Track.AUDIO:
            if not self.voice_active or self._voice_session is None or self.voice_config is None:
                await self._send_json_cb(
                    {"type": "error", "message": "Voice modality is not active in this session."}
                )
                return
            self._sync.note_ingress(Track.AUDIO, pts_us, now_s=now_s)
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

    async def hot_swap(
        self,
        *,
        voice_config: AudioSessionConfig | None = None,
        video_config: VideoSessionConfig | None = None,
        ref_image: Image.Image | None = None,
        update_ref_image: bool = False,
        ref_audio: np.ndarray | None = None,
    ) -> None:
        """Apply live configuration/asset changes without interrupting the WebSocket."""
        loop = asyncio.get_running_loop()

        if ref_audio is not None and self._voice_session is not None:
            sr = self._settings.voice_sample_rate
            v_sess = self._voice_session
            await loop.run_in_executor(
                self._voice_executor,
                lambda: v_sess.update_reference_audio(ref_audio, sr),
            )

        if voice_config is not None and self._voice_session is not None:
            self.voice_config = voice_config
            v_sess = self._voice_session
            await loop.run_in_executor(
                self._voice_executor,
                lambda: v_sess.update_config(voice_config),
            )

        if (video_config is not None or update_ref_image) and self._video_session is not None:
            new_v_cfg = video_config if video_config is not None else self.video_config
            new_ref = ref_image if update_ref_image else self.ref_image
            self.video_config = new_v_cfg
            self.ref_image = new_ref
            if new_v_cfg is not None:
                vid_sess = self._video_session
                await loop.run_in_executor(
                    self._video_executor,
                    lambda: vid_sess.update_config(new_v_cfg, new_ref),
                )

    def sync_telemetry(self) -> SyncTelemetry:
        """Return live A/V sync telemetry."""
        return self._sync.get_telemetry()

    async def flush_and_close(self) -> None:
        """Stop worker loops, flush pending buffers, and release pipeline sessions."""
        if self._closed:
            return
        self._closed = True

        with contextlib.suppress(asyncio.QueueFull):
            self._voice_in_q.put_nowait(None)
        with contextlib.suppress(asyncio.QueueFull):
            self._video_in_q.put_nowait(None)

        for task in self._tasks:
            if not task.done():
                task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()

        await self._sync.close()

        loop = asyncio.get_running_loop()
        if self._voice_session is not None:
            v_sess = self._voice_session
            self._voice_session = None
            await loop.run_in_executor(self._voice_executor, v_sess.close)
        if self._video_session is not None:
            vid_sess = self._video_session
            self._video_session = None
            await loop.run_in_executor(self._video_executor, vid_sess.close)

        self._voice_executor.shutdown(wait=False)
        self._video_executor.shutdown(wait=False)

    async def _emit_synced_item(self, item: SyncedOutputItem) -> None:
        if self._closed:
            return
        wire = pack_frame(
            track=item.track,
            codec=item.codec,
            seq=item.seq,
            pts_us=item.pts_us,
            payload=item.payload,
            flags=item.flags,
        )
        if item.track == Track.VIDEO:
            self.frames_out_video += 1
        else:
            self.frames_out_audio += 1
        await self._send_bytes_cb(wire)

    async def _voice_worker_loop(self) -> None:
        loop = asyncio.get_running_loop()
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
                        await self._sync.submit_output(
                            SyncedOutputItem(
                                track=Track.AUDIO,
                                codec=int(out.codec),
                                flags=out.flags,
                                seq=out.seq,
                                pts_us=out.pts_us,
                                payload=out.payload,
                                completed_at_s=done_s,
                            )
                        )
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
                        self._sync.configure_tracks(
                            voice_active=False, video_active=self.video_active
                        )
                        break
        except asyncio.CancelledError:
            return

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
                    self._sync.note_ingress(Track.VIDEO, frame.pts_us, now_s=ingress_s)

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

    async def _video_egress_loop(self) -> None:
        try:
            while not self._closed:
                vid_sess = self._video_session
                if vid_sess is None:
                    break
                outputs: list[VideoFrameOut] = await asyncio.to_thread(vid_sess.poll_outputs, 0.05)
                if not outputs:
                    continue
                done_s = time.monotonic()
                for out in outputs:
                    await self._sync.submit_output(
                        SyncedOutputItem(
                            track=Track.VIDEO,
                            codec=int(out.codec),
                            flags=out.flags,
                            seq=out.seq,
                            pts_us=out.pts_us,
                            payload=out.payload,
                            completed_at_s=done_s,
                        )
                    )
        except asyncio.CancelledError:
            return
        except Exception as exc:
            logger.exception("Video egress worker error: %s", exc)
            if not self._closed:
                await self._send_json_cb({"type": "error", "message": f"Video error: {exc}"})

    async def _telemetry_loop(self) -> None:
        interval = self._settings.av_sync_stats_interval_s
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
                telemetry = self._sync.get_telemetry()
                now_s = time.monotonic()
                dt_s = now_s - last_log_s
                if dt_s >= 5.0:
                    d_in_v = self.frames_in_video - prev_in_vid
                    d_out_v = self.frames_out_video - prev_out_vid
                    d_in_a = self.frames_in_audio - prev_in_aud
                    d_out_a = self.frames_out_audio - prev_out_aud
                    if d_in_v or d_out_v or d_in_a or d_out_a:
                        logger.info(
                            "Stream stats (vid_in_fps=%.1f, vid_out_fps=%.1f, "
                            "aud_in=%d, aud_out=%d, vid_lat_ms=%.0f, aud_lat_ms=%.0f)",
                            d_in_v / dt_s,
                            d_out_v / dt_s,
                            d_in_a,
                            d_out_a,
                            telemetry.video_latency_ms,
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


class EngineSessionManager:
    """Owns loaded pipelines, staged reference assets, and active stream lifecycle."""

    def __init__(self, settings: EngineSettings, asset_loader: AssetLoader) -> None:
        self._settings = settings
        self._asset_loader = asset_loader
        self._voice_pipeline: VoicePipeline | None = None
        self._video_pipeline: VideoPipeline | None = None

        self._staged_prompt: str = settings.initial_prompt or DEFAULT_VIDEO_PROMPT
        self._has_custom_prompt: bool = bool(settings.initial_prompt)
        self._staged_ref_image: Image.Image | None = None
        self._staged_ref_audio: np.ndarray | None = None
        self._staged_video_updates: dict[str, Any] = {}
        self._staged_audio_updates: dict[str, Any] = {}

        self._lock = asyncio.Lock()
        self._active_stream: ActiveStreamSession | None = None

    @property
    def active_stream(self) -> ActiveStreamSession | None:
        """Return the currently running WebSocket stream session, if any."""
        return self._active_stream

    @property
    def voice_pipeline(self) -> VoicePipeline | None:
        return self._voice_pipeline

    @property
    def video_pipeline(self) -> VideoPipeline | None:
        return self._video_pipeline

    async def load_and_warmup(self) -> None:
        """Instantiate and warm up enabled modalities (video first to limit peak VRAM)."""
        if self._settings.enable_video:
            self._video_pipeline = (
                MockVideoPipeline(self._settings)
                if self._settings.backend == "mock"
                else JoyAIVideoPipeline(self._settings)
            )
            await asyncio.to_thread(self._video_pipeline.warmup)
            if self._settings.enable_voice and self._settings.backend != "mock":
                await asyncio.to_thread(_release_cuda_cache)

        if self._settings.enable_voice:
            self._voice_pipeline = (
                MockVoicePipeline(self._settings)
                if self._settings.backend == "mock"
                else SeedVCVoicePipeline(self._settings)
            )
            await asyncio.to_thread(self._voice_pipeline.warmup)

    async def bootstrap_assets(self) -> None:
        """Optionally load initial prompt, ref image, and ref audio configured via env."""
        if self._settings.initial_ref_image_url and self._video_pipeline is not None:
            self._staged_ref_image = await self._asset_loader.load_ref_image(
                url=self._settings.initial_ref_image_url
            )
        if self._settings.initial_ref_audio_url and self._voice_pipeline is not None:
            audio = await self._asset_loader.load_ref_audio(
                target_sr=self._settings.voice_sample_rate,
                url=self._settings.initial_ref_audio_url,
            )
            self._staged_ref_audio = audio
            await asyncio.to_thread(
                self._voice_pipeline.set_reference_audio,
                audio,
                self._settings.voice_sample_rate,
            )

    def get_bootstrap_status(self) -> BootstrapStatus:
        """Return summary of staged reference assets and pipeline readiness."""
        preview = self._staged_prompt[:80] if self._has_custom_prompt else None
        return BootstrapStatus(
            has_prompt=self._has_custom_prompt,
            prompt_preview=preview,
            has_ref_image=self._staged_ref_image is not None,
            has_ref_audio=(
                self._staged_ref_audio is not None
                or (self._voice_pipeline is not None and self._voice_pipeline.has_reference_audio)
            ),
            voice_ready=self._voice_pipeline is not None,
            video_ready=self._video_pipeline is not None,
        )

    def get_sync_telemetry(self) -> SyncTelemetry:
        """Return live sync telemetry from active stream or zeroed defaults."""
        if self._active_stream is not None:
            return self._active_stream.sync_telemetry()
        return SyncTelemetry(
            sync_active=False,
            video_latency_ms=0.0,
            audio_latency_ms=0.0,
            target_latency_ms=0.0,
            offset_ms=0.0,
            audio_hold_ms=0.0,
            video_hold_ms=0.0,
        )

    @staticmethod
    def _extract_patch_updates(cfg: VideoStartConfig | AudioStartConfig) -> dict[str, Any]:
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
        if (self._settings.backend == "mock" or not is_h264_codec_available()) and (
            base.input_codec == "h264" or base.output_codec == "h264"
        ):
            base = replace(
                base,
                input_codec="mjpeg" if base.input_codec == "h264" else base.input_codec,
                output_codec="mjpeg" if base.output_codec == "h264" else base.output_codec,
            )
        return base

    def _build_audio_config(self, override: AudioStartConfig | None) -> AudioSessionConfig:
        base = AudioSessionConfig(
            input_sample_rate=self._settings.voice_sample_rate,
            output_sample_rate=self._settings.voice_sample_rate,
            diffusion_steps=self._settings.voice_diffusion_steps,
            cfg_rate=self._settings.voice_cfg_rate,
            block_time_s=self._settings.voice_block_time_s,
            vad_threshold_db=self._settings.voice_vad_threshold_db,
        )
        merged: dict[str, Any] = dict(self._staged_audio_updates)
        if override is not None:
            merged.update(self._extract_patch_updates(override))
        if merged:
            if "input_codec" in merged:
                merged["input_codec"] = audio_codec_from_name(merged["input_codec"])
            if "output_codec" in merged:
                merged["output_codec"] = audio_codec_from_name(merged["output_codec"])
            base = replace(base, **merged)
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
        """Validate, stage, and hot-swap reference assets & stream parameters."""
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
        touches_voice = any(
            [
                patch.ref_audio_url is not None,
                patch.ref_audio_base64 is not None,
                patch.audio is not None and patch.audio.enabled,
                ref_audio_bytes is not None,
            ]
        )

        if touches_video and ("video" not in authorized_modalities or self._video_pipeline is None):
            raise ModalityForbiddenError("Video modality is not enabled or authorized.")
        if touches_voice and ("voice" not in authorized_modalities or self._voice_pipeline is None):
            raise ModalityForbiddenError("Voice modality is not enabled or authorized.")

        if patch.ref_image_url and (patch.ref_image_base64 or ref_image_bytes is not None):
            raise AssetError("Provide only one of ref_image_url, ref_image_base64, or file.")
        if patch.ref_audio_url and (patch.ref_audio_base64 or ref_audio_bytes is not None):
            raise AssetError("Provide only one of ref_audio_url, ref_audio_base64, or file.")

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

        new_ref_audio: np.ndarray | None = None
        if (
            ref_audio_bytes is not None
            or patch.ref_audio_url is not None
            or patch.ref_audio_base64 is not None
        ):
            new_ref_audio = await self._asset_loader.load_ref_audio(
                target_sr=self._settings.voice_sample_rate,
                url=patch.ref_audio_url,
                b64=patch.ref_audio_base64,
                raw_bytes=ref_audio_bytes,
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
            if new_ref_audio is not None:
                self._staged_ref_audio = new_ref_audio
                will_hot_swap_voice = (
                    hot_swap_active
                    and self._active_stream is not None
                    and self._active_stream.voice_active
                )
                if self._voice_pipeline is not None and not will_hot_swap_voice:
                    await asyncio.to_thread(
                        self._voice_pipeline.set_reference_audio,
                        new_ref_audio,
                        self._settings.voice_sample_rate,
                    )
            if patch.video is not None:
                self._staged_video_updates.update(self._extract_patch_updates(patch.video))
            if patch.audio is not None:
                self._staged_audio_updates.update(self._extract_patch_updates(patch.audio))

            hot_swapped = False
            if hot_swap_active and self._active_stream is not None:
                await self._active_stream.hot_swap(
                    voice_config=(
                        self._build_audio_config(patch.audio)
                        if (patch.audio is not None and self._active_stream.voice_active)
                        else None
                    ),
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
                    ref_audio=new_ref_audio,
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
    ) -> ActiveStreamSession:
        """Start or restart the single active stream session."""
        # Validate optional start assets & stage them first (only within allowed modalities)
        await self.apply_config_patch(
            patch,
            authorized_modalities=authorized_modalities,
            hot_swap_active=False,
        )

        want_voice = (
            "voice" in authorized_modalities
            and self._voice_pipeline is not None
            and (patch.audio.enabled if patch.audio is not None else True)
        )
        want_video = (
            "video" in authorized_modalities
            and self._video_pipeline is not None
            and (patch.video.enabled if patch.video is not None else True)
        )
        if not want_voice and not want_video:
            raise ValueError("At least one authorized modality must be enabled to start streaming.")

        async with self._lock:
            if self._active_stream is not None:
                old_stream = self._active_stream
                self._active_stream = None
                await old_stream.flush_and_close()

            stream = ActiveStreamSession(
                session_id=session_id or uuid.uuid4().hex,
                settings=self._settings,
                voice_pipeline=self._voice_pipeline if want_voice else None,
                video_pipeline=self._video_pipeline if want_video else None,
                voice_config=self._build_audio_config(patch.audio) if want_voice else None,
                video_config=self._build_video_config(patch.video) if want_video else None,
                ref_image=self._staged_ref_image,
                send_bytes_cb=send_bytes_cb,
                send_json_cb=send_json_cb,
            )
            await stream.start()
            self._active_stream = stream
            return stream

    async def stop_stream(self, stream: ActiveStreamSession | None = None) -> None:
        """Stop the given active stream (or whichever stream is active)."""
        async with self._lock:
            target = stream if stream is not None else self._active_stream
            if target is None:
                return
            if self._active_stream is target:
                self._active_stream = None
        await target.flush_and_close()

    async def shutdown_pipelines(self) -> None:
        """Close active stream and release underlying voice/video model weights."""
        await self.stop_stream(None)
        if self._voice_pipeline is not None:
            await asyncio.to_thread(self._voice_pipeline.close)
            self._voice_pipeline = None
        if self._video_pipeline is not None:
            await asyncio.to_thread(self._video_pipeline.close)
            self._video_pipeline = None
