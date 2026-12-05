"""Voice-only session orchestration, asset staging, hot-swapping, and stream worker."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Any

import numpy as np
from metamorph_shared.assets import AssetError
from metamorph_shared.protocol import (
    AudioCodec,
    AudioStartConfig,
    BootstrapStatus,
    ConfigUpdateResponse,
    FrameFlags,
    Modality,
    SessionConfigPatch,
    SyncTelemetry,
    Track,
    audio_codec_from_name,
    pack_frame,
)
from metamorph_shared.session import (
    ModalityForbiddenError,
    TrackLatencyTracker,
    zero_sync_telemetry,
)

from metamorph_engine_voice.assets import VoiceAssetLoader
from metamorph_engine_voice.config import VoiceEngineSettings
from metamorph_engine_voice.pipelines.base import (
    AudioChunkIn,
    AudioChunkOut,
    AudioSessionConfig,
    VoicePipeline,
    VoiceSession,
    decode_pcm_bytes,
)
from metamorph_engine_voice.pipelines.mock_voice import SimulatedVoicePipeline
from metamorph_engine_voice.pipelines.voice_seedvc import SeedVCVoicePipeline

logger = logging.getLogger("metamorph_engine_voice.session")


class VoiceStreamSession:
    """Manages one active voice-only WebSocket media session with direct zero-hold emission."""

    def __init__(
        self,
        *,
        session_id: str,
        settings: VoiceEngineSettings,
        voice_pipeline: VoicePipeline,
        voice_config: AudioSessionConfig,
        send_bytes_cb: Callable[[bytes], Awaitable[None]],
        send_json_cb: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> None:
        self.session_id = session_id
        self._settings = settings
        self._voice_pipeline = voice_pipeline
        self.voice_config = voice_config
        self._send_bytes_cb = send_bytes_cb
        self._send_json_cb = send_json_cb

        self.voice_active = True
        self._voice_session: VoiceSession | None = None
        self._voice_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="voice-worker")
        self._voice_in_q: asyncio.Queue[AudioChunkIn | None] = asyncio.Queue(maxsize=32)

        self._latency = TrackLatencyTracker(Track.AUDIO)
        self._tasks: list[asyncio.Task[None]] = []
        self._closed = False
        self.frames_in_audio = 0
        self.frames_out_audio = 0

    def started_payload(self, assets: BootstrapStatus) -> dict[str, Any]:
        """Build the JSON `started` control message for the WebSocket client."""
        a_cfg = self.voice_config
        return {
            "type": "started",
            "session_id": self.session_id,
            "voice_active": self.voice_active,
            "video_active": False,
            "video_config": None,
            "audio_config": {
                "input_codec": a_cfg.input_codec.name.lower(),
                "output_codec": a_cfg.output_codec.name.lower(),
                "input_sample_rate": a_cfg.input_sample_rate,
                "output_sample_rate": a_cfg.output_sample_rate,
                "block_time_s": a_cfg.block_time_s,
            },
            "assets": assets.model_dump(),
        }

    async def start(self) -> None:
        """Create underlying voice streaming session and launch worker tasks."""
        loop = asyncio.get_running_loop()
        self._voice_session = await loop.run_in_executor(
            self._voice_executor,
            self._voice_pipeline.create_session,
            self.voice_config,
        )
        self._tasks.append(asyncio.create_task(self._voice_worker_loop(), name="ws-voice-worker"))
        self._tasks.append(asyncio.create_task(self._telemetry_loop(), name="ws-voice-telemetry"))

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
        """Route an incoming audio binary frame to the voice queue without blocking."""
        if self._closed:
            return
        if track != Track.AUDIO:
            await self._send_json_cb(
                {"type": "error", "message": "Video modality is not supported on voice engine."}
            )
            return
        if not self.voice_active or self._voice_session is None:
            await self._send_json_cb(
                {"type": "error", "message": "Voice modality is not active in this session."}
            )
            return

        now_s = time.monotonic()
        self._latency.note_ingress(pts_us, now_s=now_s)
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
        ref_audio: np.ndarray | None = None,
    ) -> None:
        """Apply live voice configuration/reference audio changes without interrupting WS."""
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

    def sync_telemetry(self) -> SyncTelemetry:
        """Return live voice latency telemetry (zero server hold)."""
        return self._latency.get_telemetry()

    async def flush_and_close(self) -> None:
        """Stop worker loops, flush pending buffers, and release pipeline session."""
        if self._closed:
            return
        self._closed = True

        with contextlib.suppress(asyncio.QueueFull):
            self._voice_in_q.put_nowait(None)

        for task in self._tasks:
            if not task.done():
                task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()

        loop = asyncio.get_running_loop()
        if self._voice_session is not None:
            v_sess = self._voice_session
            self._voice_session = None
            await loop.run_in_executor(self._voice_executor, v_sess.close)

        self._voice_executor.shutdown(wait=False)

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
                        if self._closed:
                            break
                        self._latency.note_egress(out.pts_us, completed_at_s=done_s)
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

    async def _telemetry_loop(self) -> None:
        interval = self._settings.stats_interval_s
        last_log_s = time.monotonic()
        prev_in_aud = 0
        prev_out_aud = 0
        try:
            while not self._closed:
                await asyncio.sleep(interval)
                if self._closed:
                    break
                telemetry = self._latency.get_telemetry()
                now_s = time.monotonic()
                dt_s = now_s - last_log_s
                if dt_s >= 5.0:
                    d_in_a = self.frames_in_audio - prev_in_aud
                    d_out_a = self.frames_out_audio - prev_out_aud
                    if d_in_a or d_out_a:
                        logger.info(
                            "Voice stream stats (aud_in=%d, aud_out=%d, aud_lat_ms=%.0f)",
                            d_in_a,
                            d_out_a,
                            telemetry.audio_latency_ms,
                        )
                    last_log_s = now_s
                    prev_in_aud = self.frames_in_audio
                    prev_out_aud = self.frames_out_audio
                await self._send_json_cb(
                    {
                        "type": "sync_stats",
                        "frames_in_video": 0,
                        "frames_in_audio": self.frames_in_audio,
                        "frames_out_video": 0,
                        "frames_out_audio": self.frames_out_audio,
                        **telemetry.model_dump(),
                    }
                )
        except asyncio.CancelledError:
            return
        except Exception:
            return


class VoiceSessionManager:
    """Owns loaded voice pipeline, staged reference audio, and active stream lifecycle."""

    def __init__(
        self,
        settings: VoiceEngineSettings,
        asset_loader: VoiceAssetLoader,
        *,
        pipeline_factory: Callable[[VoiceEngineSettings], VoicePipeline] | None = None,
    ) -> None:
        self._settings = settings
        self._asset_loader = asset_loader
        default_factory: Callable[[VoiceEngineSettings], VoicePipeline] = (
            SimulatedVoicePipeline if settings.backend == "mock" else SeedVCVoicePipeline
        )
        self._pipeline_factory = pipeline_factory or default_factory
        self._voice_pipeline: VoicePipeline | None = None

        self._staged_ref_audio: np.ndarray | None = None
        self._staged_audio_updates: dict[str, Any] = {}
        self._initial_ref_bootstrapped = False

        self._lock = asyncio.Lock()
        self._active_stream: VoiceStreamSession | None = None

    @property
    def active_stream(self) -> VoiceStreamSession | None:
        """Return the currently running WebSocket stream session, if any."""
        return self._active_stream

    @property
    def voice_pipeline(self) -> VoicePipeline | None:
        return self._voice_pipeline

    async def load_and_warmup(self) -> None:
        """Instantiate and warm up the voice pipeline, overlapping initial ref audio fetch."""
        self._voice_pipeline = self._pipeline_factory(self._settings)
        self._initial_ref_bootstrapped = False

        async def _prefetch_ref_audio() -> np.ndarray | None:
            if not self._settings.initial_ref_audio_url:
                return None
            try:
                return await self._asset_loader.load_ref_audio(
                    target_sr=self._settings.voice_sample_rate,
                    url=self._settings.initial_ref_audio_url,
                )
            except Exception as exc:
                logger.warning("Prefetching initial ref audio during warmup failed: %s", exc)
                return None

        prefetched_audio, _ = await asyncio.gather(
            _prefetch_ref_audio(),
            asyncio.to_thread(self._voice_pipeline.warmup),
        )
        if prefetched_audio is not None:
            self._staged_ref_audio = prefetched_audio
            await asyncio.to_thread(
                self._voice_pipeline.set_reference_audio,
                prefetched_audio,
                self._settings.voice_sample_rate,
            )
            prewarm_fn = getattr(self._voice_pipeline, "prewarm_reference_graph", None)
            if callable(prewarm_fn):
                await asyncio.to_thread(prewarm_fn)
            self._initial_ref_bootstrapped = True

    async def bootstrap_assets(self) -> None:
        """Optionally load initial ref audio configured via env."""
        if (
            not self._initial_ref_bootstrapped
            and self._settings.initial_ref_audio_url
            and self._voice_pipeline is not None
        ):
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
            self._initial_ref_bootstrapped = True

    def get_bootstrap_status(self) -> BootstrapStatus:
        """Return summary of staged reference audio and voice pipeline readiness."""
        return BootstrapStatus(
            has_prompt=False,
            prompt_preview=None,
            has_ref_image=False,
            has_ref_audio=(
                self._staged_ref_audio is not None
                or (self._voice_pipeline is not None and self._voice_pipeline.has_reference_audio)
            ),
            voice_ready=self._voice_pipeline is not None,
            video_ready=False,
        )

    def get_sync_telemetry(self) -> SyncTelemetry:
        """Return live latency telemetry from active stream or zeroed defaults."""
        if self._active_stream is not None:
            return self._active_stream.sync_telemetry()
        return zero_sync_telemetry()

    @staticmethod
    def _extract_patch_updates(cfg: AudioStartConfig) -> dict[str, Any]:
        return {
            name: getattr(cfg, name)
            for name in cfg.model_fields_set
            if name != "enabled" and getattr(cfg, name) is not None
        }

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
        """Validate, stage, and hot-swap reference audio & voice parameters."""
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
        if touches_video:
            raise ModalityForbiddenError("Video modality is not enabled on voice engine.")

        touches_voice = any(
            [
                patch.ref_audio_url is not None,
                patch.ref_audio_base64 is not None,
                patch.audio is not None and patch.audio.enabled,
                ref_audio_bytes is not None,
            ]
        )
        if touches_voice and ("voice" not in authorized_modalities or self._voice_pipeline is None):
            raise ModalityForbiddenError("Voice modality is not enabled or authorized.")

        if patch.ref_audio_url and (patch.ref_audio_base64 or ref_audio_bytes is not None):
            raise AssetError("Provide only one of ref_audio_url, ref_audio_base64, or file.")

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
    ) -> VoiceStreamSession:
        """Start or restart the single active voice stream session."""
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
        if not want_voice or self._voice_pipeline is None:
            raise ValueError("Voice modality must be enabled to start streaming.")

        async with self._lock:
            if self._active_stream is not None:
                old_stream = self._active_stream
                self._active_stream = None
                await old_stream.flush_and_close()

            stream = VoiceStreamSession(
                session_id=session_id or uuid.uuid4().hex,
                settings=self._settings,
                voice_pipeline=self._voice_pipeline,
                voice_config=self._build_audio_config(patch.audio),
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
        """Close active stream and release underlying voice model weights."""
        await self.stop_stream(None)
        if self._voice_pipeline is not None:
            await asyncio.to_thread(self._voice_pipeline.close)
            self._voice_pipeline = None
