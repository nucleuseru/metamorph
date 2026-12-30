"""Session manager owning loaded pipelines, staged assets, and stream lifecycle."""

from __future__ import annotations

import asyncio
import inspect
import logging
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import replace
from typing import Any

import numpy as np
from PIL import Image

from metamorph_engine.config import EngineSettings
from metamorph_engine.server.protocol import (
    AudioStartConfig,
    BootstrapStatus,
    ConfigUpdateResponse,
    Modality,
    SessionConfigPatch,
    SyncTelemetry,
    VideoStartConfig,
)
from metamorph_engine.session.assets import AssetError, AssetLoader
from metamorph_engine.session.stream import (
    DEFAULT_VIDEO_PROMPT,
    EngineStreamSession,
    ModalityForbiddenError,
)
from metamorph_engine.session.telemetry import zero_sync_telemetry
from metamorph_engine.video.base import VideoPipeline, VideoSessionConfig
from metamorph_engine.voice.base import AudioSessionConfig, VoicePipeline
from metamorph_engine.webrtc.av_sync import AUDIO_PUSH_CB, VIDEO_PUSH_CB

logger = logging.getLogger("metamorph_engine.session.manager")


def _default_voice_pipeline(settings: EngineSettings) -> VoicePipeline:
    if settings.backend == "mock":
        from metamorph_engine.voice.mock import SimulatedVoicePipeline

        return SimulatedVoicePipeline(settings)
    from metamorph_engine.voice.seedvc import SeedVCVoicePipeline

    return SeedVCVoicePipeline(settings)


def _default_video_pipeline(settings: EngineSettings) -> VideoPipeline:
    if settings.backend == "mock":
        from metamorph_engine.video.mock import SimulatedVideoPipeline

        return SimulatedVideoPipeline(settings)
    from metamorph_engine.video.joyai import JoyAIVideoPipeline

    return JoyAIVideoPipeline(settings)


class EngineSessionManager:
    """Owns loaded voice/video pipelines, staged assets, and active stream lifecycle."""

    def __init__(
        self,
        settings: EngineSettings,
        asset_loader: AssetLoader,
        *,
        voice_pipeline_factory: Callable[[EngineSettings], VoicePipeline] | None = None,
        video_pipeline_factory: Callable[[EngineSettings], VideoPipeline] | None = None,
    ) -> None:
        self._settings = settings
        self._asset_loader = asset_loader

        self._voice_pipeline_factory = voice_pipeline_factory or _default_voice_pipeline
        self._video_pipeline_factory = video_pipeline_factory or _default_video_pipeline
        self._voice_pipeline: VoicePipeline | None = None
        self._video_pipeline: VideoPipeline | None = None

        self._staged_prompt: str = settings.initial_prompt or DEFAULT_VIDEO_PROMPT
        self._has_custom_prompt: bool = bool(settings.initial_prompt)
        self._staged_ref_image: Image.Image | None = None
        self._staged_ref_audio: np.ndarray | None = None
        self._staged_video_updates: dict[str, Any] = {}
        self._staged_audio_updates: dict[str, Any] = {}
        self._initial_ref_image_bootstrapped = False
        self._initial_ref_audio_bootstrapped = False

        self._lock = asyncio.Lock()
        self._active_stream: EngineStreamSession | None = None

    @property
    def active_stream(self) -> EngineStreamSession | None:
        """Return the currently running WebSocket stream session, if any."""
        return self._active_stream

    @property
    def voice_pipeline(self) -> VoicePipeline | None:
        return self._voice_pipeline

    @property
    def video_pipeline(self) -> VideoPipeline | None:
        return self._video_pipeline

    async def load_and_warmup(self) -> None:
        """Instantiate and warm up enabled pipelines safely without CUDA graph overlap."""
        if self._settings.enable_video:
            self._video_pipeline = self._video_pipeline_factory(self._settings)
            self._initial_ref_image_bootstrapped = False
        if self._settings.enable_voice:
            self._voice_pipeline = self._voice_pipeline_factory(self._settings)
            self._initial_ref_audio_bootstrapped = False

        async def _prepare_video_assets() -> None:
            if self._video_pipeline is None:
                return
            prepare_fn = getattr(self._video_pipeline, "prepare", None)
            if callable(prepare_fn):
                await asyncio.to_thread(prepare_fn)

        async def _prefetch_ref_image() -> Image.Image | None:
            if not self._settings.enable_video or not self._settings.initial_ref_image_url:
                return None
            try:
                return await self._asset_loader.load_ref_image(
                    url=self._settings.initial_ref_image_url
                )
            except Exception as exc:
                logger.warning("Prefetching initial ref image before warmup failed: %s", exc)
                return None

        async def _prefetch_ref_audio() -> np.ndarray | None:
            if not self._settings.enable_voice or not self._settings.initial_ref_audio_url:
                return None
            try:
                return await self._asset_loader.load_ref_audio(
                    target_sr=self._settings.voice_sample_rate,
                    url=self._settings.initial_ref_audio_url,
                )
            except Exception as exc:
                logger.warning("Prefetching initial ref audio during warmup failed: %s", exc)
                return None

        async def _warmup_voice() -> None:
            if self._voice_pipeline is not None:
                await asyncio.to_thread(self._voice_pipeline.warmup)

        # Phase 1: overlap zero-CUDA video downloads/cache seeding, ref fetches, and voice warmup
        _, prefetched_image, prefetched_audio, _ = await asyncio.gather(
            _prepare_video_assets(),
            _prefetch_ref_image(),
            _prefetch_ref_audio(),
            _warmup_voice(),
        )

        if prefetched_image is not None:
            self._staged_ref_image = prefetched_image
            self._initial_ref_image_bootstrapped = True

        # Phase 2: serialize voice ref-audio staging and video CUDA warmup/graph capture
        if self._voice_pipeline is not None and prefetched_audio is not None:
            self._staged_ref_audio = prefetched_audio
            await asyncio.to_thread(
                self._voice_pipeline.set_reference_audio,
                prefetched_audio,
                self._settings.voice_sample_rate,
            )
            self._initial_ref_audio_bootstrapped = True

        if self._video_pipeline is not None:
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
        """Optionally load initial ref image/audio configured via env if not prefetched."""
        if (
            self._settings.enable_video
            and not self._initial_ref_image_bootstrapped
            and self._settings.initial_ref_image_url
            and self._video_pipeline is not None
        ):
            self._staged_ref_image = await self._asset_loader.load_ref_image(
                url=self._settings.initial_ref_image_url
            )
            self._initial_ref_image_bootstrapped = True

        if (
            self._settings.enable_voice
            and not self._initial_ref_audio_bootstrapped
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
            self._initial_ref_audio_bootstrapped = True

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
        """Return live latency telemetry from active stream or zeroed defaults."""
        if self._active_stream is not None:
            return self._active_stream.sync_telemetry()
        return zero_sync_telemetry()

    @staticmethod
    def _extract_patch_updates(cfg: VideoStartConfig | AudioStartConfig) -> dict[str, Any]:
        return {
            name: getattr(cfg, name)
            for name in cfg.model_fields_set
            if name != "enabled" and getattr(cfg, name) is not None
        }

    def _default_voice_output_sr(self) -> int:
        if self._settings.voice_enhance and self._settings.backend == "gpu":
            return self._settings.voice_output_sample_rate
        return self._settings.voice_sample_rate

    def _build_audio_config(self, override: AudioStartConfig | None) -> AudioSessionConfig:
        base = AudioSessionConfig(
            input_sample_rate=self._settings.voice_sample_rate,
            output_sample_rate=self._default_voice_output_sr(),
            diffusion_steps=self._settings.voice_diffusion_steps,
            cfg_rate=self._settings.voice_cfg_rate,
            block_time_s=self._settings.voice_block_time_s,
            vad_threshold=self._settings.voice_vad_threshold,
        )
        merged: dict[str, Any] = dict(self._staged_audio_updates)
        if override is not None:
            merged.update(self._extract_patch_updates(override))
        if merged:
            base = replace(base, **merged)
        return base

    def _build_video_config(self, override: VideoStartConfig | None) -> VideoSessionConfig:
        base = VideoSessionConfig(
            prompt=self._staged_prompt,
            width=self._settings.video_width,
            height=self._settings.video_height,
            fps=self._settings.video_fps,
            num_inference_steps=self._settings.video_num_inference_steps,
            seed=self._settings.video_seed,
            output_quality=self._settings.video_output_quality,
            output_bitrate=self._settings.video_output_bitrate,
            settle_frames=(
                self._settings.video_settle_frames if self._settings.backend == "gpu" else 0
            ),
        )
        if self._staged_video_updates:
            base = replace(base, **self._staged_video_updates)
        if override is not None:
            updates = self._extract_patch_updates(override)
            if updates:
                base = replace(base, **updates)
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
        """Validate, stage, and hot-swap prompt, reference assets, & pipeline parameters."""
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
            if patch.video is not None:
                self._staged_video_updates.update(self._extract_patch_updates(patch.video))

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
        on_video_out: VIDEO_PUSH_CB | None = None,
        on_audio_out: AUDIO_PUSH_CB | None = None,
        send_control_cb: Callable[[dict[str, Any]], Awaitable[None]],
        session_id: str | None = None,
    ) -> EngineStreamSession:
        """Start or restart the single active multiplexed voice/video stream session."""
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
            raise ValueError("At least one modality (voice or video) must be enabled to stream.")

        async with self._lock:
            if self._active_stream is not None:
                old_stream = self._active_stream
                self._active_stream = None
                await old_stream.flush_and_close()

            stream = EngineStreamSession(
                session_id=session_id or uuid.uuid4().hex,
                settings=self._settings,
                voice_pipeline=self._voice_pipeline if want_voice else None,
                video_pipeline=self._video_pipeline if want_video else None,
                voice_config=self._build_audio_config(patch.audio) if want_voice else None,
                video_config=self._build_video_config(patch.video) if want_video else None,
                ref_image=self._staged_ref_image if want_video else None,
                on_video_out=on_video_out,
                on_audio_out=on_audio_out,
                send_control_cb=send_control_cb,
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
        """Close active stream and release underlying voice/video model weights."""
        await self.stop_stream(None)
        if self._voice_pipeline is not None:
            await asyncio.to_thread(self._voice_pipeline.close)
            self._voice_pipeline = None
        if self._video_pipeline is not None:
            await asyncio.to_thread(self._video_pipeline.close)
            self._video_pipeline = None
