"""Lightweight CPU mock for the voice conversion pipeline (`ENGINE_BACKEND=mock`)."""

from __future__ import annotations

import logging
import time

import numpy as np

from metamorph_engine.config import EngineSettings
from metamorph_engine.server.protocol import FrameFlags
from metamorph_engine.voice.base import (
    AudioChunkIn,
    AudioChunkOut,
    AudioSessionConfig,
    VoicePipeline,
    VoiceSession,
)
from metamorph_engine.voice.dsp import (
    RmsHangoverVad,
    encode_pcm_bytes,
    resample_audio_hq,
    soft_limit_audio,
)

logger = logging.getLogger("metamorph_engine.voice.mock")


class SimulatedVoiceSession(VoiceSession):
    """Lightweight CPU passthrough/VAD mock for `SeedVCVoiceSession`."""

    def __init__(self, pipeline: SimulatedVoicePipeline, config: AudioSessionConfig) -> None:
        self._pipeline = pipeline
        self._config = config
        self._vad = RmsHangoverVad(threshold_db=config.vad_threshold_db)
        self._out_seq = 0
        self._closed = False

    def push_audio(self, chunk: AudioChunkIn) -> list[AudioChunkOut]:
        if self._closed:
            return []
        samples = np.asarray(chunk.samples, dtype=np.float32)
        if samples.size == 0:
            return []

        if chunk.sample_rate != self._config.output_sample_rate:
            out_samples = resample_audio_hq(
                samples, chunk.sample_rate, self._config.output_sample_rate
            )
        else:
            out_samples = samples

        flags = FrameFlags.NONE
        if self._config.passthrough or not self._pipeline.has_reference_audio:
            if self._config.passthrough:
                flags |= FrameFlags.PASSTHROUGH
        elif not self._vad.is_speech(samples, chunk.sample_rate):
            out_samples = np.zeros_like(out_samples)
            flags |= FrameFlags.SILENCE
        else:
            flags |= FrameFlags.SPEECH_ACTIVE
            if self._pipeline.simulate_latency:
                time.sleep(0.005)
            out_samples = soft_limit_audio(out_samples * 0.95)

        self._out_seq += 1
        return [
            AudioChunkOut(
                payload=encode_pcm_bytes(out_samples, self._config.output_codec),
                codec=self._config.output_codec,
                sample_rate=self._config.output_sample_rate,
                seq=self._out_seq,
                pts_us=chunk.pts_us,
                flags=flags,
            )
        ]

    def update_config(self, config: AudioSessionConfig) -> None:
        self._config = config
        self._vad.update_threshold(config.vad_threshold_db)

    def update_reference_audio(self, audio_f32: np.ndarray, sample_rate: int) -> None:
        self._pipeline.set_reference_audio(audio_f32, sample_rate)

    def close(self) -> None:
        self._closed = True


class SimulatedVoicePipeline(VoicePipeline):
    """Lightweight CPU mock voice pipeline used when `ENGINE_BACKEND=mock`."""

    def __init__(self, settings: EngineSettings, *, simulate_latency: bool = False) -> None:
        self.settings = settings
        self.simulate_latency = simulate_latency
        self._has_ref = False

    @property
    def has_reference_audio(self) -> bool:
        return self._has_ref

    def warmup(self) -> None:
        logger.info("SimulatedVoicePipeline warmed up (simulate_latency=%s)", self.simulate_latency)

    def set_reference_audio(self, audio_f32: np.ndarray, sample_rate: int) -> None:
        del sample_rate
        arr = np.asarray(audio_f32, dtype=np.float32)
        self._has_ref = arr.size > 0

    def create_session(self, config: AudioSessionConfig) -> VoiceSession:
        return SimulatedVoiceSession(self, config)

    def close(self) -> None:
        self._has_ref = False
