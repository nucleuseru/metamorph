"""Abstract voice pipeline interfaces and streaming audio dataclasses."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from metamorph_engine.server.protocol import AudioCodec, FrameFlags


@dataclass(frozen=True, slots=True)
class AudioSessionConfig:
    """Resolved runtime parameters for a voice conversion stream."""

    input_codec: AudioCodec = AudioCodec.PCM_F32LE
    output_codec: AudioCodec = AudioCodec.PCM_F32LE
    input_sample_rate: int = 22050
    output_sample_rate: int = 22050
    diffusion_steps: int = 30
    cfg_rate: float = 0.7
    block_time_s: float = 0.32
    vad_threshold_db: float = -38.0
    passthrough: bool = False


@dataclass(frozen=True, slots=True)
class AudioChunkIn:
    """Incoming PCM audio block with capture timestamp."""

    samples: np.ndarray
    sample_rate: int
    codec: AudioCodec
    seq: int
    pts_us: int
    flags: FrameFlags = FrameFlags.NONE


@dataclass(frozen=True, slots=True)
class AudioChunkOut:
    """Processed PCM audio block with compensated capture timestamp."""

    payload: bytes
    codec: AudioCodec
    sample_rate: int
    seq: int
    pts_us: int
    flags: FrameFlags = FrameFlags.NONE


class VoiceSession(ABC):
    """Stateful per-connection streaming voice conversion session."""

    @abstractmethod
    def push_audio(self, chunk: AudioChunkIn) -> list[AudioChunkOut]:
        """Process an incoming PCM block and return 0+ converted PCM blocks."""

    @abstractmethod
    def update_config(self, config: AudioSessionConfig) -> None:
        """Hot-update audio session settings."""

    @abstractmethod
    def update_reference_audio(self, audio_f32: np.ndarray, sample_rate: int) -> None:
        """Hot-swap target speaker reference waveform."""

    @abstractmethod
    def close(self) -> None:
        """Release per-session buffers."""


class VoicePipeline(ABC):
    """Shared loaded voice conversion models (Seed-VC or mock)."""

    @property
    @abstractmethod
    def has_reference_audio(self) -> bool:
        """Return True if a reference voice waveform has been staged."""

    @abstractmethod
    def warmup(self) -> None:
        """Load weights and run startup GPU warmup."""

    @abstractmethod
    def set_reference_audio(self, audio_f32: np.ndarray, sample_rate: int) -> None:
        """Stage or replace reference voice audio on the pipeline."""

    @abstractmethod
    def create_session(self, config: AudioSessionConfig) -> VoiceSession:
        """Create a new streaming session."""

    @abstractmethod
    def close(self) -> None:
        """Release model resources."""
