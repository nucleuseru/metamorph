"""Abstract voice pipeline interfaces and raw float32 PCM audio dataclasses."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from metamorph_engine.server.protocol import FrameFlags

VOICE_SAMPLE_RATE = 22050
VOICE_OUTPUT_SAMPLE_RATE = 48000
VOICE_LAVASR_CUTOFF_HZ = 8000
VOICE_DIFFUSION_STEPS = 15
VOICE_BLOCK_TIME_S = 0.2
VOICE_MAX_PROMPT_LENGTH_S = 5.0
VOICE_EXTRA_CONTEXT_LEFT_S = 3.0
VOICE_CFG_RATE = 0.7
VOICE_VAD_THRESHOLD = 0.5


@dataclass(frozen=True, slots=True)
class AudioSessionConfig:
    """Resolved runtime parameters for a voice conversion stream."""

    input_sample_rate: int = VOICE_SAMPLE_RATE
    output_sample_rate: int = VOICE_OUTPUT_SAMPLE_RATE
    diffusion_steps: int = VOICE_DIFFUSION_STEPS
    cfg_rate: float = VOICE_CFG_RATE
    block_time_s: float = VOICE_BLOCK_TIME_S
    vad_threshold: float = VOICE_VAD_THRESHOLD


@dataclass(frozen=True, slots=True)
class AudioChunkIn:
    """Incoming mono float32 PCM audio block decoded by GStreamer with capture timestamp."""

    samples: np.ndarray  # float32 1D in [-1, 1]
    sample_rate: int
    seq: int
    pts_us: int
    flags: FrameFlags = FrameFlags.NONE


@dataclass(frozen=True, slots=True)
class AudioChunkOut:
    """Processed mono float32 PCM audio block with compensated capture timestamp."""

    samples: np.ndarray  # float32 1D in [-1, 1]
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
