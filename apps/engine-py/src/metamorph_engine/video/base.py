"""Abstract video pipeline interfaces and raw I420 streaming video dataclasses."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from PIL import Image

from metamorph_engine.server.protocol import FrameFlags

VIDEO_NUM_INFERENCE_STEPS = 2
VIDEO_SCHEDULER_SHIFT = 5.159
VIDEO_SETTLE_FRAMES = 12
VIDEO_SEED = 42
VIDEO_OUTPUT_BITRATE = 6_000_000


@dataclass(frozen=True, slots=True)
class VideoFrameIn:
    """Incoming raw I420 video frame decoded by GStreamer with capture timestamp."""

    i420: np.ndarray  # uint8 shape (height * 3 // 2, width)
    width: int
    height: int
    seq: int
    pts_us: int
    flags: FrameFlags = FrameFlags.NONE


@dataclass(frozen=True, slots=True)
class VideoFrameOut:
    """Processed raw I420 video frame ready for GStreamer encoding with preserved timestamp."""

    i420: np.ndarray  # uint8 shape (height * 3 // 2, width)
    width: int
    height: int
    seq: int
    pts_us: int
    flags: FrameFlags = FrameFlags.NONE


@dataclass(frozen=True, slots=True)
class VideoSessionConfig:
    """Resolved runtime parameters for a video editing / RV2V stream."""

    prompt: str = (
        "Keep the person and scene temporally consistent while applying the requested edit."
    )
    width: int = 1248
    height: int = 720
    fps: int = 16
    num_inference_steps: int = VIDEO_NUM_INFERENCE_STEPS
    seed: int = VIDEO_SEED
    output_bitrate: int = VIDEO_OUTPUT_BITRATE
    settle_frames: int = 0
    freeze_kv_on_static: bool = True
    static_diff_thresh: float = 0.5
    max_temporal_ids: int | None = 8
    profile_timings: bool = False


@dataclass(frozen=True, slots=True)
class VideoGateEvent:
    """Non-fatal pipeline backpressure notification to emit over the control DataChannel."""

    event_type: Literal["dropped"]
    reason: str | None = None
    details: dict[str, Any] = field(default_factory=dict)
    frame_accepted: bool = False
    emit: bool = True


class VideoSession(ABC):
    """Stateful per-connection streaming video editing / RV2V session."""

    @abstractmethod
    def push_frame(self, frame: VideoFrameIn) -> VideoGateEvent | None:
        """Submit an incoming raw I420 frame; optionally returns a gate/status event."""

    @abstractmethod
    def poll_outputs(self, timeout: float = 0.05) -> list[VideoFrameOut]:
        """Wait briefly for processed raw I420 video frames ready for GStreamer encoding."""

    def poll_outputs_stream(
        self,
        on_frame: Callable[[VideoFrameOut], None],
        timeout: float = 0.05,
    ) -> int:
        """Stream processed video frames to `on_frame`; returns count emitted."""
        frames = self.poll_outputs(timeout=timeout)
        for frame in frames:
            on_frame(frame)
        return len(frames)

    @abstractmethod
    def update_config(self, config: VideoSessionConfig, ref_image: Image.Image | None) -> None:
        """Hot-swap prompt, reference image, or streaming video settings."""

    @abstractmethod
    def close(self) -> None:
        """Stop worker threads and free session KV caches."""


class VideoPipeline(ABC):
    """Shared loaded video editing / RV2V runtime (JoyAI-Video-Edit or mock)."""

    @abstractmethod
    def warmup(self) -> None:
        """Load weights, compile graphs, and warm up CUDA paths."""

    @abstractmethod
    def create_session(
        self,
        config: VideoSessionConfig,
        ref_image: Image.Image | None = None,
    ) -> VideoSession:
        """Create a new streaming video session."""

    @abstractmethod
    def close(self) -> None:
        """Release model resources."""
