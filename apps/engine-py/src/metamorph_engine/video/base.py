"""Abstract video pipeline interfaces and streaming video dataclasses."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from PIL import Image

from metamorph_engine.server.protocol import FrameFlags, VideoCodec, VideoCodecName


@dataclass(frozen=True, slots=True)
class VideoSessionConfig:
    """Resolved runtime parameters for a video editing / RV2V stream."""

    prompt: str = (
        "Keep the person and scene temporally consistent while applying the requested edit."
    )
    input_codec: VideoCodecName = "h264"
    output_codec: VideoCodecName = "h264"
    width: int = 840
    height: int = 480
    fps: int = 24
    num_inference_steps: int = 2
    seed: int = 42
    output_quality: int = 75
    output_bitrate: int = 8_000_000
    freeze_kv_on_static: bool = True
    static_diff_thresh: float = 0.5
    max_temporal_ids: int | None = 8
    profile_timings: bool = False


@dataclass(frozen=True, slots=True)
class VideoFrameIn:
    """Incoming encoded video frame with capture timestamp."""

    payload: bytes
    codec: VideoCodec
    seq: int
    pts_us: int
    flags: FrameFlags = FrameFlags.NONE


@dataclass(frozen=True, slots=True)
class VideoFrameOut:
    """Processed encoded video frame with preserved capture timestamp."""

    payload: bytes
    codec: VideoCodec
    seq: int
    pts_us: int
    flags: FrameFlags = FrameFlags.NONE


@dataclass(frozen=True, slots=True)
class VideoGateEvent:
    """Non-fatal pipeline backpressure notification to emit as JSON control frame."""

    event_type: Literal["dropped"]
    reason: str | None = None
    details: dict[str, Any] = field(default_factory=dict)
    frame_accepted: bool = False
    emit: bool = True


class VideoSession(ABC):
    """Stateful per-connection streaming video editing / RV2V session."""

    @abstractmethod
    def push_frame(self, frame: VideoFrameIn) -> VideoGateEvent | None:
        """Submit an incoming encoded frame; optionally returns a gate/status event."""

    @abstractmethod
    def poll_outputs(self, timeout: float = 0.05) -> list[VideoFrameOut]:
        """Wait briefly for processed video frames ready for transmission."""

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
