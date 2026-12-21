"""Lightweight CPU mock for the JoyAI-Video-Edit pipeline (`ENGINE_BACKEND=mock`)."""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Callable

from PIL import Image

from metamorph_engine.config import EngineSettings
from metamorph_engine.server.protocol import FrameFlags
from metamorph_engine.video.base import (
    VideoFrameIn,
    VideoFrameOut,
    VideoGateEvent,
    VideoPipeline,
    VideoSession,
    VideoSessionConfig,
)

logger = logging.getLogger("metamorph_engine.video.mock")


class SimulatedVideoSession(VideoSession):
    """Lightweight chunk-buffering raw I420 mock for `JoyAIVideoSession`."""

    def __init__(
        self,
        pipeline: SimulatedVideoPipeline,
        config: VideoSessionConfig,
        ref_image: Image.Image | None,
    ) -> None:
        self._pipeline = pipeline
        self._config = config
        self._ref_image = ref_image
        self._chunk_size = max(1, pipeline.chunk_frames)
        self._lock = threading.Lock()
        self._pending: list[VideoFrameIn] = []
        self._out_queue: queue.Queue[list[VideoFrameOut]] = queue.Queue()
        self._out_seq = 0
        self._closed = False

    def push_frame(self, frame: VideoFrameIn) -> VideoGateEvent | None:
        with self._lock:
            if self._closed:
                return None
            self._pending.append(frame)
            if len(self._pending) < self._chunk_size:
                return None
            batch = self._pending[: self._chunk_size]
            del self._pending[: self._chunk_size]

        if self._pipeline.simulate_latency:
            time.sleep(0.01)

        out_frames: list[VideoFrameOut] = []
        last_idx = len(batch) - 1
        for idx, item in enumerate(batch):
            self._out_seq += 1
            flags = FrameFlags.NONE
            if idx == 0:
                flags |= FrameFlags.KEYFRAME | FrameFlags.START_OF_CHUNK
            if idx == last_idx:
                flags |= FrameFlags.END_OF_CHUNK
            out_frames.append(
                VideoFrameOut(
                    i420=item.i420,
                    width=item.width,
                    height=item.height,
                    seq=self._out_seq,
                    pts_us=item.pts_us,
                    flags=flags,
                )
            )
        self._out_queue.put(out_frames)
        return None

    def poll_outputs(self, timeout: float = 0.05) -> list[VideoFrameOut]:
        if self._closed:
            return []
        try:
            return self._out_queue.get(timeout=timeout)
        except queue.Empty:
            return []

    def poll_outputs_stream(
        self,
        on_frame: Callable[[VideoFrameOut], None],
        timeout: float = 0.05,
    ) -> int:
        frames = self.poll_outputs(timeout=timeout)
        for frame in frames:
            on_frame(frame)
        return len(frames)

    def update_config(self, config: VideoSessionConfig, ref_image: Image.Image | None) -> None:
        with self._lock:
            self._config = config
            self._ref_image = ref_image

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._pending.clear()


class SimulatedVideoPipeline(VideoPipeline):
    """Lightweight CPU mock video pipeline used when `ENGINE_BACKEND=mock`."""

    def __init__(
        self,
        settings: EngineSettings,
        *,
        chunk_frames: int = 4,
        simulate_latency: bool = False,
    ) -> None:
        self.settings = settings
        self.chunk_frames = max(1, chunk_frames)
        self.simulate_latency = simulate_latency

    def warmup(self) -> None:
        logger.info(
            "SimulatedVideoPipeline warmed up (chunk_frames=%d, simulate_latency=%s)",
            self.chunk_frames,
            self.simulate_latency,
        )

    def create_session(
        self,
        config: VideoSessionConfig,
        ref_image: Image.Image | None = None,
    ) -> VideoSession:
        return SimulatedVideoSession(self, config, ref_image)

    def close(self) -> None:
        return None
