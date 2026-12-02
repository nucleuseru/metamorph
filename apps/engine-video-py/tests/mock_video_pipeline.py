"""CPU-friendly mock video pipeline for unit & integration tests only."""

from __future__ import annotations

import contextlib
import io
import queue
import threading
import time

from metamorph_engine_video.config import VideoEngineSettings
from metamorph_engine_video.pipelines.base import (
    VideoFrameIn,
    VideoFrameOut,
    VideoGateEvent,
    VideoPipeline,
    VideoSession,
    VideoSessionConfig,
)
from metamorph_shared.protocol import FrameFlags, VideoCodec
from PIL import Image, ImageDraw


class MockVideoSession(VideoSession):
    """Simulates JoyAI-Video-Edit chunking (1 frame then N frames) & RV2V output."""

    def __init__(
        self,
        pipeline: MockVideoPipeline,
        config: VideoSessionConfig,
        ref_image: Image.Image | None,
    ) -> None:
        self._pipeline = pipeline
        self._config = config
        self._ref_image = ref_image
        self._chunk_size = max(1, pipeline.chunk_frames)
        self._chunk_idx = 0
        self._pending: list[VideoFrameIn] = []
        self._in_queue: queue.Queue[list[VideoFrameIn] | None] = queue.Queue(maxsize=8)
        self._out_queue: queue.Queue[VideoFrameOut] = queue.Queue()
        self._closed = threading.Event()
        self._out_seq = 0
        self._worker = threading.Thread(target=self._worker_loop, name="mock-video", daemon=True)
        self._worker.start()

    def push_frame(self, frame: VideoFrameIn) -> VideoGateEvent | None:
        if self._closed.is_set():
            return None
        max_inflight = self._pipeline.settings.video_max_inflight_chunks
        if max_inflight and self._in_queue.qsize() >= max_inflight:
            return VideoGateEvent(event_type="dropped", reason="backpressure")

        self._pending.append(frame)
        needed = 1 if self._chunk_idx == 0 else self._chunk_size
        if len(self._pending) >= needed:
            batch = self._pending[:needed]
            del self._pending[:needed]
            self._chunk_idx += 1
            self._in_queue.put(batch)
        return None

    def _worker_loop(self) -> None:
        while not self._closed.is_set():
            try:
                batch = self._in_queue.get(timeout=0.05)
            except queue.Empty:
                continue
            if batch is None:
                return
            latency_s = self._pipeline.latency_ms / 1000.0
            if latency_s > 0.0:
                time.sleep(latency_s)

            total = len(batch)
            for idx, frame in enumerate(batch):
                self._out_seq += 1
                flags = FrameFlags.NONE
                if idx == 0:
                    flags |= FrameFlags.KEYFRAME
                if idx == total - 1:
                    flags |= FrameFlags.END_OF_CHUNK

                payload = self._render_mock_frame(frame)
                self._out_queue.put(
                    VideoFrameOut(
                        payload=payload,
                        codec=VideoCodec.MJPEG,
                        seq=self._out_seq,
                        pts_us=frame.pts_us,
                        flags=flags,
                    )
                )

    def _render_mock_frame(self, frame: VideoFrameIn) -> bytes:
        if frame.payload[:3] == b"\xff\xd8\xff":
            try:
                with Image.open(io.BytesIO(frame.payload)) as im:
                    img = im.convert("RGB")
            except Exception:
                img = Image.new("RGB", (64, 48), color=(30, 60, 90))
        else:
            img = Image.new("RGB", (64, 48), color=(30, 60, 90))
        draw = ImageDraw.Draw(img)
        if self._ref_image is not None:
            draw.rectangle((0, 0, 8, 8), fill=(0, 220, 120))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=max(10, min(95, self._config.output_quality)))
        return buf.getvalue()

    def poll_outputs(self, timeout: float = 0.05) -> list[VideoFrameOut]:
        items: list[VideoFrameOut] = []
        try:
            items.append(self._out_queue.get(timeout=timeout))
        except queue.Empty:
            return items
        while True:
            try:
                items.append(self._out_queue.get_nowait())
            except queue.Empty:
                break
        return items

    def update_config(self, config: VideoSessionConfig, ref_image: Image.Image | None) -> None:
        self._config = config
        self._ref_image = ref_image

    def close(self) -> None:
        if self._closed.is_set():
            return
        self._closed.set()
        with contextlib.suppress(queue.Full):
            self._in_queue.put_nowait(None)
        self._worker.join(timeout=2.0)


class MockVideoPipeline(VideoPipeline):
    """Zero-GPU mock video pipeline for fast CPU integration tests."""

    def __init__(
        self,
        settings: VideoEngineSettings,
        *,
        chunk_frames: int = 2,
        latency_ms: float = 5.0,
    ) -> None:
        self.settings = settings
        self.chunk_frames = chunk_frames
        self.latency_ms = latency_ms
        self._warmed = False

    def warmup(self) -> None:
        self._warmed = True

    def create_session(
        self,
        config: VideoSessionConfig,
        ref_image: Image.Image | None = None,
    ) -> VideoSession:
        return MockVideoSession(self, config, ref_image)

    def close(self) -> None:
        self._warmed = False
