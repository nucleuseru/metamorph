"""Shared session protocols, modality errors, and single-track latency telemetry."""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from typing import Any, Protocol

from metamorph_shared.protocol import (
    BootstrapStatus,
    ConfigUpdateResponse,
    FrameFlags,
    Modality,
    SessionConfigPatch,
    SyncTelemetry,
    Track,
)


class ModalityForbiddenError(PermissionError):
    """Raised when a user targets a modality that is disabled or unauthorized."""


def zero_sync_telemetry() -> SyncTelemetry:
    """Return zeroed telemetry when no stream is active."""
    return SyncTelemetry(
        sync_active=False,
        video_latency_ms=0.0,
        audio_latency_ms=0.0,
        target_latency_ms=0.0,
        offset_ms=0.0,
        audio_hold_ms=0.0,
        video_hold_ms=0.0,
    )


class TrackLatencyTracker:
    """Measures smoothed single-track inference latency without server-side holding.

    Client-side A/V sync owns playout pacing using `pts_us`, so single-modality
    engines emit every processed frame immediately with `audio_hold_ms=0` and
    `video_hold_ms=0`.
    """

    def __init__(self, track: Track, *, clock: Callable[[], float] | None = None) -> None:
        self._track = track
        self._clock = clock or time.monotonic
        self._clock_offset_s: float | None = None
        self._latency_s = 0.0
        self._has_latency = False

    def note_ingress(self, pts_us: int, now_s: float | None = None) -> None:
        """Record capture PTS and arrival wall-clock time for clock-offset tracking."""
        now = self._clock() if now_s is None else now_s
        sample_offset = now - (pts_us / 1_000_000.0)
        if self._clock_offset_s is None:
            self._clock_offset_s = sample_offset
        elif sample_offset < self._clock_offset_s:
            self._clock_offset_s = 0.5 * self._clock_offset_s + 0.5 * sample_offset
        else:
            self._clock_offset_s = 0.99 * self._clock_offset_s + 0.01 * sample_offset

    def note_egress(self, pts_us: int, completed_at_s: float | None = None) -> None:
        """Update smoothed processing latency when an output frame is emitted."""
        now = self._clock() if completed_at_s is None else completed_at_s
        if self._clock_offset_s is None:
            self._clock_offset_s = now - (pts_us / 1_000_000.0)
        measured_lat_s = max(0.0, (now - self._clock_offset_s) - (pts_us / 1_000_000.0))
        if not self._has_latency:
            self._latency_s = measured_lat_s
            self._has_latency = True
        else:
            alpha = 0.4 if measured_lat_s > self._latency_s else 0.1
            self._latency_s = (1.0 - alpha) * self._latency_s + alpha * measured_lat_s

    def get_telemetry(self) -> SyncTelemetry:
        """Return current single-track latency telemetry (zero server hold)."""
        lat_ms = round(self._latency_s * 1000.0, 2)
        return SyncTelemetry(
            sync_active=False,
            video_latency_ms=lat_ms if self._track == Track.VIDEO else 0.0,
            audio_latency_ms=lat_ms if self._track == Track.AUDIO else 0.0,
            target_latency_ms=0.0,
            offset_ms=0.0,
            audio_hold_ms=0.0,
            video_hold_ms=0.0,
        )


class ActiveStreamProtocol(Protocol):
    """Contract required by shared WebSocket and HTTP routes from an active stream."""

    @property
    def session_id(self) -> str: ...

    def started_payload(self, assets: BootstrapStatus) -> dict[str, Any]: ...

    async def submit_binary_frame(
        self,
        *,
        track: Track,
        codec: int,
        flags: FrameFlags,
        seq: int,
        pts_us: int,
        payload: memoryview,
    ) -> None: ...


class SessionManagerProtocol(Protocol):
    """Contract required by shared FastAPI routes and app factory from a session manager."""

    @property
    def active_stream(self) -> ActiveStreamProtocol | None: ...

    async def load_and_warmup(self) -> None: ...

    async def bootstrap_assets(self) -> None: ...

    def get_bootstrap_status(self) -> BootstrapStatus: ...

    def get_sync_telemetry(self) -> SyncTelemetry: ...

    async def apply_config_patch(
        self,
        patch: SessionConfigPatch,
        *,
        authorized_modalities: tuple[Modality, ...],
        ref_image_bytes: bytes | None = None,
        ref_audio_bytes: bytes | None = None,
        hot_swap_active: bool = True,
    ) -> ConfigUpdateResponse: ...

    async def start_stream(
        self,
        *,
        patch: SessionConfigPatch,
        authorized_modalities: tuple[Modality, ...],
        send_bytes_cb: Callable[[bytes], Awaitable[None]],
        send_json_cb: Callable[[dict[str, Any]], Awaitable[None]],
        session_id: str | None = None,
    ) -> ActiveStreamProtocol: ...

    async def stop_stream(self, stream: ActiveStreamProtocol | None = None) -> None: ...

    async def shutdown_pipelines(self) -> None: ...
