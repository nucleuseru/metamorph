"""Single-track inference latency telemetry."""

from __future__ import annotations

import time
from collections.abc import Callable

from metamorph_engine.server.protocol import SyncTelemetry, Track


def zero_sync_telemetry() -> SyncTelemetry:
    """Return zeroed telemetry when no stream is active."""
    return SyncTelemetry(
        video_latency_ms=0.0,
        audio_latency_ms=0.0,
        av_hold_video_ms=0.0,
        av_hold_audio_ms=0.0,
    )


class TrackLatencyTracker:
    """Measures smoothed single-track inference latency and jitter."""

    def __init__(self, track: Track, *, clock: Callable[[], float] | None = None) -> None:
        self._track = track
        self._clock = clock or time.monotonic
        self._clock_offset_s: float | None = None
        self._latency_s = 0.0
        self._jitter_s = 0.0
        self._has_latency = False
        self._last_arrival_s: float | None = None

    @property
    def has_sample(self) -> bool:
        return self._has_latency

    @property
    def latency_ms(self) -> float:
        return self._latency_s * 1000.0

    @property
    def jitter_ms(self) -> float:
        return self._jitter_s * 1000.0

    @property
    def last_arrival_s(self) -> float | None:
        return self._last_arrival_s

    @property
    def clock_offset_s(self) -> float | None:
        return self._clock_offset_s

    def reset(self) -> None:
        self._clock_offset_s = None
        self._latency_s = 0.0
        self._jitter_s = 0.0
        self._has_latency = False
        self._last_arrival_s = None

    def note_ingress(self, pts_us: int, now_s: float | None = None) -> None:
        """Record capture PTS and arrival wall-clock time for clock-offset tracking."""
        now = self._clock() if now_s is None else now_s
        self._last_arrival_s = now
        sample_offset = now - (pts_us / 1_000_000.0)
        if self._clock_offset_s is None:
            self._clock_offset_s = sample_offset
        elif sample_offset < self._clock_offset_s:
            self._clock_offset_s = 0.5 * self._clock_offset_s + 0.5 * sample_offset
        else:
            self._clock_offset_s = 0.99 * self._clock_offset_s + 0.01 * sample_offset

    def note_egress(self, pts_us: int, completed_at_s: float | None = None) -> float:
        """Update smoothed processing latency and jitter; returns measured latency in ms."""
        now = self._clock() if completed_at_s is None else completed_at_s
        if self._clock_offset_s is None:
            self._clock_offset_s = now - (pts_us / 1_000_000.0)
        measured_lat_s = max(0.0, (now - self._clock_offset_s) - (pts_us / 1_000_000.0))
        if not self._has_latency:
            self._latency_s = measured_lat_s
            self._jitter_s = 0.0
            self._has_latency = True
        else:
            dev = abs(measured_lat_s - self._latency_s)
            alpha = 0.4 if measured_lat_s > self._latency_s else 0.1
            self._latency_s = (1.0 - alpha) * self._latency_s + alpha * measured_lat_s
            self._jitter_s = 0.85 * self._jitter_s + 0.15 * dev
        return measured_lat_s * 1000.0

    def get_telemetry(self) -> SyncTelemetry:
        """Return current single-track latency telemetry."""
        lat_ms = round(self._latency_s * 1000.0, 2)
        return SyncTelemetry(
            video_latency_ms=lat_ms if self._track == Track.VIDEO else 0.0,
            audio_latency_ms=lat_ms if self._track == Track.AUDIO else 0.0,
        )
