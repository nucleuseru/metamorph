"""RTCP / transport-feedback driven adaptive video bitrate and Opus FEC controller."""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger("metamorph_engine.webrtc.abr")


@dataclass(slots=True)
class NetworkFeedback:
    """Normalized downlink network quality observation from RTCP RR or browser getStats."""

    loss_fraction: float = 0.0
    rtt_ms: float | None = None
    jitter_ms: float | None = None
    available_downlink_bps: float | None = None


@dataclass(slots=True)
class AbrDecision:
    """Recommended encoder updates (None means keep current value unchanged)."""

    video_bitrate_bps: int | None = None
    opus_fec_loss_pct: int | None = None


def _as_finite_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _to_plain_stat_value(val: Any) -> Any:
    """Copy a GStreamer stat field value into a detached Python primitive.

    `Gst.Structure.get_value()` inside a `Gst.Promise` callback can return borrowed
    GLib/GStreamer boxed pointers that become dangling once the promise is freed.
    """
    if val is None or isinstance(val, bool | int | float | str):
        return val
    nick = getattr(val, "value_nick", None)
    if isinstance(nick, str):
        return nick
    return str(val)


def extract_gst_stats_entries(stats_struct: Any) -> list[dict[str, Any]]:
    """Convert a GStreamer `webrtcbin` `get-stats` `Gst.Structure` into plain Python dicts.

    Must be called while the owning `Gst.Promise` is still alive; every extracted value
    is converted to a detached Python primitive so no borrowed C pointers escape.
    """
    if stats_struct is None:
        return []
    entries: list[dict[str, Any]] = []

    def _collect_field(_field_id: Any, value: Any, _user_data: Any) -> bool:
        if not hasattr(value, "foreach") or not hasattr(value, "get_name"):
            return True
        item: dict[str, Any] = {"_name": str(value.get_name())}

        def _collect_inner(inner_id: Any, inner_val: Any, _u: Any) -> bool:
            key = str(inner_id)
            if hasattr(inner_id, "to_string"):
                key = str(inner_id.to_string())
            # GLib GQuark -> string via value.nth_field_name is handled below if int
            item[key] = _to_plain_stat_value(inner_val)
            return True

        if hasattr(value, "n_fields") and hasattr(value, "nth_field_name"):
            for idx in range(int(value.n_fields())):
                fname = str(value.nth_field_name(idx))
                try:
                    item[fname] = _to_plain_stat_value(value.get_value(fname))
                except Exception:
                    continue
        else:
            value.foreach(_collect_inner, None)
        entries.append(item)
        return True

    if hasattr(stats_struct, "n_fields") and hasattr(stats_struct, "nth_field_name"):
        for idx in range(int(stats_struct.n_fields())):
            fname = str(stats_struct.nth_field_name(idx))
            try:
                val = stats_struct.get_value(fname)
            except Exception:
                continue
            _collect_field(fname, val, None)
    elif hasattr(stats_struct, "foreach"):
        stats_struct.foreach(_collect_field, None)
    return entries


def parse_webrtc_stats_entries(entries: Sequence[Mapping[str, Any]]) -> NetworkFeedback | None:
    """Extract worst-case downlink loss, RTT, and jitter from `remote-inbound-rtp` stats."""
    max_loss: float | None = None
    max_rtt_ms: float | None = None
    max_jitter_ms: float | None = None

    for entry in entries:
        raw_type = entry.get("type")
        type_str = getattr(raw_type, "value_nick", None) or str(raw_type or "")
        name_str = str(entry.get("_name") or "")
        is_remote_inbound = (
            "remote-inbound-rtp" in type_str.lower()
            or "remote-inbound-rtp" in name_str.lower()
            or "rb-fractionlost" in entry
            or "fraction-lost" in entry
        )
        if not is_remote_inbound:
            continue

        frac = _as_finite_float(entry.get("fraction-lost"))
        if frac is None:
            rb_frac = _as_finite_float(entry.get("rb-fractionlost"))
            if rb_frac is not None:
                frac = rb_frac / 255.0
        elif frac > 1.0:
            frac = frac / 255.0
        if frac is not None:
            frac = max(0.0, min(1.0, frac))
            max_loss = frac if max_loss is None else max(max_loss, frac)

        rtt_s = _as_finite_float(entry.get("round-trip-time"))
        if rtt_s is not None and rtt_s >= 0.0:
            rtt_ms = rtt_s * 1000.0
            max_rtt_ms = rtt_ms if max_rtt_ms is None else max(max_rtt_ms, rtt_ms)
        else:
            rb_rtt = _as_finite_float(entry.get("rb-round-trip"))
            if rb_rtt is not None and rb_rtt > 0.0:
                # 16.16 NTP fixed-point seconds
                rtt_ms = (rb_rtt / 65536.0) * 1000.0
                max_rtt_ms = rtt_ms if max_rtt_ms is None else max(max_rtt_ms, rtt_ms)

        jitter_val = _as_finite_float(entry.get("jitter"))
        if jitter_val is not None and jitter_val >= 0.0:
            jitter_ms = jitter_val * 1000.0 if jitter_val < 10.0 else jitter_val
            max_jitter_ms = jitter_ms if max_jitter_ms is None else max(max_jitter_ms, jitter_ms)

    if max_loss is None and max_rtt_ms is None and max_jitter_ms is None:
        return None

    return NetworkFeedback(
        loss_fraction=max_loss if max_loss is not None else 0.0,
        rtt_ms=max_rtt_ms,
        jitter_ms=max_jitter_ms,
    )


def compute_opus_fec_loss_pct(loss_fraction: float, *, baseline_pct: int = 10) -> int:
    """Map observed packet loss fraction into an active `opusenc` `packet-loss-percentage`."""
    base = max(0, min(50, int(baseline_pct)))
    if loss_fraction >= 0.12:
        return max(base, 30)
    if loss_fraction >= 0.05:
        return max(base, 20)
    if loss_fraction >= 0.015:
        return max(base, 15)
    return base


class AdaptiveBitrateController:
    """AIMD downlink bitrate and Opus FEC controller driven by RTCP/transport feedback."""

    def __init__(
        self,
        *,
        initial_bitrate_bps: int,
        min_bitrate_bps: int = 600_000,
        max_bitrate_bps: int | None = None,
        baseline_opus_loss_pct: int = 10,
        enabled: bool = True,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._enabled = enabled
        self._clock = clock or time.monotonic
        self._min_bps = max(250_000, int(min_bitrate_bps))
        resolved_max = max(self._min_bps, int(max_bitrate_bps or initial_bitrate_bps))
        self._max_bps = resolved_max
        self._current_bps = max(self._min_bps, min(self._max_bps, int(initial_bitrate_bps)))
        self._applied_bps = self._current_bps

        self._baseline_opus_loss_pct = max(0, min(50, int(baseline_opus_loss_pct)))
        self._applied_opus_loss_pct = self._baseline_opus_loss_pct

        self._loss_ewma = 0.0
        self._min_rtt_ms: float | None = None
        self._last_drop_s = -1e9
        self._last_change_s = -1e9

    @property
    def current_bitrate_bps(self) -> int:
        return self._current_bps

    @property
    def current_opus_loss_pct(self) -> int:
        return self._applied_opus_loss_pct

    def set_max_bitrate(self, max_bitrate_bps: int) -> int:
        """Update ceiling (e.g. after quality change) and return clamped current bitrate."""
        self._max_bps = max(self._min_bps, int(max_bitrate_bps))
        self._current_bps = max(self._min_bps, min(self._max_bps, self._current_bps))
        self._applied_bps = self._current_bps
        return self._current_bps

    def observe(
        self,
        feedback: NetworkFeedback,
        *,
        now_s: float | None = None,
    ) -> AbrDecision:
        """Evaluate a network quality observation and return any encoder adjustments."""
        if not self._enabled:
            return AbrDecision()

        now = self._clock() if now_s is None else now_s
        loss = max(0.0, min(1.0, feedback.loss_fraction))
        self._loss_ewma = 0.55 * loss + 0.45 * self._loss_ewma

        q_delay_ms = 0.0
        if feedback.rtt_ms is not None and feedback.rtt_ms >= 0.0:
            if self._min_rtt_ms is None or feedback.rtt_ms < self._min_rtt_ms:
                self._min_rtt_ms = feedback.rtt_ms
            else:
                # Slowly relax baseline RTT so network handoffs (e.g. Wi-Fi -> 5G) re-baseline
                self._min_rtt_ms += 0.02 * (feedback.rtt_ms - self._min_rtt_ms)
            q_delay_ms = max(0.0, feedback.rtt_ms - self._min_rtt_ms)

        target_bps = self._current_bps
        severe = loss >= 0.08 or q_delay_ms >= 250.0
        moderate = loss >= 0.03 or q_delay_ms >= 120.0
        clean = loss < 0.01 and self._loss_ewma < 0.015 and q_delay_ms < 60.0

        if severe and (now - self._last_drop_s) >= 1.5:
            target_bps = max(self._min_bps, int(self._current_bps * 0.65))
            self._last_drop_s = now
        elif moderate and (now - self._last_drop_s) >= 1.5:
            target_bps = max(self._min_bps, int(self._current_bps * 0.82))
            self._last_drop_s = now
        elif clean and (now - self._last_drop_s) >= 2.5 and (now - self._last_change_s) >= 2.0:
            step = max(150_000, int(self._current_bps * 0.08))
            target_bps = min(self._max_bps, self._current_bps + step)

        if (
            feedback.available_downlink_bps is not None
            and feedback.available_downlink_bps > 0.0
            and math.isfinite(feedback.available_downlink_bps)
        ):
            bwe_cap = max(self._min_bps, int(feedback.available_downlink_bps * 0.85))
            if target_bps > bwe_cap:
                target_bps = bwe_cap
                self._last_drop_s = now

        target_bps = max(self._min_bps, min(self._max_bps, target_bps))
        self._current_bps = target_bps

        emit_video_bps: int | None = None
        rel_diff = abs(target_bps - self._applied_bps) / max(1, self._applied_bps)
        hit_bound = (target_bps == self._min_bps and self._applied_bps != self._min_bps) or (
            target_bps == self._max_bps and self._applied_bps != self._max_bps
        )
        if rel_diff >= 0.08 or hit_bound:
            self._applied_bps = target_bps
            self._last_change_s = now
            emit_video_bps = target_bps

        eff_loss = max(loss, self._loss_ewma)
        next_opus_pct = compute_opus_fec_loss_pct(
            eff_loss,
            baseline_pct=self._baseline_opus_loss_pct,
        )
        emit_opus_pct: int | None = None
        if next_opus_pct != self._applied_opus_loss_pct:
            self._applied_opus_loss_pct = next_opus_pct
            emit_opus_pct = next_opus_pct

        return AbrDecision(
            video_bitrate_bps=emit_video_bps,
            opus_fec_loss_pct=emit_opus_pct,
        )
