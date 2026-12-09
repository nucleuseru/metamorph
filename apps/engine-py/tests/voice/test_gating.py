"""Tests for streaming Silero VAD wrapper (`SileroStreamingVad`)."""

from __future__ import annotations

import numpy as np
from metamorph_engine.voice.dsp import SILERO_FRAME_SAMPLES, SileroStreamingVad


def _chunk_for_frames(n_frames: int, extra_samples: int = 0) -> np.ndarray:
    return np.zeros(n_frames * SILERO_FRAME_SAMPLES + extra_samples, dtype=np.float32)


def test_silero_vad_fifo_slices_exact_512_sample_frames() -> None:
    """Uneven 16 kHz chunks buffer remainders and feed exact 512-sample frames."""
    scored_lengths: list[int] = []

    def _scorer(frame: np.ndarray) -> float:
        scored_lengths.append(int(frame.shape[0]))
        return 0.0

    vad = SileroStreamingVad(frame_scorer=_scorer, threshold=0.5)
    assert vad.is_speech_16k(np.zeros(300, dtype=np.float32)) is False
    assert scored_lengths == []

    # 300 + 724 = 1024 -> 2 exact 512-sample frames
    assert vad.is_speech_16k(np.zeros(724, dtype=np.float32)) is False
    assert scored_lengths == [512, 512]


def test_silero_vad_lookahead_window_keeps_speech_active_across_emission() -> None:
    """A high-probability frame stays in the rolling window across block + lookahead."""
    probs = iter([0.05, 0.80, 0.05, 0.05, 0.05, 0.05])
    vad = SileroStreamingVad(
        frame_scorer=lambda _f: next(probs),
        threshold=0.5,
        release_margin=0.15,
        hangover_s=0.0,
        window_s=0.096,  # 3 frames (96ms)
    )

    # Frame 1 (0.05), Frame 2 (0.80): triggers immediately
    assert vad.is_speech_16k(_chunk_for_frames(2)) is True
    # Frame 3 (0.05) + Frame 4 (0.05): Frame 2 (0.80) is still in 3-frame window -> True
    assert vad.is_speech_16k(_chunk_for_frames(1)) is True
    assert vad.is_speech_16k(_chunk_for_frames(1)) is True
    # Frame 5 (0.05): Frame 2 has shifted out of the 3-frame window, hangover=0 -> False
    assert vad.is_speech_16k(_chunk_for_frames(1)) is False


def test_silero_vad_hysteresis_and_hangover_prevent_chatter() -> None:
    """Activates only >= threshold, stays open >= release_threshold, and holds hangover."""
    # Single-frame window so we test hysteresis + hangover directly
    queue = [
        0.40,  # below start (0.50) -> inactive
        0.55,  # >= start (0.50) -> active
        0.40,  # >= release (0.35) -> stays active, resets hangover
        0.10,  # < release -> consumes hangover (32ms of 50ms -> 18ms left -> True)
        0.10,  # < release -> hangover expires (18ms - 32ms = 0 -> False)
    ]
    idx = 0

    def _scorer(_frame: np.ndarray) -> float:
        nonlocal idx
        val = queue[idx]
        idx += 1
        return val

    vad = SileroStreamingVad(
        frame_scorer=_scorer,
        threshold=0.50,
        release_margin=0.15,
        hangover_s=0.05,
        window_s=0.032,
    )

    one_frame = _chunk_for_frames(1)
    assert vad.is_speech_16k(one_frame) is False
    assert vad.is_speech_16k(one_frame) is True
    assert vad.is_speech_16k(one_frame) is True
    assert vad.is_speech_16k(one_frame) is True
    assert vad.is_speech_16k(one_frame) is False


def test_silero_vad_zero_threshold_bypasses_scorer() -> None:
    """Setting threshold=0.0 disables gating without invoking the model."""
    calls = 0

    def _scorer(_frame: np.ndarray) -> float:
        nonlocal calls
        calls += 1
        return 0.0

    vad = SileroStreamingVad(frame_scorer=_scorer, threshold=0.0)
    assert vad.is_speech_16k(_chunk_for_frames(4)) is True
    assert calls == 0


def test_silero_vad_reset_clears_buffers_and_calls_reset_fn() -> None:
    """reset() clears pending FIFO, probability window, active state, and RNN state."""
    resets = 0

    def _on_reset() -> None:
        nonlocal resets
        resets += 1

    vad = SileroStreamingVad(
        frame_scorer=lambda _f: 0.9,
        reset_fn=_on_reset,
        threshold=0.5,
        hangover_s=0.3,
    )
    assert vad.is_speech_16k(_chunk_for_frames(1, extra_samples=100)) is True

    vad.reset()
    assert resets == 1
    assert vad.is_speech_16k(np.zeros(0, dtype=np.float32)) is False
