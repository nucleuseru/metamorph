"""Streaming audio DSP helpers: resampling, studio vocal chain, reference prep, and Silero VAD."""

from __future__ import annotations

import importlib
import math
from collections import deque
from collections.abc import Callable
from typing import Any

import numpy as np


def _rbj_highpass_sos(freq_hz: float, sr: int, q: float = 0.7071067811865476) -> np.ndarray:
    """Compute a 2nd-order RBJ high-pass biquad section `[b0, b1, b2, 1.0, a1, a2]`."""
    fc = max(1.0, min(float(freq_hz), 0.45 * float(sr)))
    w0 = 2.0 * math.pi * fc / float(sr)
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * max(q, 1e-4))
    b0 = (1.0 + cos_w0) * 0.5
    b1 = -(1.0 + cos_w0)
    b2 = (1.0 + cos_w0) * 0.5
    a0 = 1.0 + alpha
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha
    return np.array([b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0], dtype=np.float64)


def _rbj_peaking_sos(freq_hz: float, sr: int, gain_db: float, q: float) -> np.ndarray:
    """Compute a 2nd-order RBJ peaking EQ biquad section `[b0, b1, b2, 1.0, a1, a2]`."""
    if abs(gain_db) < 1e-6 or freq_hz >= 0.45 * float(sr):
        return np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64)
    a_amp = 10.0 ** (float(gain_db) / 40.0)
    w0 = 2.0 * math.pi * float(freq_hz) / float(sr)
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * max(q, 1e-4))
    b0 = 1.0 + alpha * a_amp
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * a_amp
    a0 = 1.0 + alpha / a_amp
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / a_amp
    return np.array([b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0], dtype=np.float64)


def _rbj_bandpass_zero_peak_sos(freq_hz: float, sr: int, q: float) -> np.ndarray:
    """Compute a constant-0dB-peak RBJ bandpass biquad `[b0, b1, b2, 1.0, a1, a2]`."""
    fc = max(1.0, min(float(freq_hz), 0.45 * float(sr)))
    w0 = 2.0 * math.pi * fc / float(sr)
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * max(q, 1e-4))
    b0 = alpha
    b1 = 0.0
    b2 = -alpha
    a0 = 1.0 + alpha
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha
    return np.array([b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0], dtype=np.float64)


def _sosfilt_stateful(
    sos: np.ndarray,
    x: np.ndarray,
    zi: np.ndarray,
    scipy_signal: Any | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run stateful SOS IIR filtering using SciPy C kernel or exact DF2T fallback."""
    if x.size == 0:
        return x.astype(np.float64, copy=False), zi
    if scipy_signal is not None:
        y, zf = scipy_signal.sosfilt(sos, x, zi=zi)
        return np.asarray(y, dtype=np.float64), np.asarray(zf, dtype=np.float64)

    # Exact Direct Form II Transposed fallback matching `scipy.signal.sosfilt`
    cur = np.asarray(x, dtype=np.float64)
    zf = np.array(zi, dtype=np.float64, copy=True)
    n_samples = cur.shape[0]
    for s_idx in range(sos.shape[0]):
        b0, b1, b2, _a0, a1, a2 = (
            float(sos[s_idx, 0]),
            float(sos[s_idx, 1]),
            float(sos[s_idx, 2]),
            float(sos[s_idx, 3]),
            float(sos[s_idx, 4]),
            float(sos[s_idx, 5]),
        )
        z0 = float(zf[s_idx, 0])
        z1 = float(zf[s_idx, 1])
        out = np.empty(n_samples, dtype=np.float64)
        for i in range(n_samples):
            xi = float(cur[i])
            yi = b0 * xi + z0
            z0 = b1 * xi - a1 * yi + z1
            z1 = b2 * xi - a2 * yi
            out[i] = yi
        zf[s_idx, 0] = z0
        zf[s_idx, 1] = z1
        cur = out
    return cur, zf


class LightVocalPolish:
    """Transparent mastering: stateful 80 Hz HPF + gentle soft-knee peak limiter."""

    def __init__(
        self,
        sample_rate: int = 48000,
        *,
        hpf_hz: float = 80.0,
        limiter_threshold: float = 0.92,
        limiter_ceiling: float = 0.98,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self._limiter_threshold = float(limiter_threshold)
        self._limiter_ceiling = float(limiter_ceiling)

        try:
            self._scipy_signal: Any | None = importlib.import_module("scipy.signal")
        except ImportError:
            self._scipy_signal = None

        self._hpf_sos = _rbj_highpass_sos(hpf_hz, self.sample_rate).reshape(1, 6)
        self._hpf_zi = np.zeros((1, 2), dtype=np.float64)

    def reset(self) -> None:
        """Reset high-pass filter state."""
        self._hpf_zi.fill(0.0)

    def decay_silence(self, duration_s: float) -> None:
        """Clear filter rings cleanly across silent blocks."""
        del duration_s
        self._hpf_zi.fill(0.0)

    def process(self, samples: np.ndarray) -> np.ndarray:
        """Apply stateful 80 Hz HPF followed by a transparent soft-knee peak limiter."""
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return arr

        x = arr.astype(np.float64, copy=False)
        y, self._hpf_zi = _sosfilt_stateful(self._hpf_sos, x, self._hpf_zi, self._scipy_signal)
        out = soft_limit_audio(
            y.astype(np.float32, copy=False),
            threshold=self._limiter_threshold,
            ceiling=self._limiter_ceiling,
        )
        return np.clip(out, -1.0, 1.0).astype(np.float32, copy=False)


class StudioVocalChain:
    """Stateful, zero-lookahead broadcast vocal chain (HPF, EQ, de-esser, comp, limiter)."""

    def __init__(
        self,
        sample_rate: int = 48000,
        *,
        hpf_hz: float = 80.0,
        mud_freq_hz: float = 300.0,
        mud_gain_db: float = -1.5,
        mud_q: float = 1.2,
        presence_freq_hz: float = 4000.0,
        presence_gain_db: float = 1.5,
        presence_q: float = 0.9,
        deess_freq_hz: float = 7350.0,
        deess_q: float = 2.4,
        deess_threshold_db: float = -22.0,
        deess_ratio: float = 4.0,
        deess_max_reduction_db: float = 5.5,
        deess_attack_ms: float = 2.0,
        deess_release_ms: float = 35.0,
        comp_threshold_db: float = -18.0,
        comp_ratio: float = 2.5,
        comp_knee_db: float = 6.0,
        comp_attack_ms: float = 8.0,
        comp_release_ms: float = 90.0,
        comp_makeup_db: float = 2.0,
        limiter_threshold: float = 0.90,
        limiter_ceiling: float = 0.97,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self._deess_enabled = self.sample_rate >= 20000
        self._deess_threshold_db = float(deess_threshold_db)
        self._deess_ratio = max(1.0, float(deess_ratio))
        self._deess_max_reduction_db = max(0.0, float(deess_max_reduction_db))
        self._comp_threshold_db = float(comp_threshold_db)
        self._comp_ratio = max(1.0, float(comp_ratio))
        self._comp_knee_db = max(0.0, float(comp_knee_db))
        self._comp_makeup_db = float(comp_makeup_db)
        self._limiter_threshold = float(limiter_threshold)
        self._limiter_ceiling = float(limiter_ceiling)

        try:
            self._scipy_signal: Any | None = importlib.import_module("scipy.signal")
        except ImportError:
            self._scipy_signal = None

        self._eq_sos = np.vstack(
            [
                _rbj_highpass_sos(hpf_hz, self.sample_rate),
                _rbj_peaking_sos(mud_freq_hz, self.sample_rate, mud_gain_db, mud_q),
                _rbj_peaking_sos(presence_freq_hz, self.sample_rate, presence_gain_db, presence_q),
            ]
        )
        self._deess_sos = _rbj_bandpass_zero_peak_sos(
            deess_freq_hz, self.sample_rate, deess_q
        ).reshape(1, 6)

        # 1 ms subframe resolution gives fast, click-free envelope tracking with linear gain interp
        self._subframe_samples = max(1, round(self.sample_rate * 0.001))
        self._subframe_ramp = (
            np.linspace(0.0, 1.0, self._subframe_samples, endpoint=True, dtype=np.float64)
            if self._subframe_samples > 1
            else np.ones(1, dtype=np.float64)
        )
        subframe_s = self._subframe_samples / float(self.sample_rate)
        self._deess_att = math.exp(-subframe_s / max(deess_attack_ms / 1000.0, 1e-4))
        self._deess_rel = math.exp(-subframe_s / max(deess_release_ms / 1000.0, 1e-4))
        self._comp_att = math.exp(-subframe_s / max(comp_attack_ms / 1000.0, 1e-4))
        self._comp_rel = math.exp(-subframe_s / max(comp_release_ms / 1000.0, 1e-4))
        self._comp_makeup_lin = 10.0 ** (self._comp_makeup_db / 20.0)

        self._eq_zi = np.zeros((self._eq_sos.shape[0], 2), dtype=np.float64)
        self._deess_zi = np.zeros((1, 2), dtype=np.float64)
        self._deess_env = 0.0
        self._deess_gain_prev = 1.0
        self._comp_env = 0.0
        self._comp_gain_prev = self._comp_makeup_lin

    def reset(self) -> None:
        """Reset all IIR filter states and dynamics envelopes."""
        self._eq_zi.fill(0.0)
        self._deess_zi.fill(0.0)
        self._deess_env = 0.0
        self._deess_gain_prev = 1.0
        self._comp_env = 0.0
        self._comp_gain_prev = self._comp_makeup_lin

    def decay_silence(self, duration_s: float) -> None:
        """Smoothly relax envelopes and clear filter rings across silent blocks."""
        steps = max(1, round(max(0.0, float(duration_s)) * 1000.0))
        self._deess_env *= self._deess_rel**steps
        self._comp_env *= self._comp_rel**steps
        self._deess_gain_prev = 1.0
        self._comp_gain_prev = self._comp_makeup_lin
        self._eq_zi.fill(0.0)
        self._deess_zi.fill(0.0)

    def _subframe_rms(self, signal: np.ndarray) -> tuple[np.ndarray, int, int]:
        n = signal.shape[0]
        hop = self._subframe_samples
        n_full = n // hop
        rem = n - n_full * hop
        if n_full > 0:
            blocks = signal[: n_full * hop].reshape(n_full, hop)
            rms_full = np.sqrt(np.mean(blocks * blocks, axis=1) + 1e-12)
        else:
            rms_full = np.empty(0, dtype=np.float64)
        if rem > 0:
            tail = signal[n_full * hop :]
            tail_rms = math.sqrt(float(np.mean(tail * tail)) + 1e-12)
            rms = np.empty(n_full + 1, dtype=np.float64)
            if n_full > 0:
                rms[:n_full] = rms_full
            rms[n_full] = tail_rms
        else:
            rms = rms_full
        return rms, n_full, rem

    @staticmethod
    def _track_envelope(
        rms: np.ndarray,
        env: float,
        att: float,
        rel: float,
    ) -> tuple[np.ndarray, float]:
        envs = np.empty(rms.shape[0], dtype=np.float64)
        one_m_att = 1.0 - att
        one_m_rel = 1.0 - rel
        for idx, r in enumerate(rms.tolist()):
            env = att * env + one_m_att * r if r > env else rel * env + one_m_rel * r
            envs[idx] = env
        return envs, env

    def _expand_gain_ramps(
        self,
        targets: np.ndarray,
        prev_gain: float,
        n: int,
        n_full: int,
        rem: int,
    ) -> tuple[np.ndarray, float]:
        if n == 0 or targets.size == 0:
            return np.empty(0, dtype=np.float64), prev_gain
        hop = self._subframe_samples
        prevs = np.empty_like(targets)
        prevs[0] = prev_gain
        if targets.shape[0] > 1:
            prevs[1:] = targets[:-1]

        gains = np.empty(n, dtype=np.float64)
        if n_full > 0:
            if hop == 1:
                gains[:n_full] = targets[:n_full]
            else:
                t_full = targets[:n_full]
                p_full = prevs[:n_full]
                delta = t_full - p_full
                flat = np.abs(delta) < 1e-7
                eff_p = np.where(flat, t_full, p_full)
                eff_d = np.where(flat, 0.0, delta)
                gains[: n_full * hop] = (
                    eff_p[:, None] + eff_d[:, None] * self._subframe_ramp[None, :]
                ).reshape(-1)
        if rem > 0:
            t_last = float(targets[-1])
            p_last = float(prevs[-1])
            if rem == 1 or abs(t_last - p_last) < 1e-7:
                gains[n_full * hop :] = t_last
            else:
                gains[n_full * hop :] = np.linspace(p_last, t_last, rem, endpoint=True)
        return gains, float(targets[-1])

    def _compute_deess_gain_curve(self, sibilant: np.ndarray) -> np.ndarray:
        n = sibilant.shape[0]
        if n == 0:
            return np.empty(0, dtype=np.float64)
        rms, n_full, rem = self._subframe_rms(sibilant)
        envs, self._deess_env = self._track_envelope(
            rms, self._deess_env, self._deess_att, self._deess_rel
        )
        level_db = 20.0 * np.log10(np.maximum(envs, 1e-6))
        slope = 1.0 - 1.0 / self._deess_ratio
        cut_db = np.minimum(
            self._deess_max_reduction_db,
            np.maximum(0.0, level_db - self._deess_threshold_db) * slope,
        )
        targets = np.where(level_db > self._deess_threshold_db, np.power(10.0, -cut_db / 20.0), 1.0)
        gains, self._deess_gain_prev = self._expand_gain_ramps(
            targets, self._deess_gain_prev, n, n_full, rem
        )
        return gains

    def _compute_comp_gain_curve(self, signal: np.ndarray) -> np.ndarray:
        n = signal.shape[0]
        if n == 0:
            return np.empty(0, dtype=np.float64)
        rms, n_full, rem = self._subframe_rms(signal)
        envs, self._comp_env = self._track_envelope(
            rms, self._comp_env, self._comp_att, self._comp_rel
        )
        level_db = 20.0 * np.log10(np.maximum(envs, 1e-6))
        over = level_db - self._comp_threshold_db
        inv_ratio_m1 = (1.0 / self._comp_ratio) - 1.0
        knee = self._comp_knee_db
        if knee > 0.0:
            half_knee = knee * 0.5
            in_knee = (over > -half_knee) & (over < half_knee)
            gr_db = np.where(
                over >= half_knee,
                inv_ratio_m1 * over,
                np.where(
                    in_knee,
                    inv_ratio_m1 * np.square(over + half_knee) / (2.0 * knee),
                    0.0,
                ),
            )
        else:
            gr_db = np.where(over >= 0.0, inv_ratio_m1 * over, 0.0)
        targets = np.power(10.0, (gr_db + self._comp_makeup_db) / 20.0)
        gains, self._comp_gain_prev = self._expand_gain_ramps(
            targets, self._comp_gain_prev, n, n_full, rem
        )
        return gains

    def process(self, samples: np.ndarray) -> np.ndarray:
        """Apply stateful HPF -> EQ -> De-Esser -> Soft-Knee Compressor -> Soft Limiter."""
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return arr

        x = arr.astype(np.float64, copy=False)
        # 1 + 2. 80 Hz HPF + Studio Vocal EQ (mud cut + presence lift)
        x, self._eq_zi = _sosfilt_stateful(self._eq_sos, x, self._eq_zi, self._scipy_signal)

        # 3. Split-band De-Esser (dynamic attenuation strictly on the 6-9 kHz sibilant band)
        if self._deess_enabled:
            sibilant, self._deess_zi = _sosfilt_stateful(
                self._deess_sos, x, self._deess_zi, self._scipy_signal
            )
            deess_gain = self._compute_deess_gain_curve(sibilant)
            x = x - (1.0 - deess_gain) * sibilant

        # 4. Soft-knee vocal compressor + makeup gain
        comp_gain = self._compute_comp_gain_curve(x)
        x = x * comp_gain

        # 5. Transparent peak limiter
        out = soft_limit_audio(
            x.astype(np.float32, copy=False),
            threshold=self._limiter_threshold,
            ceiling=self._limiter_ceiling,
        )
        return np.clip(out, -1.0, 1.0).astype(np.float32, copy=False)


def soft_limit_audio(
    samples: np.ndarray,
    *,
    threshold: float = 0.9,
    ceiling: float = 0.98,
) -> np.ndarray:
    """Apply a transparent soft-knee peak limiter above `threshold` to prevent hard clipping."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0 or ceiling <= threshold:
        return arr
    mag = np.abs(arr)
    if not np.any(mag > threshold):
        return arr
    headroom = ceiling - threshold
    limited_mag = np.where(
        mag > threshold,
        threshold + headroom * np.tanh((mag - threshold) / headroom),
        mag,
    )
    return (np.sign(arr) * limited_mag).astype(np.float32, copy=False)


def resample_audio_linear(samples: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample 1D float32 audio cleanly when sample rates differ."""
    if orig_sr == target_sr or samples.size == 0:
        return samples.astype(np.float32, copy=False)
    out_len = max(1, round(samples.shape[0] * target_sr / orig_sr))
    x_old = np.linspace(0.0, 1.0, num=samples.shape[0], endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=out_len, endpoint=False)
    return np.interp(x_new, x_old, samples).astype(np.float32)


def resample_audio_hq(samples: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Anti-aliased polyphase resampler (scipy when available, linear fallback otherwise)."""
    arr = np.asarray(samples, dtype=np.float32)
    if orig_sr == target_sr or arr.size == 0:
        return arr
    try:
        scipy_signal = importlib.import_module("scipy.signal")
    except ImportError:
        return resample_audio_linear(arr, orig_sr, target_sr)
    divisor = math.gcd(orig_sr, target_sr)
    up = target_sr // divisor
    down = orig_sr // divisor
    resampled = scipy_signal.resample_poly(arr, up, down)
    return np.clip(np.asarray(resampled, dtype=np.float32), -1.0, 1.0)


def prepare_reference_audio(
    samples: np.ndarray,
    sample_rate: int,
    *,
    max_duration_s: float,
    trim_top_db: float = 40.0,
    pad_s: float = 0.05,
    min_trimmed_s: float = 0.5,
    target_peak: float = 0.891,
) -> np.ndarray:
    """Clean a reference speaker clip: trim dead edge silence, remove DC, cap length, normalize."""
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if arr.size == 0 or sample_rate <= 0:
        return arr

    peak = float(np.max(np.abs(arr)))
    if peak >= 0.003:
        frame_len = max(1, round(sample_rate * 0.02))
        n_frames = arr.size // frame_len
        if n_frames >= 2:
            frames = arr[: n_frames * frame_len].reshape(n_frames, frame_len)
            centered = frames - np.mean(frames, axis=1, keepdims=True)
            frame_rms = np.sqrt(np.mean(np.square(centered, dtype=np.float32), axis=1))
            max_rms = float(np.max(frame_rms))
            if max_rms > 1e-6:
                rms_thresh = max_rms * (10.0 ** (-trim_top_db / 20.0))
                active = np.flatnonzero(frame_rms >= rms_thresh)
                if active.size > 0:
                    pad_samples = round(sample_rate * pad_s)
                    start = max(0, int(active[0]) * frame_len - pad_samples)
                    end = min(arr.size, (int(active[-1]) + 1) * frame_len + pad_samples)
                    if (end - start) >= round(sample_rate * min_trimmed_s):
                        arr = arr[start:end]

    if float(np.std(arr)) > 1e-6:
        arr = arr - float(np.mean(arr))

    max_samples = max(1, int(sample_rate * max_duration_s))
    if arr.size > max_samples:
        arr = arr[:max_samples]

    post_peak = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
    if post_peak >= 0.003:
        arr = arr * (target_peak / post_peak)
    return np.clip(arr, -1.0, 1.0).astype(np.float32, copy=False)


SILERO_SAMPLE_RATE = 16000
SILERO_FRAME_SAMPLES = 512


class SileroStreamingVad:
    """Streaming Silero VAD with lookahead-aligned probability window and hysteresis."""

    def __init__(
        self,
        *,
        frame_scorer: Callable[[np.ndarray], float],
        reset_fn: Callable[[], None] | None = None,
        threshold: float = 0.5,
        release_margin: float = 0.15,
        hangover_s: float = 0.30,
        window_s: float = 0.54,
    ) -> None:
        self._frame_scorer = frame_scorer
        self._reset_fn = reset_fn
        self._threshold = max(0.0, min(1.0, float(threshold)))
        self._release_margin = max(0.0, float(release_margin))
        self._hangover_s = max(0.0, float(hangover_s))
        self._window_frames = self._calc_window_frames(window_s)
        self._fifo = np.zeros(0, dtype=np.float32)
        self._probs: deque[float] = deque(maxlen=self._window_frames)
        self._active = False
        self._remaining_hangover_s = 0.0
        self._fed_samples = 0

    @property
    def fed_samples(self) -> int:
        """Number of 16 kHz samples fed since the last `evaluate()` call."""
        return self._fed_samples

    @staticmethod
    def _calc_window_frames(window_s: float) -> int:
        return max(
            1, math.ceil(max(0.0, float(window_s)) * SILERO_SAMPLE_RATE / SILERO_FRAME_SAMPLES)
        )

    @classmethod
    def from_torch(
        cls,
        *,
        threshold: float = 0.5,
        release_margin: float = 0.15,
        hangover_s: float = 0.30,
        window_s: float = 0.54,
    ) -> SileroStreamingVad:
        """Load an isolated CPU PyTorch JIT Silero VAD model for a single voice session."""
        torch = importlib.import_module("torch")
        silero_vad = importlib.import_module("silero_vad")
        model = silero_vad.load_silero_vad(onnx=False)

        def _score(frame_512: np.ndarray) -> float:
            with torch.inference_mode():
                tensor = torch.from_numpy(np.ascontiguousarray(frame_512, dtype=np.float32))
                return float(model(tensor, SILERO_SAMPLE_RATE).item())

        return cls(
            frame_scorer=_score,
            reset_fn=model.reset_states,
            threshold=threshold,
            release_margin=release_margin,
            hangover_s=hangover_s,
            window_s=window_s,
        )

    def update_threshold(self, threshold: float) -> None:
        """Update speech activation threshold dynamically (0.0 disables gating)."""
        self._threshold = max(0.0, min(1.0, float(threshold)))

    def update_window(self, window_s: float) -> None:
        """Resize the rolling probability window while preserving recent frame scores."""
        new_frames = self._calc_window_frames(window_s)
        if new_frames != self._window_frames:
            self._window_frames = new_frames
            self._probs = deque(self._probs, maxlen=new_frames)

    def reset(self) -> None:
        """Clear buffered audio, probability history, hangover state, and RNN state."""
        self._fifo = np.zeros(0, dtype=np.float32)
        self._probs.clear()
        self._active = False
        self._remaining_hangover_s = 0.0
        self._fed_samples = 0
        if self._reset_fn is not None:
            self._reset_fn()

    def feed_16k(self, samples_16k: np.ndarray) -> None:
        """Incrementally buffer and score 16 kHz mono float32 audio on CPU."""
        if self._threshold <= 0.0 or samples_16k.size == 0:
            return
        arr = np.asarray(samples_16k, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return
        self._fifo = np.concatenate([self._fifo, arr]) if self._fifo.size > 0 else arr.copy()
        self._fed_samples += arr.shape[0]
        while self._fifo.shape[0] >= SILERO_FRAME_SAMPLES:
            frame = self._fifo[:SILERO_FRAME_SAMPLES]
            self._fifo = self._fifo[SILERO_FRAME_SAMPLES:]
            prob = float(self._frame_scorer(frame))
            self._probs.append(prob)

    def evaluate(self, *, block_s: float | None = None) -> bool:
        """Evaluate speech state with hysteresis and hangover over recently fed samples."""
        if self._threshold <= 0.0:
            self._fed_samples = 0
            return True
        dur_s = (
            float(block_s)
            if block_s is not None
            else (self._fed_samples / float(SILERO_SAMPLE_RATE))
        )
        self._fed_samples = 0
        if dur_s <= 0.0 and not self._probs:
            return self._active

        window_peak = max(self._probs) if self._probs else 0.0
        release_thresh = max(0.0, self._threshold - self._release_margin)

        if not self._active:
            if window_peak >= self._threshold:
                self._active = True
                self._remaining_hangover_s = self._hangover_s
                return True
            return False

        if window_peak >= release_thresh:
            self._remaining_hangover_s = self._hangover_s
            return True

        self._remaining_hangover_s = max(0.0, self._remaining_hangover_s - dur_s)
        if self._remaining_hangover_s > 0.0:
            return True

        self._active = False
        return False

    def is_speech_16k(self, samples_16k: np.ndarray) -> bool:
        """Process 16 kHz mono float32 audio and return True if speech is active."""
        if self._threshold <= 0.0:
            return True
        if samples_16k.size == 0:
            return self._active
        self.feed_16k(samples_16k)
        return self.evaluate()
