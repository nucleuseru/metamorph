"""Streaming audio DSP helpers: PCM coding, resampling, peak limiting, and VAD."""

from __future__ import annotations

import importlib
import math

import numpy as np

from metamorph_engine.server.protocol import AudioCodec, ProtocolError


def decode_pcm_bytes(payload: bytes | memoryview, codec: AudioCodec) -> np.ndarray:
    """Convert raw PCM bytes (F32LE or S16LE) into mono float32 samples in [-1, 1]."""
    nbytes = memoryview(payload).nbytes
    if codec == AudioCodec.PCM_F32LE:
        if nbytes % 4 != 0:
            raise ProtocolError(
                f"Invalid PCM_F32LE payload length ({nbytes} bytes); expected multiple of 4."
            )
        arr = np.frombuffer(payload, dtype="<f4").astype(np.float32, copy=False)
        return np.clip(np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0)
    if codec == AudioCodec.PCM_S16LE:
        if nbytes % 2 != 0:
            raise ProtocolError(
                f"Invalid PCM_S16LE payload length ({nbytes} bytes); expected even byte count."
            )
        arr = np.frombuffer(payload, dtype="<i2").astype(np.float32) / 32768.0
        return np.clip(arr, -1.0, 1.0)
    raise ValueError(f"Unsupported audio codec: {codec}")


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


def encode_pcm_bytes(samples: np.ndarray, codec: AudioCodec) -> bytes:
    """Serialize mono float32 samples into PCM wire bytes (F32LE or S16LE)."""
    clipped = np.clip(samples, -1.0, 1.0)
    if codec == AudioCodec.PCM_F32LE:
        return clipped.astype("<f4", copy=False).tobytes()
    if codec == AudioCodec.PCM_S16LE:
        return (clipped * 32767.0).astype("<i2").tobytes()
    raise ValueError(f"Unsupported audio codec: {codec}")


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


class RmsHangoverVad:
    """Sub-frame peak RMS energy VAD with adaptive noise floor and hangover smoothing."""

    def __init__(
        self,
        threshold_db: float = -38.0,
        hangover_s: float = 0.25,
        *,
        subframe_ms: float = 20.0,
        adaptive_noise_floor: bool = False,
        noise_margin_db: float = 14.0,
        max_noise_floor_db: float = -30.0,
    ) -> None:
        self._threshold_db = threshold_db
        self._hangover_s = hangover_s
        self._subframe_ms = subframe_ms
        self._adaptive_noise_floor = adaptive_noise_floor
        self._noise_margin_db = noise_margin_db
        self._max_noise_floor_db = max_noise_floor_db
        self._remaining_hangover_s = 0.0
        self._noise_floor_db: float | None = None

    @property
    def noise_floor_db(self) -> float | None:
        """Return estimated background noise floor in dBFS, if measured."""
        return self._noise_floor_db

    def update_threshold(self, threshold_db: float) -> None:
        """Update base energy threshold dynamically."""
        self._threshold_db = threshold_db

    def is_speech(self, samples: np.ndarray, sample_rate: int) -> bool:
        """Return True if any sub-frame exceeds threshold or within hangover tail."""
        if samples.size == 0 or sample_rate <= 0:
            return False

        arr = np.asarray(samples, dtype=np.float32)
        filtered = arr - float(np.mean(arr))
        frame_len = max(1, round(sample_rate * self._subframe_ms / 1000.0))
        n_full = filtered.shape[0] // frame_len
        subframe_rms: list[float] = []
        if n_full > 0:
            frames = filtered[: n_full * frame_len].reshape(n_full, frame_len)
            rms_arr = np.sqrt(np.mean(np.square(frames, dtype=np.float32), axis=1))
            subframe_rms.extend(float(v) for v in rms_arr)
        rem = filtered[n_full * frame_len :]
        if rem.size > 0:
            subframe_rms.append(float(np.sqrt(np.mean(np.square(rem, dtype=np.float32)))))

        peak_rms = max(subframe_rms)
        floor_rms = min(subframe_rms)
        peak_db = 20.0 * float(np.log10(max(peak_rms, 1e-7)))
        floor_db = 20.0 * float(np.log10(max(floor_rms, 1e-7)))

        effective_threshold = self._threshold_db
        if (
            self._adaptive_noise_floor
            and self._threshold_db > -85.0
            and self._noise_floor_db is not None
        ):
            capped_floor = min(self._max_noise_floor_db, self._noise_floor_db)
            effective_threshold = max(self._threshold_db, capped_floor + self._noise_margin_db)

        chunk_s = samples.shape[0] / float(sample_rate)
        stationary_hum = (peak_db - floor_db) <= 3.0 and floor_db <= self._max_noise_floor_db
        if (
            self._adaptive_noise_floor
            and floor_db > -120.0
            and (peak_db < effective_threshold or stationary_hum)
        ):
            if self._noise_floor_db is None:
                self._noise_floor_db = floor_db
            else:
                alpha = 0.2 if floor_db < self._noise_floor_db else 0.1
                self._noise_floor_db = (1.0 - alpha) * self._noise_floor_db + alpha * floor_db
            if self._threshold_db > -85.0:
                capped_floor = min(self._max_noise_floor_db, self._noise_floor_db)
                effective_threshold = max(self._threshold_db, capped_floor + self._noise_margin_db)

        if peak_db >= effective_threshold:
            self._remaining_hangover_s = self._hangover_s
            return True

        if self._remaining_hangover_s >= 0.5 * chunk_s and self._remaining_hangover_s > 0.0:
            self._remaining_hangover_s = max(0.0, self._remaining_hangover_s - chunk_s)
            return True
        self._remaining_hangover_s = 0.0
        return False
