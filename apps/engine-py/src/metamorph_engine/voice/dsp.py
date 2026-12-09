"""Streaming audio DSP helpers: PCM coding, resampling, peak limiting, and Silero VAD."""

from __future__ import annotations

import importlib
import math
from collections import deque
from collections.abc import Callable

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
        if self._reset_fn is not None:
            self._reset_fn()

    def is_speech_16k(self, samples_16k: np.ndarray) -> bool:
        """Process 16 kHz mono float32 audio and return True if speech is active."""
        if self._threshold <= 0.0:
            return True
        if samples_16k.size == 0:
            return self._active

        arr = np.asarray(samples_16k, dtype=np.float32).reshape(-1)
        self._fifo = np.concatenate([self._fifo, arr]) if self._fifo.size > 0 else arr.copy()

        while self._fifo.shape[0] >= SILERO_FRAME_SAMPLES:
            frame = self._fifo[:SILERO_FRAME_SAMPLES]
            self._fifo = self._fifo[SILERO_FRAME_SAMPLES:]
            prob = float(self._frame_scorer(frame))
            self._probs.append(prob)

        block_s = arr.shape[0] / float(SILERO_SAMPLE_RATE)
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

        self._remaining_hangover_s = max(0.0, self._remaining_hangover_s - block_s)
        if self._remaining_hangover_s > 0.0:
            return True

        self._active = False
        return False
