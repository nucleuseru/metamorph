"""Full CPU simulation of the Seed-VC real-time voice conversion pipeline.

Mirrors `SeedVCVoicePipeline` and `SeedVCVoiceSession` (ring buffers, stateful
resampling, RMS hangover VAD, SOLA crossfade, lookahead PTS compensation,
reference audio preparation, hot-swapping, and realistic RTX-class inference
latency scaling) using only NumPy — no GPU, PyTorch, or model weights required.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass

import numpy as np
from metamorph_shared.protocol import AudioCodec, FrameFlags

from metamorph_engine_voice.config import VoiceEngineSettings
from metamorph_engine_voice.pipelines.base import (
    AudioChunkIn,
    AudioChunkOut,
    AudioSessionConfig,
    RmsHangoverVad,
    StatefulAudioResampler,
    VoicePipeline,
    VoiceSession,
    encode_pcm_bytes,
    prepare_reference_audio,
    resample_audio_hq,
    soft_limit_audio,
)

logger = logging.getLogger("metamorph_engine_voice.pipelines.mock_voice")

_STFT_N_FFT = 512
_STFT_HOP = 128
_ENVELOPE_BINS = _STFT_N_FFT // 2 + 1


@dataclass(frozen=True, slots=True)
class _SpeakerProfile:
    """Lightweight spectral-envelope profile extracted from reference audio."""

    envelope: np.ndarray  # shape (_ENVELOPE_BINS,), normalized log-smoothed magnitude
    rms: float
    spectral_centroid_hz: float
    duration_s: float


def _smooth_envelope(mag: np.ndarray, kernel_size: int = 9) -> np.ndarray:
    """Compute a smooth spectral envelope over frequency bins."""
    if mag.size == 0:
        return mag
    k = max(1, kernel_size | 1)
    pad = k // 2
    padded = np.pad(mag, (pad, pad), mode="edge")
    kernel = np.ones(k, dtype=np.float32) / float(k)
    return np.convolve(padded, kernel, mode="valid").astype(np.float32, copy=False)


def _extract_speaker_profile(audio: np.ndarray, sample_rate: int) -> _SpeakerProfile:
    """Extract a smoothed spectral envelope and centroid from cleaned reference speech."""
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size < _STFT_N_FFT:
        arr = np.pad(arr, (0, _STFT_N_FFT - arr.size))

    win = np.hanning(_STFT_N_FFT).astype(np.float32)
    n_frames = max(1, 1 + (arr.size - _STFT_N_FFT) // _STFT_HOP)
    acc = np.zeros(_ENVELOPE_BINS, dtype=np.float64)
    for i in range(n_frames):
        start = i * _STFT_HOP
        frame = arr[start : start + _STFT_N_FFT] * win
        acc += np.abs(np.fft.rfft(frame))
    mean_mag = (acc / float(n_frames)).astype(np.float32)
    env = _smooth_envelope(mean_mag, kernel_size=11)
    env = np.maximum(env, 1e-4)
    env = env / float(np.mean(env))

    freqs = np.fft.rfftfreq(_STFT_N_FFT, d=1.0 / float(max(1, sample_rate)))
    centroid = float(np.sum(freqs * mean_mag) / max(float(np.sum(mean_mag)), 1e-6))
    rms = float(np.sqrt(np.mean(np.square(arr, dtype=np.float32))))
    return _SpeakerProfile(
        envelope=env,
        rms=max(rms, 1e-4),
        spectral_centroid_hz=centroid,
        duration_s=arr.size / float(max(1, sample_rate)),
    )


def _morph_voice_window(
    window: np.ndarray,
    profile: _SpeakerProfile,
    *,
    cfg_rate: float,
    diffusion_steps: int,
) -> np.ndarray:
    """Apply fast pure-NumPy spectral-envelope voice morphing driven by ref profile & CFG."""
    arr = np.asarray(window, dtype=np.float32)
    n = arr.size
    if n < _STFT_N_FFT:
        return arr.copy()

    # Blend strength follows cfg_rate (0 -> subtle, 0.7 -> default, >1.0 -> stronger)
    # and gently improves clarity with more diffusion steps.
    step_factor = min(1.0, 0.55 + 0.45 * (min(diffusion_steps, 20) / 20.0))
    strength = float(np.clip((0.25 + 0.55 * cfg_rate) * step_factor, 0.0, 1.0))
    if strength <= 1e-4:
        return arr.copy()

    win = np.hanning(_STFT_N_FFT).astype(np.float32)
    pad = _STFT_N_FFT // 2
    padded = np.pad(arr, (pad, pad), mode="reflect")
    n_frames = 1 + (padded.size - _STFT_N_FFT) // _STFT_HOP
    out_buf = np.zeros(padded.size, dtype=np.float32)
    win_sum = np.zeros(padded.size, dtype=np.float32)
    win_sq = win * win

    ref_env = profile.envelope
    for i in range(n_frames):
        start = i * _STFT_HOP
        frame = padded[start : start + _STFT_N_FFT] * win
        spec = np.fft.rfft(frame)
        mag = np.abs(spec).astype(np.float32)
        src_env = np.maximum(_smooth_envelope(mag, kernel_size=11), 1e-4)
        src_env_norm = src_env / float(np.mean(src_env))

        # Bounded spectral-envelope transfer ratio prevents harsh resonance spikes.
        ratio = np.clip(ref_env / np.maximum(src_env_norm, 1e-4), 0.35, 2.8)
        gain = (1.0 - strength) + strength * ratio
        morphed = np.fft.irfft(spec * gain, n=_STFT_N_FFT).astype(np.float32)
        out_buf[start : start + _STFT_N_FFT] += morphed * win
        win_sum[start : start + _STFT_N_FFT] += win_sq

    valid = win_sum > 1e-6
    out_buf[valid] /= win_sum[valid]
    result = out_buf[pad : pad + n]

    # Gently match output loudness toward source/reference balance.
    src_rms = float(np.sqrt(np.mean(np.square(arr, dtype=np.float32))))
    out_rms = float(np.sqrt(np.mean(np.square(result, dtype=np.float32))))
    if out_rms > 1e-6 and src_rms > 1e-6:
        target_rms = src_rms * (0.85 + 0.15 * min(1.5, profile.rms / max(src_rms, 1e-3)))
        result = result * float(np.clip(target_rms / out_rms, 0.5, 2.0))

    return np.clip(result, -1.0, 1.0).astype(np.float32, copy=False)


class SimulatedVoiceSession(VoiceSession):
    """Streaming Seed-VC ring buffer + SOLA crossfade voice conversion session on CPU."""

    def __init__(self, pipeline: SimulatedVoicePipeline, config: AudioSessionConfig) -> None:
        self._pipeline = pipeline
        self._config = config
        self._sr = pipeline.settings.voice_sample_rate
        self._zc = max(1, self._sr // 50)  # 20ms frame hop at 50Hz semantic rate

        self._vad = RmsHangoverVad(
            threshold_db=config.vad_threshold_db,
            hangover_s=pipeline.settings.voice_vad_hangover_s,
            adaptive_noise_floor=pipeline.settings.voice_vad_adaptive_noise_floor,
            noise_margin_db=pipeline.settings.voice_vad_noise_margin_db,
        )

        self._out_seq = 0
        self._pending_in = np.zeros(0, dtype=np.float32)
        self._pending_start_pts_us: int | None = None
        self._resampler_in: StatefulAudioResampler | None = None
        self._resampler_in_sr: int | None = None
        self._resampler_out: StatefulAudioResampler | None = None
        self._resampler_out_sr: int | None = None

        self._init_buffers()

    def _init_buffers(self) -> None:
        settings = self._pipeline.settings
        self._block_frame = (
            max(1, round(self._config.block_time_s * self._sr / self._zc)) * self._zc
        )
        self._crossfade_frame = (
            max(1, round(settings.voice_crossfade_s * self._sr / self._zc)) * self._zc
        )
        self._sola_buffer_frame = min(self._crossfade_frame, 4 * self._zc)
        self._sola_search_frame = self._zc
        self._extra_frame = (
            max(1, round(settings.voice_extra_context_left_s * self._sr / self._zc)) * self._zc
        )
        self._extra_dit_frame = (
            max(1, round(settings.voice_extra_dit_context_left_s * self._sr / self._zc)) * self._zc
        )
        if self._extra_frame < self._extra_dit_frame:
            self._extra_frame = self._extra_dit_frame
        self._extra_frame_right = (
            max(0, round(settings.voice_extra_context_right_s * self._sr / self._zc)) * self._zc
        )

        self._skip_head = self._extra_frame // self._zc
        self._skip_tail = self._extra_frame_right // self._zc
        self._return_length = (
            self._block_frame + self._sola_buffer_frame + self._sola_search_frame
        ) // self._zc
        self._ce_dit_diff_s = max(
            0.0,
            (self._extra_frame - self._extra_dit_frame) / float(self._sr),
        )
        self._lookahead_us = round(
            (self._extra_frame_right + self._sola_buffer_frame + self._sola_search_frame)
            * 1_000_000
            / float(self._sr)
        )

        total_len = (
            self._extra_frame
            + self._crossfade_frame
            + self._sola_search_frame
            + self._block_frame
            + self._extra_frame_right
        )
        self._input_wav = np.zeros(total_len, dtype=np.float32)
        self._sola_buffer = np.zeros(self._sola_buffer_frame, dtype=np.float32)
        self._sola_is_silent = True
        self._fade_in_window = (
            np.sin(
                0.5 * np.pi * np.linspace(0.0, 1.0, num=self._sola_buffer_frame, dtype=np.float32)
            )
            ** 2
        ).astype(np.float32)
        self._fade_out_window = (1.0 - self._fade_in_window).astype(np.float32)

    def _resample_incoming(self, samples: np.ndarray, input_sr: int) -> np.ndarray:
        if input_sr == self._sr or samples.size == 0:
            return samples.astype(np.float32, copy=False)
        if self._resampler_in is None or self._resampler_in_sr != input_sr:
            self._resampler_in = StatefulAudioResampler(input_sr, self._sr)
            self._resampler_in_sr = input_sr
        return self._resampler_in.process(samples)

    def _resample_outgoing(self, samples: np.ndarray, output_sr: int) -> np.ndarray:
        if output_sr == self._sr or samples.size == 0:
            return samples.astype(np.float32, copy=False)
        if self._resampler_out is None or self._resampler_out_sr != output_sr:
            self._resampler_out = StatefulAudioResampler(self._sr, output_sr)
            self._resampler_out_sr = output_sr
        return self._resampler_out.process(samples)

    def _check_speech(self, block_model_sr: np.ndarray) -> bool:
        if self._pipeline.settings.voice_vad_backend == "none":
            return True
        return self._vad.is_speech(block_model_sr, self._sr)

    def push_audio(self, chunk: AudioChunkIn) -> list[AudioChunkOut]:
        samples = self._resample_incoming(chunk.samples, chunk.sample_rate)
        if samples.size == 0:
            return []
        if self._pending_in.size == 0:
            self._pending_start_pts_us = chunk.pts_us
        self._pending_in = np.concatenate([self._pending_in, samples])

        outputs: list[AudioChunkOut] = []
        block_dur_us = round(self._block_frame * 1_000_000 / float(self._sr))

        while self._pending_in.shape[0] >= self._block_frame:
            block = self._pending_in[: self._block_frame]
            self._pending_in = self._pending_in[self._block_frame :]
            block_pts_us = (
                self._pending_start_pts_us
                if self._pending_start_pts_us is not None
                else chunk.pts_us
            )
            if self._pending_in.size > 0 and self._pending_start_pts_us is not None:
                self._pending_start_pts_us += block_dur_us
            else:
                self._pending_start_pts_us = None

            outputs.append(self._process_block(block, block_pts_us))
        return outputs

    def _sola_stitch(self, infer_wav: np.ndarray, *, is_silent: bool) -> np.ndarray:
        """Apply pure-NumPy SOLA cross-correlation alignment and sin^2 crossfade."""
        needed = self._block_frame + self._sola_buffer_frame + self._sola_search_frame
        if infer_wav.size < needed:
            infer_wav = np.pad(infer_wav, (0, needed - infer_wav.size))

        search_seg = infer_wav[: self._sola_buffer_frame + self._sola_search_frame]
        if self._sola_search_frame > 0 and np.any(self._sola_buffer):
            cor_nom = np.correlate(search_seg, self._sola_buffer, mode="valid")
            # Rolling energy via cumsum matches F.conv1d(x**2, ones) exactly.
            sq = search_seg.astype(np.float64) ** 2
            csum = np.concatenate(([0.0], np.cumsum(sq)))
            energy = csum[self._sola_buffer_frame :] - csum[: -self._sola_buffer_frame]
            cor_den = np.sqrt(np.maximum(energy, 0.0) + 1e-8)
            scores = cor_nom / cor_den
            sola_offset = int(np.argmax(scores)) if scores.size > 1 else 0
        else:
            sola_offset = 0

        aligned = infer_wav[
            sola_offset : sola_offset + self._block_frame + self._sola_buffer_frame
        ].copy()
        aligned[: self._sola_buffer_frame] *= self._fade_in_window
        aligned[: self._sola_buffer_frame] += self._sola_buffer * self._fade_out_window
        self._sola_buffer[:] = aligned[
            self._block_frame : self._block_frame + self._sola_buffer_frame
        ]
        self._sola_is_silent = is_silent and (self._block_frame >= self._sola_buffer_frame)
        return aligned[: self._block_frame]

    def _process_block(self, block: np.ndarray, block_pts_us: int) -> AudioChunkOut:
        out_pts_us = max(0, block_pts_us - self._lookahead_us)
        speech_active = self._check_speech(block)

        with self._pipeline.infer_lock:
            self._input_wav[: -self._block_frame] = self._input_wav[self._block_frame :]
            self._input_wav[-self._block_frame :] = block

            flags = FrameFlags.NONE
            infer_wav: np.ndarray | None
            if self._config.passthrough or not self._pipeline.has_reference_audio:
                infer_wav = self._input_wav[self._extra_frame :].copy()
                if self._config.passthrough:
                    flags |= FrameFlags.PASSTHROUGH
            elif not speech_active:
                infer_wav = None
                flags |= FrameFlags.SILENCE
            else:
                infer_wav = self._pipeline.infer_window(
                    input_wav=self._input_wav,
                    skip_head=self._skip_head,
                    skip_tail=self._skip_tail,
                    return_length=self._return_length,
                    diffusion_steps=self._config.diffusion_steps,
                    cfg_rate=self._config.cfg_rate,
                    ce_dit_diff_s=self._ce_dit_diff_s,
                )
                flags |= FrameFlags.SPEECH_ACTIVE

            is_silent = bool(flags & FrameFlags.SILENCE)
            if is_silent and self._sola_is_silent:
                zero_block = np.zeros(self._block_frame, dtype=np.float32)
                if self._config.output_sample_rate == self._sr and self._resampler_out is None:
                    emitted_np = zero_block
                else:
                    emitted_np = self._resample_outgoing(
                        zero_block, self._config.output_sample_rate
                    )
            else:
                if infer_wav is None:
                    infer_wav = np.zeros(
                        self._block_frame + self._sola_buffer_frame + self._sola_search_frame,
                        dtype=np.float32,
                    )
                emitted_model_sr = self._sola_stitch(infer_wav, is_silent=is_silent)
                emitted_np = self._resample_outgoing(
                    emitted_model_sr, self._config.output_sample_rate
                )
                emitted_np = soft_limit_audio(emitted_np)

        self._out_seq += 1
        return AudioChunkOut(
            payload=encode_pcm_bytes(emitted_np, self._config.output_codec),
            codec=self._config.output_codec,
            sample_rate=self._config.output_sample_rate,
            seq=self._out_seq,
            pts_us=out_pts_us,
            flags=flags,
        )

    def update_config(self, config: AudioSessionConfig) -> None:
        reinit = abs(config.block_time_s - self._config.block_time_s) > 1e-4
        self._config = config
        self._vad.update_threshold(config.vad_threshold_db)
        if reinit:
            self._init_buffers()

    def update_reference_audio(self, audio_f32: np.ndarray, sample_rate: int) -> None:
        self._pipeline.set_reference_audio(audio_f32, sample_rate)

    def close(self) -> None:
        self._pending_in = np.zeros(0, dtype=np.float32)


class SimulatedVoicePipeline(VoicePipeline):
    """Full CPU simulator for Seed-VC v1 real-time voice conversion."""

    def __init__(
        self,
        settings: VoiceEngineSettings,
        *,
        simulate_latency: bool = True,
    ) -> None:
        self.settings = settings
        self.simulate_latency = simulate_latency
        self.infer_lock = threading.Lock()
        self._warmed = False
        self._profile: _SpeakerProfile | None = None

    @property
    def has_reference_audio(self) -> bool:
        return self._profile is not None

    def estimate_infer_latency_ms(
        self,
        *,
        diffusion_steps: int,
        cfg_rate: float,
    ) -> float:
        """Estimate RTX-class Seed-VC inference latency (ms) from current settings."""
        s = self.settings
        # Base XLSR + length regulator + HiFT vocoder overhead
        base_ms = 18.0 if s.voice_use_cuda_graphs else 30.0
        if not s.voice_hift_mixed_precision:
            base_ms += 4.0
        base_ms += max(0.0, s.voice_hift_left_context_s - 0.25) * 6.0

        # Per-Euler-step DiT cost scales with dtype, CFG, and DiT left context
        step_ms = 4.5 if s.voice_dtype == "float32" else 2.8
        cfg_scale = 1.0 if cfg_rate > 0.0 else 0.65
        ctx_scale = 0.8 + 0.2 * (s.voice_extra_dit_context_left_s / 1.5)
        return base_ms + diffusion_steps * step_ms * cfg_scale * ctx_scale

    def warmup(self) -> None:
        if self._warmed:
            return
        t0 = time.monotonic()
        sr = self.settings.voice_sample_rate
        self._warmed = True

        if self.settings.warmup_on_startup:
            warmup_steps = min(
                self.settings.voice_warmup_diffusion_steps,
                self.settings.voice_diffusion_steps,
            )
            t_ref = np.arange(sr, dtype=np.float32) / float(sr)
            dummy_ref = (0.05 * np.sin(2.0 * np.pi * 220.0 * t_ref)).astype(np.float32)
            self.set_reference_audio(dummy_ref, sr)
            sess = self.create_session(
                AudioSessionConfig(
                    input_sample_rate=sr,
                    output_sample_rate=sr,
                    diffusion_steps=warmup_steps,
                    cfg_rate=self.settings.voice_cfg_rate,
                    block_time_s=self.settings.voice_block_time_s,
                    vad_threshold_db=-90.0,
                )
            )
            zc = max(1, sr // 50)
            blk_len = max(1, round(self.settings.voice_block_time_s * sr / zc)) * zc
            t_blk = np.arange(blk_len, dtype=np.float32) / float(sr)
            dummy_blk = (0.05 * np.sin(2.0 * np.pi * 220.0 * t_blk)).astype(np.float32)
            sess.push_audio(
                AudioChunkIn(
                    samples=dummy_blk,
                    sample_rate=sr,
                    codec=AudioCodec.PCM_F32LE,
                    seq=1,
                    pts_us=0,
                )
            )
            sess.close()
            self._profile = None

        logger.info(
            "Simulated Seed-VC voice pipeline warmed up in %.2fs (sr=%d, block=%.2fs, "
            "steps=%d, cfg=%.2f, est_infer=%.0fms)",
            time.monotonic() - t0,
            sr,
            self.settings.voice_block_time_s,
            self.settings.voice_diffusion_steps,
            self.settings.voice_cfg_rate,
            self.estimate_infer_latency_ms(
                diffusion_steps=self.settings.voice_diffusion_steps,
                cfg_rate=self.settings.voice_cfg_rate,
            ),
        )

    def prewarm_reference_graph(self) -> None:
        """Mirror `SeedVCVoicePipeline.prewarm_reference_graph` for startup bootstrap."""
        if (
            not self._warmed
            or not self.has_reference_audio
            or not self.settings.warmup_on_startup
            or not self.settings.voice_use_cuda_graphs
        ):
            return
        if self.simulate_latency:
            time.sleep(0.05)

    def set_reference_audio(self, audio_f32: np.ndarray, sample_rate: int) -> None:
        sr = self.settings.voice_sample_rate
        max_prompt_s = self.settings.voice_max_prompt_length_s
        cleaned = prepare_reference_audio(
            audio_f32,
            sample_rate,
            max_duration_s=max_prompt_s,
        )
        max_samples = int(sr * max_prompt_s)
        resampled = (
            cleaned[:max_samples]
            if sample_rate == sr
            else resample_audio_hq(cleaned, sample_rate, sr)[:max_samples]
        )
        t0 = time.monotonic()
        profile = _extract_speaker_profile(resampled, sr)
        with self.infer_lock:
            self._profile = profile
        if self.simulate_latency:
            # Simulate XLSR + CAMPPlus + Mel reference encoding (~25ms on GPU)
            remaining = 0.025 - (time.monotonic() - t0)
            if remaining > 0.0:
                time.sleep(remaining)

    def infer_window(
        self,
        *,
        input_wav: np.ndarray,
        skip_head: int,
        skip_tail: int,
        return_length: int,
        diffusion_steps: int,
        cfg_rate: float,
        ce_dit_diff_s: float,
    ) -> np.ndarray:
        """Run one simulated causal sliding-window inference pass."""
        del skip_head, ce_dit_diff_s
        profile = self._profile
        if profile is None:
            raise RuntimeError("No reference audio loaded for SimulatedVoicePipeline.")

        t0 = time.monotonic()
        sr = self.settings.voice_sample_rate
        zc = max(1, sr // 50)
        output_len = return_length * zc
        tail_len = skip_tail * zc

        # Slice the exact causal window (return_length + right lookahead) from ring buffer.
        end_idx = -tail_len if tail_len > 0 else None
        start_idx = max(0, input_wav.size - output_len - tail_len)
        window = input_wav[start_idx:end_idx]
        morphed = _morph_voice_window(
            window,
            profile,
            cfg_rate=cfg_rate,
            diffusion_steps=diffusion_steps,
        )

        if self.simulate_latency:
            target_s = (
                self.estimate_infer_latency_ms(
                    diffusion_steps=diffusion_steps,
                    cfg_rate=cfg_rate,
                )
                / 1000.0
            )
            remaining = target_s - (time.monotonic() - t0)
            if remaining > 0.0:
                time.sleep(remaining)

        return morphed

    def create_session(self, config: AudioSessionConfig) -> VoiceSession:
        return SimulatedVoiceSession(self, config)

    def close(self) -> None:
        self._profile = None
        self._warmed = False
