"""Per-stream real-time Seed-VC voice conversion session."""

from __future__ import annotations

import contextlib
import logging
import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from metamorph_engine.voice.seedvc.pipeline import SeedVCVoicePipeline

import numpy as np

from metamorph_engine.server.protocol import FrameFlags
from metamorph_engine.voice.base import (
    VOICE_EXTRA_CONTEXT_LEFT_S,
    VOICE_MAX_PROMPT_LENGTH_S,
    AudioChunkIn,
    AudioChunkOut,
    AudioSessionConfig,
    VoiceSession,
)
from metamorph_engine.voice.dsp import (
    LightVocalPolish,
    SileroStreamingVad,
    resample_audio_hq,
    soft_limit_audio,
)
from metamorph_engine.voice.seedvc.loader import (
    VOICE_CROSSFADE_S,
    VOICE_EXTRA_CONTEXT_RIGHT_S,
    VOICE_EXTRA_DIT_CONTEXT_LEFT_S,
    VOICE_VAD_HANGOVER_S,
    VOICE_VAD_RELEASE_MARGIN,
)

logger = logging.getLogger("metamorph_engine.voice.seedvc")


class SeedVCVoiceSession(VoiceSession):
    """Streaming Seed-VC ring buffer + SOLA crossfade voice conversion session."""

    def __init__(self, pipeline: SeedVCVoicePipeline, config: AudioSessionConfig) -> None:
        self._pipeline = pipeline
        self._config = config
        self._loaded = pipeline.require_loaded()
        self._torch = self._loaded.torch
        self._sr = self._loaded.sr
        self._zc = self._sr // 50  # 20ms frame hop at 50Hz semantic rate
        self._sola_sr = self._loaded.out_sr
        self._sola_zc = self._sola_sr // 50

        self._out_seq = 0
        self._pending_in = np.zeros(0, dtype=np.float32)
        self._pending_start_pts_us: int | None = None
        self._vad_fed_samples = 0
        self._infer_count = 0
        self._infer_ms_sum = 0.0
        self._infer_ms_max = 0.0
        self._infer_logged_first = False
        self._resampler_16k: Any | None = (
            self._loaded.torchaudio.transforms.Resample(
                orig_freq=self._sr,
                new_freq=16000,
                dtype=self._torch.float32,
            ).to(self._loaded.device)
            if self._loaded.torchaudio is not None
            else None
        )
        self._resampler_passthrough: Any | None = (
            self._loaded.torchaudio.transforms.Resample(
                orig_freq=self._sr,
                new_freq=self._sola_sr,
                dtype=self._torch.float32,
            ).to(self._loaded.device)
            if (self._loaded.torchaudio is not None and self._sola_sr != self._sr)
            else None
        )
        self._vocal_chain = LightVocalPolish(sample_rate=config.output_sample_rate)

        self._init_buffers()
        self._vad = SileroStreamingVad.from_torch(
            threshold=config.vad_threshold,
            release_margin=VOICE_VAD_RELEASE_MARGIN,
            hangover_s=VOICE_VAD_HANGOVER_S,
            window_s=self._config.block_time_s + self._lookahead_us / 1_000_000.0,
        )

    def _init_buffers(self) -> None:
        torch = self._torch
        device = self._loaded.device

        self._block_frames_50hz = max(1, round(self._config.block_time_s * self._sr / self._zc))
        self._crossfade_frames_50hz = max(1, round(VOICE_CROSSFADE_S * self._sr / self._zc))
        self._sola_buffer_frames_50hz = min(self._crossfade_frames_50hz, 4)

        self._block_frame = self._block_frames_50hz * self._zc
        self._crossfade_frame = self._crossfade_frames_50hz * self._zc
        self._sola_buffer_frame = self._sola_buffer_frames_50hz * self._zc
        self._sola_search_frame = self._zc
        self._extra_frame = (
            max(1, round(VOICE_EXTRA_CONTEXT_LEFT_S * self._sr / self._zc)) * self._zc
        )
        self._extra_dit_frame = (
            max(1, round(VOICE_EXTRA_DIT_CONTEXT_LEFT_S * self._sr / self._zc)) * self._zc
        )
        if self._extra_frame < self._extra_dit_frame:
            self._extra_frame = self._extra_dit_frame
        self._extra_frame_right = (
            max(0, round(VOICE_EXTRA_CONTEXT_RIGHT_S * self._sr / self._zc)) * self._zc
        )

        # SOLA crossfade runs at `self._sola_sr` (48 kHz when LavaSR v2 is active, else 22.05 kHz)
        self._out_block_frame = self._block_frames_50hz * self._sola_zc
        self._out_sola_buffer_frame = self._sola_buffer_frames_50hz * self._sola_zc
        self._out_sola_search_frame = self._sola_zc

        self._skip_head = self._extra_frame // self._zc
        self._skip_tail = self._extra_frame_right // self._zc
        self._return_length = self._block_frames_50hz + self._sola_buffer_frames_50hz + 1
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
        self._input_wav = torch.zeros(total_len, device=device, dtype=torch.float32)
        self._input_wav_res = torch.zeros(
            320 * total_len // self._zc, device=device, dtype=torch.float32
        )
        self._sola_buffer = torch.zeros(
            self._out_sola_buffer_frame, device=device, dtype=torch.float32
        )
        self._sola_ones = torch.ones(
            1, 1, self._out_sola_buffer_frame, device=device, dtype=torch.float32
        )
        self._sola_is_silent = True
        self._vad_fed_samples = 0
        self._infer_count = 0
        self._infer_ms_sum = 0.0
        self._infer_ms_max = 0.0
        self._infer_logged_first = False
        self._fade_in_window = (
            torch.sin(
                0.5
                * np.pi
                * torch.linspace(0.0, 1.0, steps=self._out_sola_buffer_frame, device=device)
            )
            ** 2
        )
        self._fade_out_window = 1.0 - self._fade_in_window
        if hasattr(self, "_vad"):
            self._vad.update_window(self._config.block_time_s + self._lookahead_us / 1_000_000.0)
            self._vad.reset()
        if getattr(self, "_vocal_chain", None) is not None:
            if self._vocal_chain.sample_rate != self._config.output_sample_rate:
                self._vocal_chain = LightVocalPolish(sample_rate=self._config.output_sample_rate)
            else:
                self._vocal_chain.reset()

    def _resample_incoming(self, samples: np.ndarray, input_sr: int) -> np.ndarray:
        if input_sr == self._sr or samples.size == 0:
            return samples
        return resample_audio_hq(samples, input_sr, self._sr)

    def _resample_outgoing(self, tensor: Any, output_sr: int) -> np.ndarray:
        audio = tensor.detach().cpu().numpy().astype(np.float32)
        if output_sr == self._sola_sr or audio.size == 0:
            return audio
        return resample_audio_hq(audio, self._sola_sr, output_sr)

    def _passthrough_at_sola_sr(self) -> Any:
        raw = self._input_wav[self._extra_frame :].clone()
        needed = self._out_block_frame + self._out_sola_buffer_frame + self._out_sola_search_frame
        if self._sola_sr == self._sr:
            out = raw
        elif self._resampler_passthrough is not None:
            out = self._resampler_passthrough(raw.unsqueeze(0)).squeeze(0)
        else:
            resampled = resample_audio_hq(
                raw.detach().cpu().numpy().astype(np.float32),
                self._sr,
                self._sola_sr,
            )
            out = self._torch.from_numpy(resampled).to(self._loaded.device)
        if int(out.shape[0]) < needed:
            out = self._loaded.F.pad(out, (0, needed - int(out.shape[0])))
        return out

    def _can_feed_vad(self) -> bool:
        vad = getattr(self, "_vad", None)
        cfg = getattr(self, "_config", None)
        pipeline = getattr(self, "_pipeline", None)
        return (
            vad is not None
            and cfg is not None
            and pipeline is not None
            and cfg.vad_threshold > 0.0
            and pipeline.has_reference_audio
        )

    def _feed_vad_samples(self, samples_sr: np.ndarray) -> None:
        if samples_sr.size == 0:
            return
        chunk_16k = resample_audio_hq(samples_sr, self._sr, 16000)
        self._vad.feed_16k(chunk_16k)

    def push_audio(self, chunk: AudioChunkIn) -> list[AudioChunkOut]:
        samples = self._resample_incoming(chunk.samples, chunk.sample_rate)
        if samples.size == 0:
            return []
        vad_fed = getattr(self, "_vad_fed_samples", 0)
        if self._pending_in.size == 0 or self._pending_start_pts_us is None:
            self._pending_in = samples
            self._pending_start_pts_us = chunk.pts_us
            vad_fed = 0
        else:
            expected_pts_us = self._pending_start_pts_us + round(
                self._pending_in.shape[0] * 1_000_000 / float(self._sr)
            )
            if chunk.pts_us - expected_pts_us > 100_000:
                # Forward PTS jump (dropped backlog, packet loss, or mute gap): drop stale
                # partial prefix and resync timeline to live capture PTS so lag never drifts.
                self._pending_in = samples
                self._pending_start_pts_us = chunk.pts_us
                vad_fed = 0
                vad = getattr(self, "_vad", None)
                if vad is not None:
                    vad.reset()
            else:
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

            if self._can_feed_vad():
                already_fed = min(vad_fed, self._block_frame)
                if already_fed < self._block_frame:
                    self._feed_vad_samples(block[already_fed:])
                vad_fed = max(0, vad_fed - self._block_frame)
            else:
                vad_fed = 0
            self._vad_fed_samples = vad_fed

            out_chunk = self._process_block(block, block_pts_us)
            outputs.append(out_chunk)

        # Feed partial tail incrementally on CPU while waiting for the rest of the block
        # so Silero VAD completes ahead of block emission with zero GPU->CPU sync stall.
        if self._pending_in.shape[0] > vad_fed and self._can_feed_vad():
            self._feed_vad_samples(self._pending_in[vad_fed:])
            vad_fed = self._pending_in.shape[0]
        self._vad_fed_samples = vad_fed
        return outputs

    def _process_block(self, block: np.ndarray, block_pts_us: int) -> AudioChunkOut:
        torch = self._torch
        F = self._loaded.F
        device = self._loaded.device

        out_pts_us = max(0, block_pts_us - self._lookahead_us)

        with (
            self._pipeline.infer_lock,
            torch.no_grad(),
        ):
            stream_ctx = (
                torch.cuda.stream(self._pipeline.cuda_stream)
                if self._pipeline.cuda_stream is not None
                else contextlib.nullcontext()
            )
            with stream_ctx:
                self._input_wav[: -self._block_frame] = self._input_wav[self._block_frame :].clone()
                self._input_wav[-self._block_frame :] = torch.from_numpy(block).to(device)

                block_16k = 320 * self._block_frame // self._zc
                self._input_wav_res[:-block_16k] = self._input_wav_res[block_16k:].clone()
                tail_src = self._input_wav[-self._block_frame - 2 * self._zc :]
                if self._resampler_16k is not None:
                    tail_16k = self._resampler_16k(tail_src.unsqueeze(0)).squeeze(0)
                else:
                    tail_16k = self._loaded.torchaudio.functional.resample(
                        tail_src.unsqueeze(0), self._sr, 16000
                    ).squeeze(0)
                fill_len = 320 * (self._block_frame // self._zc + 1)
                slice_16k = tail_16k[320 : 320 + fill_len]
                if slice_16k.shape[0] < fill_len:
                    slice_16k = F.pad(slice_16k, (0, fill_len - slice_16k.shape[0]))
                self._input_wav_res[-fill_len:] = slice_16k

                flags = FrameFlags.NONE
                infer_t0: float | None = None
                if not self._pipeline.has_reference_audio:
                    infer_wav = self._passthrough_at_sola_sr()
                else:
                    if self._config.vad_threshold > 0.0 and self._vad.fed_samples == 0:
                        self._feed_vad_samples(block)
                    if not self._vad.evaluate(block_s=self._config.block_time_s):
                        infer_wav = None
                        flags |= FrameFlags.SILENCE
                    else:
                        infer_t0 = time.perf_counter()
                        infer_wav = self._pipeline.infer_window(
                            input_wav_res=self._input_wav_res,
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
                    zero_block = np.zeros(self._out_block_frame, dtype=np.float32)
                    if self._config.output_sample_rate == self._sola_sr:
                        emitted_np = zero_block
                    else:
                        emitted_np = resample_audio_hq(
                            zero_block, self._sola_sr, self._config.output_sample_rate
                        )
                    if self._vocal_chain is not None:
                        self._vocal_chain.decay_silence(self._config.block_time_s)
                else:
                    sola_min_len = (
                        self._out_block_frame
                        + self._out_sola_buffer_frame
                        + self._out_sola_search_frame
                    )
                    if infer_wav is None:
                        infer_wav = torch.zeros(sola_min_len, device=device, dtype=torch.float32)
                    elif int(infer_wav.shape[0]) < sola_min_len:
                        infer_wav = F.pad(infer_wav, (0, sola_min_len - int(infer_wav.shape[0])))

                    # SOLA crossfade at `self._sola_sr` for artifact-free chunk stitching
                    conv_input = infer_wav[
                        None, None, : self._out_sola_buffer_frame + self._out_sola_search_frame
                    ]
                    cor_nom = F.conv1d(conv_input, self._sola_buffer[None, None, :])
                    cor_den = torch.sqrt(F.conv1d(conv_input**2, self._sola_ones) + 1e-8)
                    scores = cor_nom[0, 0] / cor_den[0, 0]
                    sola_offset = (
                        int(torch.argmax(scores, dim=0).item()) if scores.numel() > 1 else 0
                    )

                    infer_wav = infer_wav[sola_offset:]
                    infer_wav[: self._out_sola_buffer_frame] *= self._fade_in_window
                    infer_wav[: self._out_sola_buffer_frame] += (
                        self._sola_buffer * self._fade_out_window
                    )
                    self._sola_buffer[:] = infer_wav[
                        self._out_block_frame : self._out_block_frame + self._out_sola_buffer_frame
                    ]
                    self._sola_is_silent = is_silent and (
                        self._out_block_frame >= self._out_sola_buffer_frame
                    )
                    emitted_tensor = infer_wav[: self._out_block_frame]
                    emitted_np = self._resample_outgoing(
                        emitted_tensor, self._config.output_sample_rate
                    )
                    if infer_t0 is not None:
                        self._record_infer_latency((time.perf_counter() - infer_t0) * 1000.0)
                    if self._pipeline.has_reference_audio and emitted_np.size > 0:
                        emitted_np = self._vocal_chain.process(emitted_np)
                    else:
                        emitted_np = soft_limit_audio(emitted_np)

        self._out_seq += 1
        return AudioChunkOut(
            samples=np.clip(emitted_np, -1.0, 1.0).astype(np.float32, copy=False),
            sample_rate=self._config.output_sample_rate,
            seq=self._out_seq,
            pts_us=out_pts_us,
            flags=flags,
        )

    def _record_infer_latency(self, infer_ms: float) -> None:
        self._infer_count += 1
        self._infer_ms_sum += infer_ms
        if infer_ms > self._infer_ms_max:
            self._infer_ms_max = infer_ms
        if not self._infer_logged_first or self._infer_count >= 15:
            self._infer_logged_first = True
            avg_ms = self._infer_ms_sum / float(self._infer_count)
            max_ms = self._infer_ms_max
            budget_ms = self._config.block_time_s * 1000.0
            log_fn = logger.warning if max_ms > budget_ms else logger.info
            log_fn(
                "Voice block latency: avg=%.1fms max=%.1fms budget=%.0fms "
                "(steps=%d, prompt_max=%.1fs)",
                avg_ms,
                max_ms,
                budget_ms,
                self._config.diffusion_steps,
                VOICE_MAX_PROMPT_LENGTH_S,
            )
            self._infer_count = 0
            self._infer_ms_sum = 0.0
            self._infer_ms_max = 0.0

    def update_config(self, config: AudioSessionConfig) -> None:
        reinit = (
            abs(config.block_time_s - self._config.block_time_s) > 1e-4
            or config.output_sample_rate != self._config.output_sample_rate
        )
        self._config = config
        self._vad.update_threshold(config.vad_threshold)
        if reinit:
            self._init_buffers()

    def update_reference_audio(self, audio_f32: np.ndarray, sample_rate: int) -> None:
        self._pipeline.set_reference_audio(audio_f32, sample_rate)

    def close(self) -> None:
        self._pending_in = np.zeros(0, dtype=np.float32)
        self._vad_fed_samples = 0
        self._vad.reset()
        if self._vocal_chain is not None:
            self._vocal_chain.reset()
