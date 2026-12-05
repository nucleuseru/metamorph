"""Unit and integration tests for `SimulatedVoicePipeline` (`ENGINE_BACKEND=mock`)."""

from __future__ import annotations

import numpy as np
from _voice_helpers import build_voice_test_settings
from fastapi.testclient import TestClient
from metamorph_engine_voice.config import VoiceEngineSettings
from metamorph_engine_voice.main import create_app
from metamorph_engine_voice.pipelines.base import (
    AudioChunkIn,
    AudioSessionConfig,
    decode_pcm_bytes,
)
from metamorph_engine_voice.pipelines.mock_voice import SimulatedVoicePipeline
from metamorph_shared.protocol import AudioCodec, FrameFlags


def _sine(freq_hz: float, duration_s: float, sr: int = 22050, amp: float = 0.4) -> np.ndarray:
    t = np.arange(int(sr * duration_s), dtype=np.float32) / float(sr)
    return (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def test_simulated_voice_backend_auto_wires_and_reports_mock_health() -> None:
    settings = build_voice_test_settings(backend="mock", warmup_on_startup=False)
    app = create_app(settings)
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["backend"] == "mock"
        assert body["modality"] == "voice"
        assert isinstance(app.state.session_manager.voice_pipeline, SimulatedVoicePipeline)


def test_simulated_voice_warmup_clears_dummy_ref_and_converts_speech() -> None:
    settings = VoiceEngineSettings(
        backend="mock",
        voice_sample_rate=22050,
        voice_block_time_s=0.32,
        voice_crossfade_s=0.08,
        voice_extra_context_right_s=0.12,
        voice_vad_backend="rms",
        voice_vad_threshold_db=-45.0,
        warmup_on_startup=True,
    )
    pipe = SimulatedVoicePipeline(settings, simulate_latency=False)
    pipe.warmup()
    assert pipe.has_reference_audio is False

    # Stage a bright reference speaker waveform (higher harmonics)
    ref = _sine(320.0, 1.0, sr=22050, amp=0.5) + _sine(960.0, 1.0, sr=22050, amp=0.3)
    pipe.set_reference_audio(ref, 22050)
    assert pipe.has_reference_audio is True

    cfg = AudioSessionConfig(
        input_sample_rate=22050,
        output_sample_rate=22050,
        diffusion_steps=20,
        cfg_rate=0.7,
        block_time_s=0.32,
        vad_threshold_db=-45.0,
    )
    sess = pipe.create_session(cfg)

    # Push speech block and verify lookahead PTS + SPEECH_ACTIVE flag + non-silent output
    speech = _sine(180.0, 0.32, sr=22050, amp=0.4)
    outs = sess.push_audio(
        AudioChunkIn(
            samples=speech,
            sample_rate=22050,
            codec=AudioCodec.PCM_F32LE,
            seq=1,
            pts_us=1_000_000,
        )
    )
    assert len(outs) == 1
    out = outs[0]
    assert out.flags & FrameFlags.SPEECH_ACTIVE
    assert out.pts_us < 1_000_000  # Compensated by right context + SOLA buffer + SOLA search
    assert out.codec == AudioCodec.PCM_F32LE
    decoded = decode_pcm_bytes(out.payload, AudioCodec.PCM_F32LE)
    assert decoded.size == speech.size
    assert float(np.max(np.abs(decoded))) > 0.05

    # Passthrough mode sets PASSTHROUGH flag
    sess.update_config(
        AudioSessionConfig(
            input_sample_rate=22050,
            output_sample_rate=22050,
            block_time_s=0.20,
            passthrough=True,
        )
    )
    pt_outs = sess.push_audio(
        AudioChunkIn(
            samples=_sine(180.0, 0.20, sr=22050, amp=0.4),
            sample_rate=22050,
            codec=AudioCodec.PCM_F32LE,
            seq=2,
            pts_us=2_000_000,
        )
    )
    assert len(pt_outs) == 1
    assert pt_outs[0].flags & FrameFlags.PASSTHROUGH

    sess.close()
    pipe.close()


def test_simulated_voice_vad_silence_and_resampling() -> None:
    settings = VoiceEngineSettings(
        backend="mock",
        voice_sample_rate=22050,
        voice_block_time_s=0.16,
        voice_vad_backend="rms",
        voice_vad_hangover_s=0.0,
        warmup_on_startup=False,
    )
    pipe = SimulatedVoicePipeline(settings, simulate_latency=False)
    pipe.warmup()
    pipe.set_reference_audio(_sine(300.0, 1.0, sr=16000, amp=0.5), 16000)

    cfg = AudioSessionConfig(
        input_sample_rate=16000,
        output_sample_rate=48000,
        block_time_s=0.16,
        vad_threshold_db=-40.0,
    )
    sess = pipe.create_session(cfg)

    # Send 0.32s of silence at 16kHz -> should emit SILENCE frames resampled to 48kHz
    silence = np.zeros(int(16000 * 0.32), dtype=np.float32)
    outs = sess.push_audio(
        AudioChunkIn(
            samples=silence,
            sample_rate=16000,
            codec=AudioCodec.PCM_F32LE,
            seq=1,
            pts_us=500_000,
        )
    )
    assert len(outs) >= 1
    assert all(o.flags & FrameFlags.SILENCE for o in outs)
    assert all(o.sample_rate == 48000 for o in outs)
    sess.close()
    pipe.close()


def test_simulated_voice_latency_scales_with_settings() -> None:
    fast = SimulatedVoicePipeline(
        VoiceEngineSettings(
            backend="mock",
            voice_use_cuda_graphs=True,
            voice_dtype="float16",
            voice_extra_dit_context_left_s=1.0,
        ),
        simulate_latency=False,
    )
    slow = SimulatedVoicePipeline(
        VoiceEngineSettings(
            backend="mock",
            voice_use_cuda_graphs=False,
            voice_dtype="float32",
            voice_extra_dit_context_left_s=3.0,
        ),
        simulate_latency=False,
    )
    lat_fast_10 = fast.estimate_infer_latency_ms(diffusion_steps=10, cfg_rate=0.7)
    lat_fast_20 = fast.estimate_infer_latency_ms(diffusion_steps=20, cfg_rate=0.7)
    lat_no_cfg = fast.estimate_infer_latency_ms(diffusion_steps=20, cfg_rate=0.0)
    lat_slow_20 = slow.estimate_infer_latency_ms(diffusion_steps=20, cfg_rate=0.7)

    assert lat_fast_20 > lat_fast_10
    assert lat_fast_20 > lat_no_cfg
    assert lat_slow_20 > lat_fast_20
