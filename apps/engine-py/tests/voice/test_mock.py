"""Unit and integration tests for lightweight `SimulatedVoicePipeline` (`ENGINE_BACKEND=mock`)."""

from __future__ import annotations

import numpy as np
from _voice_helpers import build_voice_test_settings
from fastapi.testclient import TestClient
from metamorph_engine.config import EngineSettings
from metamorph_engine.main import create_app
from metamorph_engine.server.protocol import AudioCodec, FrameFlags
from metamorph_engine.voice.base import AudioChunkIn, AudioSessionConfig
from metamorph_engine.voice.dsp import decode_pcm_bytes
from metamorph_engine.voice.mock import SimulatedVoicePipeline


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
        assert body["enabled_modalities"] == ["voice"]


def test_simulated_voice_converts_speech_and_passthrough() -> None:
    settings = EngineSettings(
        backend="mock",
        voice_sample_rate=22050,
        voice_vad_threshold_db=-45.0,
        warmup_on_startup=True,
    )
    pipe = SimulatedVoicePipeline(settings, simulate_latency=False)
    pipe.warmup()
    assert pipe.has_reference_audio is False

    ref = _sine(320.0, 1.0, sr=22050, amp=0.5)
    pipe.set_reference_audio(ref, 22050)
    assert pipe.has_reference_audio is True

    cfg = AudioSessionConfig(
        input_sample_rate=22050,
        output_sample_rate=22050,
        vad_threshold_db=-45.0,
    )
    sess = pipe.create_session(cfg)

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
    assert out.pts_us == 1_000_000
    assert out.codec == AudioCodec.PCM_F32LE
    decoded = decode_pcm_bytes(out.payload, AudioCodec.PCM_F32LE)
    assert decoded.size == speech.size
    assert float(np.max(np.abs(decoded))) > 0.05

    sess.update_config(
        AudioSessionConfig(
            input_sample_rate=22050,
            output_sample_rate=22050,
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
    settings = EngineSettings(backend="mock", voice_sample_rate=22050, warmup_on_startup=False)
    pipe = SimulatedVoicePipeline(settings, simulate_latency=False)
    pipe.warmup()
    pipe.set_reference_audio(_sine(300.0, 1.0, sr=16000, amp=0.5), 16000)

    cfg = AudioSessionConfig(
        input_sample_rate=16000,
        output_sample_rate=48000,
        vad_threshold_db=-40.0,
    )
    sess = pipe.create_session(cfg)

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
    assert len(outs) == 1
    assert outs[0].flags & FrameFlags.SILENCE
    assert outs[0].sample_rate == 48000
    sess.close()
    pipe.close()
