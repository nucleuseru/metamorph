"""Functional DSP and mel-filterbank tests for the voice pipeline."""

from __future__ import annotations

import importlib.util
import sys

import numpy as np
import pytest
from metamorph_engine.server.protocol import AudioCodec, ProtocolError
from metamorph_engine.voice.dsp import (
    decode_pcm_bytes,
    encode_pcm_bytes,
    prepare_reference_audio,
    soft_limit_audio,
)
from metamorph_engine.voice.seedvc import _ensure_dac_importable, _ensure_librosa_importable


def test_decode_and_encode_pcm_roundtrip_and_sanitization() -> None:
    raw = np.array([-2.0, -0.5, 0.0, 0.5, 2.0], dtype=np.float32)

    s16_bytes = encode_pcm_bytes(raw, AudioCodec.PCM_S16LE)
    decoded_s16 = decode_pcm_bytes(s16_bytes, AudioCodec.PCM_S16LE)
    np.testing.assert_allclose(decoded_s16, np.array([-1.0, -0.5, 0.0, 0.5, 1.0]), atol=1e-4)

    f32_bytes = encode_pcm_bytes(raw, AudioCodec.PCM_F32LE)
    decoded_f32 = decode_pcm_bytes(f32_bytes, AudioCodec.PCM_F32LE)
    np.testing.assert_allclose(decoded_f32, np.array([-1.0, -0.5, 0.0, 0.5, 1.0]), atol=1e-6)

    dirty_f32 = np.array([np.nan, np.inf, -np.inf, 0.25], dtype="<f4").tobytes()
    sanitized = decode_pcm_bytes(dirty_f32, AudioCodec.PCM_F32LE)
    np.testing.assert_allclose(sanitized, np.array([0.0, 1.0, -1.0, 0.25], dtype=np.float32))

    with pytest.raises(ProtocolError, match="PCM_F32LE"):
        decode_pcm_bytes(b"\x00\x01\x02", AudioCodec.PCM_F32LE)
    with pytest.raises(ProtocolError, match="PCM_S16LE"):
        decode_pcm_bytes(b"\x00", AudioCodec.PCM_S16LE)


def test_soft_limit_audio_transparent_below_threshold_and_bounds_peaks() -> None:
    """Verify soft_limit_audio preserves normal speech levels and smoothly caps hot peaks."""
    quiet = np.array([-0.85, -0.2, 0.0, 0.4, 0.9], dtype=np.float32)
    np.testing.assert_allclose(soft_limit_audio(quiet), quiet, atol=1e-7)

    hot = np.array([-2.5, -1.2, -0.5, 0.0, 0.5, 1.2, 2.5], dtype=np.float32)
    limited = soft_limit_audio(hot, threshold=0.9, ceiling=0.98)
    assert limited.dtype == np.float32
    np.testing.assert_allclose(limited[2:5], hot[2:5], atol=1e-7)
    assert float(np.max(np.abs(limited))) < 0.98
    assert float(limited[0]) < float(limited[1]) < -0.9
    assert 0.9 < float(limited[5]) < float(limited[6]) < 0.98


def test_prepare_reference_audio_trims_silence_removes_dc_and_normalizes() -> None:
    """Reference conditioning trims dead edges, caps length, removes DC, and normalizes."""
    sr = 22050
    lead_silence = np.zeros(sr * 2, dtype=np.float32)
    t = np.arange(sr * 2, dtype=np.float32) / float(sr)
    speech = (0.05 * np.sin(2.0 * np.pi * 220.0 * t) + 0.05).astype(np.float32)
    trail_silence = np.zeros(sr * 2, dtype=np.float32)
    raw = np.concatenate([lead_silence, speech, trail_silence])

    cleaned = prepare_reference_audio(raw, sr, max_duration_s=3.0)
    assert 1.9 * sr <= cleaned.shape[0] <= 2.2 * sr
    assert abs(float(np.mean(cleaned))) < 0.02
    assert 0.85 <= float(np.max(np.abs(cleaned))) <= 0.91

    # Capping max_duration_s truncates long continuous speech cleanly
    long_speech = 0.2 * np.sin(2.0 * np.pi * 220.0 * np.arange(sr * 6, dtype=np.float32) / sr)
    truncated = prepare_reference_audio(long_speech, sr, max_duration_s=2.0)
    assert truncated.shape[0] == sr * 2

    # All-silence input must not divide by zero or explode with NaNs
    silent = np.zeros(sr, dtype=np.float32)
    out_silent = prepare_reference_audio(silent, sr, max_duration_s=2.0)
    assert np.all(np.isfinite(out_silent))
    assert float(np.max(np.abs(out_silent))) == 0.0


def test_seedvc_librosa_mel_shim_produces_slaney_filterbank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify pure-NumPy librosa.filters.mel shim produces valid Slaney filterbanks."""
    for name in ("librosa", "librosa.filters"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)

    _ensure_librosa_importable()
    librosa_filters = sys.modules["librosa.filters"]

    mel_8k = librosa_filters.mel(sr=22050, n_fft=1024, n_mels=80, fmin=0, fmax=8000)
    assert mel_8k.shape == (80, 513)
    assert mel_8k.dtype == np.float32
    assert np.all(mel_8k >= 0.0)
    assert np.all(mel_8k.sum(axis=1) > 0.0)
    # Bins strictly above fmax=8000 Hz (bin index > 8000 / (22050 / 1024) ~= 371.5) must be zero
    assert np.all(mel_8k[:, 380:] == 0.0)

    mel_nyq = librosa_filters.mel(sr=22050, n_fft=1024, n_mels=80, fmin=0, fmax=None)
    assert mel_nyq.shape == (80, 513)
    assert mel_nyq.dtype == np.float32
    assert np.all(mel_nyq.sum(axis=1) > 0.0)


def test_seedvc_librosa_mel_shim_overrides_installed_librosa(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify shim is installed even when `librosa` is discoverable on sys.path."""
    for name in ("librosa", "librosa.filters"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr("importlib.util.find_spec", lambda name: object())

    _ensure_librosa_importable()
    librosa_filters = sys.modules["librosa.filters"]
    mel = librosa_filters.mel(sr=22050, n_fft=1024, n_mels=80, fmin=0, fmax=8000)
    assert mel.shape == (80, 513)
    assert mel.dtype == np.float32


def test_seedvc_shims_set_valid_module_specs_for_find_spec(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify shimmed librosa/dac modules have valid __spec__ so diffusers find_spec works."""
    for name in ("librosa", "librosa.filters", "dac", "dac.nn", "dac.nn.quantize"):
        monkeypatch.delitem(sys.modules, name, raising=False)

    _ensure_librosa_importable()
    assert importlib.util.find_spec("librosa") is not None
    assert importlib.util.find_spec("librosa.filters") is not None
    assert importlib.util.find_spec("librosa.nonexistent") is None

    _ensure_dac_importable()
    assert importlib.util.find_spec("dac") is not None
    assert importlib.util.find_spec("dac.nn") is not None
    assert importlib.util.find_spec("dac.nn.quantize") is not None
    assert importlib.util.find_spec("dac.nonexistent") is None


def test_voice_cuda_graph_caches_fallback_to_eager_on_cpu() -> None:
    """XlsrGraphCache, CfmGraphCache, HiftGraphCache, and patch_hift_generator handle CPU/mocks."""
    from types import SimpleNamespace

    from metamorph_engine.voice.accel import (
        CfmGraphCache,
        HiftGraphCache,
        XlsrGraphCache,
        patch_hift_generator,
    )

    cpu_device = SimpleNamespace(type="cpu")
    fake_torch = SimpleNamespace(cuda=None)

    assert patch_hift_generator(SimpleNamespace(), fake_torch, cpu_device) is False

    xlsr_calls: list[object] = []
    xlsr_cache = XlsrGraphCache(
        fake_torch,
        cpu_device,
        lambda wav: (xlsr_calls.append(wav), "xlsr-out")[1],
        enabled=True,
    )
    assert xlsr_cache.run("wave") == "xlsr-out"
    assert xlsr_calls == ["wave"]

    hift_cache = HiftGraphCache(
        fake_torch,
        cpu_device,
        lambda mel: SimpleNamespace(squeeze=lambda: f"wave-{mel}"),
        enabled=True,
    )
    assert hift_cache.run("mel") == "wave-mel"

    cfm_cache = CfmGraphCache(
        fake_torch,
        SimpleNamespace(),
        cpu_device,
        "float32",
        SimpleNamespace(),
        enabled=True,
    )
    assert cfm_cache._cuda_graph_supported() is False
    xlsr_cache.clear()
    hift_cache.clear()
    cfm_cache.clear()
