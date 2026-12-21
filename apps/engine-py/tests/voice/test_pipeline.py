"""Functional DSP and mel-filterbank tests for the voice pipeline."""

from __future__ import annotations

import importlib.util
import sys

import numpy as np
import pytest
from metamorph_engine.voice.dsp import (
    prepare_reference_audio,
    soft_limit_audio,
)
from metamorph_engine.voice.seedvc import _ensure_dac_importable, _ensure_librosa_importable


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

    from metamorph_engine.voice.enhancer import ensure_lavasr_importable

    for name in ("soundfile", "encodec"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    ensure_lavasr_importable()
    assert importlib.util.find_spec("soundfile") is not None
    assert importlib.util.find_spec("encodec") is not None
    assert hasattr(sys.modules["encodec"], "EncodecModel")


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

    from metamorph_engine.voice.accel import LavaSRGraphCache

    lavasr_calls: list[object] = []
    lavasr_cache = LavaSRGraphCache(
        fake_torch,
        cpu_device,
        lambda wav: (lavasr_calls.append(wav), "lavasr-out")[1],
        enabled=True,
    )
    assert lavasr_cache.run("wav16k") == "lavasr-out"
    assert lavasr_calls == ["wav16k"]

    xlsr_cache.clear()
    hift_cache.clear()
    cfm_cache.clear()
    lavasr_cache.clear()


def test_studio_vocal_chain_chunk_continuity_hpf_deesser_and_limiter() -> None:
    """Verify StudioVocalChain is phase-continuous across blocks and shapes spectrum/dynamics."""
    from metamorph_engine.voice.dsp import StudioVocalChain

    sr = 48000
    # 1) Chunk-boundary continuity: one 80 ms buffer == two 40 ms chunks
    n = sr * 80 // 1000  # 3840 samples (80 * 48, exact 1 ms subframe multiple)
    t = np.arange(n, dtype=np.float32) / float(sr)
    sig = (
        0.25 * np.sin(2.0 * np.pi * 250.0 * t)
        + 0.15 * np.sin(2.0 * np.pi * 3500.0 * t)
        + 0.12 * np.sin(2.0 * np.pi * 7350.0 * t)
    ).astype(np.float32)

    chain_full = StudioVocalChain(sample_rate=sr)
    full_out = chain_full.process(sig)

    chain_split = StudioVocalChain(sample_rate=sr)
    half = n // 2
    part1 = chain_split.process(sig[:half])
    part2 = chain_split.process(sig[half:])
    split_out = np.concatenate([part1, part2])

    assert full_out.dtype == np.float32
    np.testing.assert_allclose(split_out, full_out, atol=1e-5)

    # 2) 80 Hz HPF strongly attenuates 30 Hz sub-bass rumble relative to 350 Hz speech
    t_long = np.arange(sr // 4, dtype=np.float32) / float(sr)
    rumble = (0.3 * np.sin(2.0 * np.pi * 30.0 * t_long)).astype(np.float32)
    voice = (0.3 * np.sin(2.0 * np.pi * 350.0 * t_long)).astype(np.float32)
    rumble_out = StudioVocalChain(sample_rate=sr).process(rumble)
    voice_out = StudioVocalChain(sample_rate=sr).process(voice)
    # Measure steady-state tail (skip first 40 ms filter settle)
    skip = sr * 40 // 1000
    rumble_rms = float(np.sqrt(np.mean(rumble_out[skip:] ** 2)))
    voice_rms = float(np.sqrt(np.mean(voice_out[skip:] ** 2)))
    assert rumble_rms < voice_rms * 0.25

    # 3) Split-band de-esser attenuates loud 7.35 kHz sibilant burst vs compressor-only chain
    sib_burst = (0.35 * np.sin(2.0 * np.pi * 7350.0 * t_long)).astype(np.float32)
    with_deess = StudioVocalChain(sample_rate=sr).process(sib_burst)
    no_deess = StudioVocalChain(sample_rate=sr, deess_max_reduction_db=0.0).process(sib_burst)
    sib_rms_deess = float(np.sqrt(np.mean(with_deess[skip:] ** 2)))
    sib_rms_plain = float(np.sqrt(np.mean(no_deess[skip:] ** 2)))
    assert sib_rms_deess < sib_rms_plain * 0.8

    # 4) Hot peaks are bounded below ceiling and silence decay stays finite
    hot = (2.0 * np.sin(2.0 * np.pi * 1000.0 * t)).astype(np.float32)
    hot_chain = StudioVocalChain(sample_rate=sr)
    hot_out = hot_chain.process(hot)
    assert float(np.max(np.abs(hot_out))) <= 0.971
    hot_chain.decay_silence(0.4)
    post_silence = hot_chain.process(np.zeros(480, dtype=np.float32))
    assert np.all(np.isfinite(post_silence))
    hot_chain.reset()


def test_studio_vocal_chain_vectorized_gain_curves_match_scalar_reference() -> None:
    """Vectorized de-esser and compressor gain curves match scalar reference in float64."""
    import math

    from metamorph_engine.voice.dsp import StudioVocalChain

    sr = 48000
    rng = np.random.default_rng(1234)

    def _ref_deess(chain: StudioVocalChain, sib_band: np.ndarray) -> tuple[np.ndarray, float]:
        n = sib_band.shape[0]
        hop = chain._subframe_samples
        gain_curve = np.empty(n, dtype=np.float64)
        env = chain._deess_env
        prev_gain = chain._deess_gain_prev
        slope = 1.0 - 1.0 / chain._deess_ratio
        for start in range(0, n, hop):
            end = min(start + hop, n)
            block = sib_band[start:end]
            rms = math.sqrt(float(np.mean(block * block)) + 1e-12)
            coeff = chain._deess_att if rms > env else chain._deess_rel
            env = coeff * env + (1.0 - coeff) * rms
            level_db = 20.0 * math.log10(max(env, 1e-6))
            if level_db > chain._deess_threshold_db:
                cut_db = min(
                    chain._deess_max_reduction_db,
                    (level_db - chain._deess_threshold_db) * slope,
                )
                target_gain = 10.0 ** (-cut_db / 20.0)
            else:
                target_gain = 1.0
            k = end - start
            if k == 1 or abs(target_gain - prev_gain) < 1e-7:
                gain_curve[start:end] = target_gain
            else:
                gain_curve[start:end] = np.linspace(prev_gain, target_gain, k, endpoint=True)
            prev_gain = target_gain
        return gain_curve, env

    def _ref_comp(chain: StudioVocalChain, x: np.ndarray) -> tuple[np.ndarray, float]:
        n = x.shape[0]
        hop = chain._subframe_samples
        gain_curve = np.empty(n, dtype=np.float64)
        env = chain._comp_env
        prev_gain = chain._comp_gain_prev
        half_knee = chain._comp_knee_db * 0.5
        inv_ratio_m1 = (1.0 / chain._comp_ratio) - 1.0
        for start in range(0, n, hop):
            end = min(start + hop, n)
            block = x[start:end]
            rms = math.sqrt(float(np.mean(block * block)) + 1e-12)
            coeff = chain._comp_att if rms > env else chain._comp_rel
            env = coeff * env + (1.0 - coeff) * rms
            level_db = 20.0 * math.log10(max(env, 1e-6))
            over = level_db - chain._comp_threshold_db
            if over <= -half_knee:
                gr_db = 0.0
            elif over >= half_knee:
                gr_db = inv_ratio_m1 * over
            else:
                delta = over + half_knee
                gr_db = inv_ratio_m1 * (delta * delta) / (2.0 * chain._comp_knee_db)
            target_gain = 10.0 ** ((gr_db + chain._comp_makeup_db) / 20.0)
            k = end - start
            if k == 1 or abs(target_gain - prev_gain) < 1e-7:
                gain_curve[start:end] = target_gain
            else:
                gain_curve[start:end] = np.linspace(prev_gain, target_gain, k, endpoint=True)
            prev_gain = target_gain
        return gain_curve, env

    # Test exact-multiple (400ms), non-multiple (200ms + 17), single-sample tail (49), and tiny (1)
    for length in (19200, 9617, 49, 20, 1):
        sig = (rng.standard_normal(length) * 0.4).astype(np.float64)
        c_vec = StudioVocalChain(sample_rate=sr)
        c_ref = StudioVocalChain(sample_rate=sr)

        deess_ref, deess_env_ref = _ref_deess(c_ref, sig)
        deess_vec = c_vec._compute_deess_gain_curve(sig)
        np.testing.assert_allclose(deess_vec, deess_ref, atol=1e-12, rtol=1e-12)
        assert c_vec._deess_env == pytest.approx(deess_env_ref, abs=1e-12)

        comp_ref, comp_env_ref = _ref_comp(c_ref, sig)
        comp_vec = c_vec._compute_comp_gain_curve(sig)
        np.testing.assert_allclose(comp_vec, comp_ref, atol=1e-12, rtol=1e-12)
        assert c_vec._comp_env == pytest.approx(comp_env_ref, abs=1e-12)


def test_lavasr_enhancer_denoise_reference_and_upscale_handles_istft_tail_drop() -> None:
    """LavaSREnhancer pads to 512, handles short iSTFT outputs, and passes denoise/cutoff flags."""
    from types import SimpleNamespace
    from typing import Any

    from metamorph_engine.voice.enhancer import LAVASR_OUTPUT_SR, LavaSREnhancer

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = np.asarray(arr, dtype=np.float32)

        @property
        def shape(self) -> tuple[int, ...]:
            return self._arr.shape

        @property
        def ndim(self) -> int:
            return self._arr.ndim

        @property
        def dtype(self) -> str:
            return "float32"

        def float(self) -> _FakeTensor:
            return self

        def to(self, _device: object) -> _FakeTensor:
            return self

        def detach(self) -> _FakeTensor:
            return self

        def cpu(self) -> _FakeTensor:
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

        def reshape(self, *shape: int) -> _FakeTensor:
            return _FakeTensor(self._arr.reshape(*shape))

        def unsqueeze(self, dim: int) -> _FakeTensor:
            return _FakeTensor(np.expand_dims(self._arr, axis=dim))

        def squeeze(self) -> _FakeTensor:
            return _FakeTensor(np.squeeze(self._arr))

        def __getitem__(self, idx: Any) -> _FakeTensor:
            return _FakeTensor(self._arr[idx])

    fake_torch = SimpleNamespace(
        float32="float32",
        cuda=None,
        inference_mode=lambda: __import__("contextlib").nullcontext(),
        from_numpy=lambda arr: _FakeTensor(arr),
    )
    fake_f = SimpleNamespace(
        pad=lambda t, pad: _FakeTensor(
            np.pad(t.numpy(), [(0, 0)] * (t.ndim - 1) + [(pad[0], pad[1])])
        )
    )

    calls: list[dict[str, Any]] = []

    class _FakeLavaEnhance2:
        def enhance(
            self,
            wav: _FakeTensor,
            *,
            denoise: bool = False,
            batch: bool = False,
            cutoff: int | None = None,
        ) -> _FakeTensor:
            calls.append(
                {
                    "len": int(wav.shape[-1]),
                    "denoise": denoise,
                    "batch": batch,
                    "cutoff": cutoff,
                }
            )
            # Simulate 3x upsampling with upstream iSTFT dropping 200 trailing samples
            up_len = int(wav.shape[-1]) * 3 - 200
            return _FakeTensor(np.full((1, up_len), 0.25, dtype=np.float32))

    enhancer = LavaSREnhancer(
        model=_FakeLavaEnhance2(),
        torch_mod=fake_torch,
        torchaudio_mod=None,
        torch_f=fake_f,
        device=SimpleNamespace(type="cpu"),
        input_sr=22050,
        enable_cuda_graph=False,
    )

    # 1) One-shot reference denoising uses denoise=True and returns exact 48 kHz length
    ref_in = np.full(22050, 0.2, dtype=np.float32)  # 1.0 s @ 22.05 kHz
    cleaned, cleaned_sr = enhancer.denoise_reference(ref_in, 22050)
    assert cleaned_sr == LAVASR_OUTPUT_SR
    assert cleaned.shape[0] == 48000
    assert calls[0]["denoise"] is True
    assert calls[0]["cutoff"] == 8000
    assert int(calls[0]["len"]) % 512 == 0

    # 2) Live BWE uses denoise=False and aligns exact 48 kHz output even when iSTFT drops samples
    block_22k = _FakeTensor(np.full(11025, 0.3, dtype=np.float32))  # 0.5 s @ 22.05 kHz
    up_48k = enhancer.upscale_tensor(block_22k, input_sr=22050)
    assert up_48k.shape == (24000,)
    assert calls[1]["denoise"] is False
    assert calls[1]["cutoff"] == 8000
    assert int(calls[1]["len"]) % 512 == 0


def test_prepare_voice_models_bakes_lavasr_snapshot(tmp_path, monkeypatch) -> None:
    """prepare_voice_models downloads pruned LavaSR v2 enhancer_v2 + denoiser weights."""
    import importlib.util
    from pathlib import Path
    from types import SimpleNamespace

    script_path = Path(__file__).resolve().parents[2] / "scripts" / "prepare_voice_models.py"
    spec = importlib.util.spec_from_file_location("prepare_voice_models_test", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    snapshot_calls: list[dict[str, object]] = []

    def _fake_download(**kwargs: object) -> str:
        dest = Path(str(kwargs["local_dir"])) / str(kwargs["filename"])
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"stub")
        return str(dest)

    def _fake_snapshot(**kwargs: object) -> str:
        snapshot_calls.append(kwargs)
        local_dir = Path(str(kwargs["local_dir"]))
        local_dir.mkdir(parents=True, exist_ok=True)
        if kwargs["repo_id"] == "YatharthS/LavaSR":
            (local_dir / "enhancer_v2").mkdir(exist_ok=True)
            (local_dir / "denoiser").mkdir(exist_ok=True)
        return str(local_dir)

    monkeypatch.setattr(
        mod.importlib,
        "import_module",
        lambda name: (
            SimpleNamespace(
                hf_hub_download=_fake_download,
                snapshot_download=_fake_snapshot,
            )
            if name == "huggingface_hub"
            else importlib.import_module(name)
        ),
    )
    monkeypatch.setattr(mod, "prune_xlsr", lambda *_a, **_kw: None)
    monkeypatch.setattr(mod, "optimize_dit_checkpoint", lambda *_a, **_kw: None)

    mod.prepare_voice_models(tmp_path)
    lavasr_calls = [c for c in snapshot_calls if c.get("repo_id") == "YatharthS/LavaSR"]
    assert len(lavasr_calls) == 1
    assert lavasr_calls[0]["allow_patterns"] == ["config.json", "denoiser/*", "enhancer_v2/*"]
    assert (tmp_path / "lavasr" / "enhancer_v2").is_dir()
    assert (tmp_path / "lavasr" / "denoiser").is_dir()
