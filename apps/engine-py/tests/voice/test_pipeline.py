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


def test_light_vocal_polish_chunk_continuity_hpf_transparency_and_limiter() -> None:
    """Verify LightVocalPolish is phase-continuous, transparent in midrange, and caps hot peaks."""
    from metamorph_engine.voice.dsp import LightVocalPolish

    sr = 48000
    n = sr * 80 // 1000
    t = np.arange(n, dtype=np.float32) / float(sr)
    sig = (0.25 * np.sin(2.0 * np.pi * 250.0 * t) + 0.15 * np.sin(2.0 * np.pi * 4000.0 * t)).astype(
        np.float32
    )

    full_out = LightVocalPolish(sample_rate=sr).process(sig)
    split_chain = LightVocalPolish(sample_rate=sr)
    half = n // 2
    split_out = np.concatenate([split_chain.process(sig[:half]), split_chain.process(sig[half:])])
    assert full_out.dtype == np.float32
    np.testing.assert_allclose(split_out, full_out, atol=1e-5)

    # 80 Hz HPF strongly cuts 30 Hz rumble while preserving 350 Hz and 4 kHz levels without EQ lift
    t_long = np.arange(sr // 4, dtype=np.float32) / float(sr)
    skip = sr * 40 // 1000
    rumble = (0.3 * np.sin(2.0 * np.pi * 30.0 * t_long)).astype(np.float32)
    mid = (0.3 * np.sin(2.0 * np.pi * 350.0 * t_long)).astype(np.float32)
    pres = (0.3 * np.sin(2.0 * np.pi * 4000.0 * t_long)).astype(np.float32)

    rumble_out = LightVocalPolish(sample_rate=sr).process(rumble)
    mid_out = LightVocalPolish(sample_rate=sr).process(mid)
    pres_out = LightVocalPolish(sample_rate=sr).process(pres)
    rumble_rms = float(np.sqrt(np.mean(rumble_out[skip:] ** 2)))
    mid_rms = float(np.sqrt(np.mean(mid_out[skip:] ** 2)))
    pres_rms = float(np.sqrt(np.mean(pres_out[skip:] ** 2)))
    in_rms = float(np.sqrt(np.mean(pres[skip:] ** 2)))

    assert rumble_rms < mid_rms * 0.25
    assert pres_rms == pytest.approx(in_rms, rel=0.02)

    # Hot peaks above 0.92 are transparently capped below 0.98
    hot = (2.0 * np.sin(2.0 * np.pi * 1000.0 * t)).astype(np.float32)
    chain = LightVocalPolish(sample_rate=sr)
    hot_out = chain.process(hot)
    assert float(np.max(np.abs(hot_out))) <= 0.981
    chain.decay_silence(0.2)
    post_silence = chain.process(np.zeros(480, dtype=np.float32))
    assert np.all(np.isfinite(post_silence))
    chain.reset()


def test_lavasr_enhancer_direct_48k_bwe_configures_fast_lr_merge_and_handles_tail_drop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real LavaEnhance2 path replaces 4 kHz FastLRMerge with 8 kHz and runs direct 48 kHz BWE."""
    import types
    from types import SimpleNamespace
    from typing import Any

    from metamorph_engine.voice.enhancer import (
        LAVASR_48K_PAD_MULTIPLE,
        LAVASR_OUTPUT_SR,
        LAVASR_TRANSITION_BINS,
        LavaSREnhancer,
    )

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

    class _FakeFastLRMerge:
        def __init__(
            self,
            sample_rate: int = 48000,
            cutoff: int = 4000,
            transition_bins: int = 256,
            device: str = "cpu",
        ) -> None:
            self.sample_rate = sample_rate
            self.cutoff = cutoff
            self.transition_bins = transition_bins
            self.device = device
            self.mask_cache: dict[object, object] = {}

    lr_mod: Any = types.ModuleType("LavaSR.enhancer.linkwitz_merge")
    lr_mod.FastLRMerge = _FakeFastLRMerge
    monkeypatch.setitem(sys.modules, "LavaSR.enhancer.linkwitz_merge", lr_mod)

    bwe_calls: list[int] = []
    enhance_calls: list[dict[str, Any]] = []

    class _FakeLavaBWE:
        def __init__(self) -> None:
            self.device = "cpu"
            # Simulates upstream LavaBWE bug defaulting to 4 kHz cutoff
            self.lr_refiner = _FakeFastLRMerge(cutoff=4000, transition_bins=256, device="cpu")

        def infer(self, wav_48k: _FakeTensor) -> _FakeTensor:
            bwe_calls.append(int(wav_48k.shape[-1]))
            # Simulate iSTFT tail drop of 200 samples
            return _FakeTensor(np.full((1, int(wav_48k.shape[-1]) - 200), 0.25, dtype=np.float32))

    class _FakeRealLavaEnhance2:
        def __init__(self) -> None:
            self.bwe_model = _FakeLavaBWE()

        def enhance(
            self,
            wav: _FakeTensor,
            enhance: bool = True,
            denoise: bool = True,
            batch: bool = False,
        ) -> _FakeTensor:
            enhance_calls.append(
                {
                    "len": int(wav.shape[-1]),
                    "enhance": enhance,
                    "denoise": denoise,
                    "batch": batch,
                }
            )
            return _FakeTensor(np.full((1, int(wav.shape[-1]) * 3), 0.2, dtype=np.float32))

    model = _FakeRealLavaEnhance2()
    enhancer = LavaSREnhancer(
        model=model,
        torch_mod=fake_torch,
        torchaudio_mod=None,
        torch_f=fake_f,
        device=SimpleNamespace(type="cpu"),
        input_sr=22050,
        cutoff_hz=8000,
        enable_cuda_graph=False,
    )

    # 1) FastLRMerge was explicitly rebuilt with 8 kHz cutoff and 512 transition bins
    assert enhancer.uses_direct_bwe is True
    assert enhancer.cutoff_hz == 8000
    assert model.bwe_model.lr_refiner.cutoff == 8000
    assert model.bwe_model.lr_refiner.transition_bins == LAVASR_TRANSITION_BINS
    assert model.bwe_model.lr_refiner.sample_rate == LAVASR_OUTPUT_SR

    # 2) Live BWE resamples directly to 48 kHz, pads to 1536, calls bwe_model.infer (not enhance)
    block_22k = _FakeTensor(np.full(11025, 0.3, dtype=np.float32))  # 0.5 s @ 22.05 kHz
    up_48k = enhancer.upscale_tensor(block_22k, input_sr=22050)
    assert up_48k.shape == (24000,)
    assert len(bwe_calls) == 1
    assert bwe_calls[0] >= 24000
    assert bwe_calls[0] % LAVASR_48K_PAD_MULTIPLE == 0
    assert enhance_calls == []

    # 3) Opt-in reference denoising uses UL-UNAS only (denoise=True, enhance=False)
    ref_in = np.full(22050, 0.2, dtype=np.float32)
    cleaned, cleaned_sr = enhancer.denoise_reference(ref_in, 22050)
    assert cleaned_sr == LAVASR_OUTPUT_SR
    assert cleaned.shape == (48000,)
    assert len(enhance_calls) == 1
    assert enhance_calls[0]["denoise"] is True
    assert enhance_calls[0]["enhance"] is False


def test_seedvc_defaults_use_light_vocal_polish_and_skip_reference_denoising() -> None:
    """P2d defaults: LightVocalPolish, 8 kHz LavaSR cutoff, and no unconditional ref denoising."""
    from types import SimpleNamespace
    from typing import Any

    from metamorph_engine.config import EngineSettings
    from metamorph_engine.voice import seedvc
    from metamorph_engine.voice.dsp import LightVocalPolish, StudioVocalChain

    settings = EngineSettings(backend="mock")
    assert settings.voice_enhance is True
    assert settings.voice_lavasr_cutoff_hz == 8000
    assert settings.voice_denoise_reference is False
    assert settings.voice_dsp_enabled is True
    assert settings.voice_dsp_mode == "light"

    # Session DSP selection follows voice_dsp_enabled and voice_dsp_mode
    sess: Any = object.__new__(seedvc.SeedVCVoiceSession)
    sess._pipeline = SimpleNamespace(settings=settings)
    assert isinstance(sess._build_vocal_chain(48000), LightVocalPolish)

    sess._pipeline = SimpleNamespace(
        settings=EngineSettings(backend="mock", voice_dsp_mode="studio")
    )
    assert isinstance(sess._build_vocal_chain(48000), StudioVocalChain)

    sess._pipeline = SimpleNamespace(
        settings=EngineSettings(backend="mock", voice_dsp_enabled=False)
    )
    assert sess._build_vocal_chain(48000) is None

    # set_reference_audio skips enhancer.denoise_reference by default, invokes it only when opted in
    denoise_calls: list[int] = []

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = np.asarray(arr, dtype=np.float32)

        def to(self, _device: object) -> _FakeTensor:
            return self

        def unsqueeze(self, dim: int) -> _FakeTensor:
            return _FakeTensor(np.expand_dims(self._arr, axis=dim))

        def mean(self, dim: int = 0, keepdim: bool = False) -> _FakeTensor:
            return _FakeTensor(np.mean(self._arr, axis=dim, keepdims=keepdim))

        def __sub__(self, other: _FakeTensor) -> _FakeTensor:
            return _FakeTensor(self._arr - other._arr)

        def __getitem__(self, idx: Any) -> _FakeTensor:
            return _FakeTensor(self._arr[idx])

        def size(self, dim: int) -> int:
            return int(self._arr.shape[dim])

        @property
        def device(self) -> str:
            return "cpu"

    class _FakeEnhancer:
        def denoise_reference(
            self, audio: np.ndarray, sr: int, *, stream: Any = None
        ) -> tuple[np.ndarray, int]:
            del stream
            denoise_calls.append(sr)
            return audio, sr

    fake_torch = SimpleNamespace(
        no_grad=lambda: __import__("contextlib").nullcontext(),
        from_numpy=lambda arr: _FakeTensor(arr),
        LongTensor=lambda vals: _FakeTensor(np.asarray(vals, dtype=np.float32)),
    )
    fake_torchaudio = SimpleNamespace(
        functional=SimpleNamespace(resample=lambda t, _src, _dst: t),
        compliance=SimpleNamespace(
            kaldi=SimpleNamespace(fbank=lambda t, **_kw: _FakeTensor(np.ones((10, 80))))
        ),
    )

    def _make_pipe(denoise_ref: bool) -> seedvc.SeedVCVoicePipeline:
        pipe = seedvc.SeedVCVoicePipeline(
            EngineSettings(backend="mock", voice_denoise_reference=denoise_ref)
        )
        pipe_any: Any = pipe
        pipe_any._loaded = SimpleNamespace(
            torch=fake_torch,
            torchaudio=fake_torchaudio,
            sr=22050,
            device="cpu",
            enhancer=_FakeEnhancer(),
            semantic_fn=lambda t: t,
            campplus_model=lambda t: t,
            to_mel=lambda _t: _FakeTensor(np.ones((1, 80, 16))),
            model=SimpleNamespace(length_regulator=lambda s, **_kw: (s,)),
        )
        return pipe

    ref = np.sin(2.0 * np.pi * 220.0 * np.arange(22050, dtype=np.float32) / 22050.0).astype(
        np.float32
    )
    pipe_default = _make_pipe(denoise_ref=False)
    pipe_default.set_reference_audio(ref, 22050)
    assert denoise_calls == []
    assert pipe_default.has_reference_audio is True

    pipe_opt_in = _make_pipe(denoise_ref=True)
    pipe_opt_in.set_reference_audio(ref, 22050)
    assert denoise_calls == [22050]
    assert pipe_opt_in.has_reference_audio is True


def test_cuda_graph_capture_replays_once_so_first_call_returns_computed_output() -> None:
    """Capture-miss calls must replay the captured graph so uninitialized output is not emitted."""
    import contextlib
    from types import SimpleNamespace

    from metamorph_engine.voice.accel import XlsrGraphCache

    class _FakeBuf:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = np.asarray(arr, dtype=np.float32).copy()

        @property
        def shape(self) -> tuple[int, ...]:
            return self.arr.shape

        @property
        def dtype(self) -> str:
            return "float32"

        def copy_(self, other: _FakeBuf) -> _FakeBuf:
            self.arr[...] = other.arr
            return self

        def clone(self) -> _FakeBuf:
            return _FakeBuf(self.arr)

    capturing = {"active": False}
    replay_count = 0
    captured_target: list[tuple[_FakeBuf, _FakeBuf]] = []

    class _FakeCUDAGraph:
        def replay(self) -> None:
            nonlocal replay_count
            replay_count += 1
            for src, dst in captured_target:
                dst.arr[...] = src.arr * 2.0

    @contextlib.contextmanager
    def _fake_graph_ctx(_graph: _FakeCUDAGraph, **_kwargs: object):
        capturing["active"] = True
        try:
            yield
        finally:
            capturing["active"] = False

    fake_cuda = SimpleNamespace(
        CUDAGraph=_FakeCUDAGraph,
        graph=_fake_graph_ctx,
        synchronize=lambda _dev=None: None,
        current_stream=lambda _dev=None: None,
        Stream=lambda device=None: None,
        stream=lambda _s: contextlib.nullcontext(),
    )
    fake_torch = SimpleNamespace(
        cuda=fake_cuda,
        no_grad=contextlib.nullcontext,
        inference_mode=lambda _flag=True: contextlib.nullcontext(),
        empty_like=lambda buf: _FakeBuf(np.zeros_like(buf.arr)),
    )

    def _semantic_eager(wav: _FakeBuf) -> _FakeBuf:
        if capturing["active"]:
            # During real CUDA graph capture, kernels do NOT run; output holds uninitialized noise.
            out = _FakeBuf(np.full_like(wav.arr, 999.0))
            captured_target.append((wav, out))
            return out
        return _FakeBuf(wav.arr * 2.0)

    cache = XlsrGraphCache(
        fake_torch,
        SimpleNamespace(type="cuda"),
        _semantic_eager,
        enabled=True,
    )

    # First call (capture miss) must replay the captured graph instead of returning 999.0 garbage
    first_in = _FakeBuf(np.array([[1.0, -2.0, 3.0]], dtype=np.float32))
    first_out = cache.run(first_in)
    assert replay_count == 1
    np.testing.assert_allclose(first_out.arr, np.array([[2.0, -4.0, 6.0]], dtype=np.float32))

    # Second call (cache hit) replays again on new input
    second_in = _FakeBuf(np.array([[4.0, 5.0, -1.0]], dtype=np.float32))
    second_out = cache.run(second_in)
    assert replay_count == 2
    np.testing.assert_allclose(second_out.arr, np.array([[8.0, 10.0, -2.0]], dtype=np.float32))


def test_normalize_xlsr_wave_applies_cold_silence_variance_floor() -> None:
    """_normalize_xlsr_wave preserves normal speech identically while capping silence noise gain."""
    import builtins
    from types import SimpleNamespace

    from metamorph_engine.voice.seedvc import VOICE_XLSR_NORM_STD_FLOOR, _normalize_xlsr_wave

    class _NpTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = np.asarray(arr, dtype=np.float32)

        def float(self) -> _NpTensor:
            return self

        def mean(self, dim: int = -1, keepdim: bool = False) -> _NpTensor:
            return _NpTensor(np.mean(self.arr, axis=dim, keepdims=keepdim))

        def __sub__(self, other: _NpTensor) -> _NpTensor:
            return _NpTensor(self.arr - other.arr)

        def __pow__(self, power: builtins.float) -> _NpTensor:
            return _NpTensor(self.arr**power)

        def __add__(self, val: builtins.float) -> _NpTensor:
            return _NpTensor(self.arr + val)

        def __truediv__(self, other: _NpTensor) -> _NpTensor:
            return _NpTensor(self.arr / other.arr)

    fake_torch = SimpleNamespace(
        clamp=lambda t, min: _NpTensor(np.maximum(t.arr, min)),
        sqrt=lambda t: _NpTensor(np.sqrt(t.arr)),
    )

    # 1) Normal speech (std ~ 0.14 >> 0.03): identical to standard zero-mean unit-variance norm
    t = np.arange(16000, dtype=np.float32) / 16000.0
    speech = (0.2 * np.sin(2.0 * np.pi * 220.0 * t))[None, :]
    out_speech = _normalize_xlsr_wave(_NpTensor(speech), fake_torch, do_normalize=True).arr
    expected = (speech - speech.mean(axis=-1, keepdims=True)) / np.sqrt(
        speech.var(axis=-1, keepdims=True) + 1e-7
    )
    np.testing.assert_allclose(out_speech, expected, atol=1e-6)

    # 2) Cold-silence window with -48 dBFS room tone (rms=0.004 << 0.03): NOT blown up to std=1.0
    rng = np.random.default_rng(7)
    room_tone = (rng.standard_normal((1, 52480)).astype(np.float32)) * 0.004
    out_quiet = _normalize_xlsr_wave(_NpTensor(room_tone), fake_torch, do_normalize=True).arr
    assert float(np.std(out_quiet)) == pytest.approx(0.004 / VOICE_XLSR_NORM_STD_FLOOR, rel=0.05)
    assert float(np.std(out_quiet)) < 0.2

    # 3) do_normalize=False returns unmodified float waveform
    out_raw = _normalize_xlsr_wave(_NpTensor(room_tone), fake_torch, do_normalize=False).arr
    np.testing.assert_allclose(out_raw, room_tone, atol=1e-7)
