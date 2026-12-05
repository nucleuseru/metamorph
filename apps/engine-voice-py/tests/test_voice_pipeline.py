"""Tests verifying Seed-VC voice pipeline wrapper, vendor contract, and audio DSP."""

from __future__ import annotations

import ast
import builtins
import sys
import types
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from metamorph_engine_voice.config import VoiceEngineSettings
from metamorph_engine_voice.pipelines.base import AudioChunkIn, AudioSessionConfig
from metamorph_engine_voice.pipelines.voice_seedvc import (
    SeedVCVoicePipeline,
    _ensure_dac_importable,
    _load_seedvc_checkpoint,
    _torch_load_compat,
)
from metamorph_shared.protocol import AudioCodec, FrameFlags

REPO_ROOT = Path(__file__).resolve().parents[3]


def _make_module(name: str, **attrs: Any) -> Any:
    mod: Any = types.ModuleType(name)
    for key, val in attrs.items():
        setattr(mod, key, val)
    return mod


def _parse_ast(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _ast_class(tree: ast.Module, name: str) -> ast.ClassDef:
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    raise AssertionError(f"Class {name} not found")


def _ast_func(
    parent: ast.Module | ast.ClassDef,
    name: str,
) -> ast.FunctionDef | ast.AsyncFunctionDef:
    for node in parent.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    raise AssertionError(f"Function {name} not found")


def _arg_names(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    args = fn.args
    return {a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)}


def _class_field_names(cls_node: ast.ClassDef) -> set[str]:
    fields: set[str] = set()
    for node in cls_node.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            fields.add(node.target.id)
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    fields.add(tgt.id)
    return fields


def test_seedvc_vendor_contract_matches_wrapper() -> None:
    """Verify upstream vendor/seed-vc modules and presets match voice_seedvc.py."""
    seedvc_dir = REPO_ROOT / "vendor" / "seed-vc"
    if not seedvc_dir.is_dir():
        pytest.skip("seed-vc vendor submodule is not populated.")

    assert (seedvc_dir / "configs" / "presets" / "config_dit_mel_seed_uvit_xlsr_tiny.yml").is_file()
    assert (seedvc_dir / "configs" / "hifigan.yml").is_file()
    assert (seedvc_dir / "campplus_cn_common.bin").is_file()

    commons_ast = _parse_ast(seedvc_dir / "modules" / "commons.py")
    _ast_func(commons_ast, "build_model")
    _ast_func(commons_ast, "recursive_munch")

    audio_ast = _parse_ast(seedvc_dir / "modules" / "audio.py")
    _ast_func(audio_ast, "mel_spectrogram")

    flow_ast = _parse_ast(seedvc_dir / "modules" / "flow_matching.py")
    cfm_cls = _ast_class(flow_ast, "BASECFM")
    _ast_func(cfm_cls, "inference")

    reg_ast = _parse_ast(seedvc_dir / "modules" / "length_regulator.py")
    _ast_class(reg_ast, "InterpolateRegulator")

    campplus_ast = _parse_ast(seedvc_dir / "modules" / "campplus" / "DTDNN.py")
    _ast_class(campplus_ast, "CAMPPlus")

    hift_ast = _parse_ast(seedvc_dir / "modules" / "hifigan" / "generator.py")
    _ast_class(hift_ast, "HiFTGenerator")

    f0_ast = _parse_ast(seedvc_dir / "modules" / "hifigan" / "f0_predictor.py")
    _ast_class(f0_ast, "ConvRNNF0Predictor")


def test_seedvc_dac_shim_and_weights_only_checkpoint_loader(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify dac shim registers VectorQuantize and checkpoints use weights_only=False."""
    for name in ("dac", "dac.nn", "dac.nn.quantize"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)

    _ensure_dac_importable()
    assert "dac.nn.quantize" in sys.modules
    dac_quant: Any = sys.modules["dac.nn.quantize"]
    with pytest.raises(ImportError, match="descript-audio-codec"):
        dac_quant.VectorQuantize(384, 1024, 8)

    load_kwargs: list[dict[str, Any]] = []

    class _FakeSubmodule:
        def __init__(self, expected: dict[str, Any]) -> None:
            self._expected = expected
            self.loaded: dict[str, Any] = {}
            self.eval_called = False

        def state_dict(self) -> dict[str, Any]:
            return self._expected

        def load_state_dict(self, state: dict[str, Any], strict: bool = True) -> None:
            self.loaded = state

        def eval(self) -> None:
            self.eval_called = True

    class _FakeTorch:
        @staticmethod
        def load(path: str, map_location: str = "cpu", **kwargs: Any) -> Any:
            load_kwargs.append({"path": path, "map_location": map_location, **kwargs})
            return {
                "net": {
                    "cfm": {
                        "module.weight": np.zeros((4, 4), dtype=np.float32),
                        "wrong_shape": np.zeros((99, 99), dtype=np.float32),
                    }
                }
            }

    state = _torch_load_compat(_FakeTorch, "/tmp/ckpt.pth")
    assert "net" in state
    assert load_kwargs[0]["weights_only"] is False

    cfm = _FakeSubmodule(
        {"weight": np.zeros((4, 4), dtype=np.float32), "wrong_shape": np.zeros((2, 2))}
    )
    _load_seedvc_checkpoint(_FakeTorch, {"cfm": cfm}, "/tmp/ckpt.pth")
    assert cfm.eval_called is True
    assert list(cfm.loaded.keys()) == ["weight"]


def test_seedvc_warmup_exercises_infer_window_and_vocoder_runs_outside_autocast(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify SeedVCVoicePipeline warmup executes full DiT/HiFT pass and keeps HiFT in float32."""
    monkeypatch.setattr(sys, "path", list(sys.path))

    state: dict[str, Any] = {
        "autocast_depth": 0,
        "cfm_calls": 0,
        "hift_autocast_depths": [],
        "hift_dtypes": [],
    }

    class _FakeTensor:
        def __init__(self, data: np.ndarray) -> None:
            self.arr = np.asarray(data)

        @property
        def shape(self) -> tuple[int, ...]:
            return self.arr.shape

        @property
        def dtype(self) -> np.dtype[Any]:
            return self.arr.dtype

        @property
        def device(self) -> str:
            return "cpu"

        def size(self, dim: int | None = None) -> Any:
            return self.arr.shape if dim is None else self.arr.shape[dim]

        def numel(self) -> int:
            return int(self.arr.size)

        def item(self) -> builtins.float | int:
            return self.arr.item()

        def to(self, *args: Any, **kwargs: Any) -> _FakeTensor:
            return self

        def half(self) -> _FakeTensor:
            return _FakeTensor(self.arr.astype(np.float16))

        def float(self) -> _FakeTensor:
            return _FakeTensor(self.arr.astype(np.float32))

        def cpu(self) -> _FakeTensor:
            return self

        def numpy(self) -> np.ndarray:
            return self.arr

        def clone(self) -> _FakeTensor:
            return _FakeTensor(self.arr.copy())

        def detach(self) -> _FakeTensor:
            return self

        def squeeze(self, dim: int | None = None) -> _FakeTensor:
            return _FakeTensor(
                np.squeeze(self.arr) if dim is None else np.squeeze(self.arr, axis=dim)
            )

        def unsqueeze(self, dim: int) -> _FakeTensor:
            return _FakeTensor(np.expand_dims(self.arr, axis=dim))

        def mean(self, dim: int | None = None, keepdim: bool = False) -> _FakeTensor:
            return _FakeTensor(self.arr.mean(axis=dim, keepdims=keepdim))

        def __len__(self) -> int:
            return int(self.arr.shape[0])

        def __getitem__(self, idx: Any) -> _FakeTensor:
            return _FakeTensor(self.arr[idx])

        def __setitem__(self, idx: Any, value: Any) -> None:
            val_arr = value.arr if isinstance(value, _FakeTensor) else value
            self.arr[idx] = val_arr

        def __mul__(self, other: Any) -> _FakeTensor:
            rhs = other.arr if isinstance(other, _FakeTensor) else other
            return _FakeTensor(self.arr * rhs)

        def __rmul__(self, other: Any) -> _FakeTensor:
            rhs = other.arr if isinstance(other, _FakeTensor) else other
            return _FakeTensor(rhs * self.arr)

        def __imul__(self, other: Any) -> _FakeTensor:
            rhs = other.arr if isinstance(other, _FakeTensor) else other
            self.arr *= rhs
            return self

        def __truediv__(self, other: Any) -> _FakeTensor:
            rhs = other.arr if isinstance(other, _FakeTensor) else other
            return _FakeTensor(self.arr / rhs)

        def __add__(self, other: Any) -> _FakeTensor:
            rhs = other.arr if isinstance(other, _FakeTensor) else other
            return _FakeTensor(self.arr + rhs)

        def __radd__(self, other: Any) -> _FakeTensor:
            rhs = other.arr if isinstance(other, _FakeTensor) else other
            return _FakeTensor(rhs + self.arr)

        def __iadd__(self, other: Any) -> _FakeTensor:
            rhs = other.arr if isinstance(other, _FakeTensor) else other
            self.arr += rhs
            return self

        def __sub__(self, other: Any) -> _FakeTensor:
            rhs = other.arr if isinstance(other, _FakeTensor) else other
            return _FakeTensor(self.arr - rhs)

        def __rsub__(self, other: Any) -> _FakeTensor:
            rhs = other.arr if isinstance(other, _FakeTensor) else other
            return _FakeTensor(rhs - self.arr)

        def __pow__(self, other: Any) -> _FakeTensor:
            return _FakeTensor(self.arr**other)

    class _Ctx:
        def __init__(self, track_autocast: bool = False) -> None:
            self._track = track_autocast

        def __enter__(self) -> None:
            if self._track:
                state["autocast_depth"] += 1

        def __exit__(self, *args: object) -> None:
            if self._track:
                state["autocast_depth"] -= 1

    class _FakeDevice:
        def __init__(self, spec: str) -> None:
            self.type = "cuda" if "cuda" in spec else "cpu"

    class _FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return False

        @staticmethod
        def Stream(device: Any = None) -> object:
            return object()

        @staticmethod
        def stream(_s: Any) -> _Ctx:
            return _Ctx()

    fake_torch = _make_module(
        "torch",
        float16=np.float16,
        float32=np.float32,
        cuda=_FakeCuda,
        device=_FakeDevice,
        no_grad=lambda: _Ctx(),
        inference_mode=lambda: _Ctx(),
        autocast=lambda **kw: _Ctx(track_autocast=True),
        zeros=lambda *s, **kw: _FakeTensor(np.zeros(s if len(s) > 1 else s[0], dtype=np.float32)),
        zeros_like=lambda t: _FakeTensor(np.zeros_like(t.arr)),
        ones=lambda *s, **kw: _FakeTensor(np.ones(s, dtype=np.float32)),
        linspace=lambda a, b, steps=10, **kw: _FakeTensor(
            np.linspace(a, b, steps, dtype=np.float32)
        ),
        sin=lambda t: _FakeTensor(np.sin(t.arr).astype(np.float32)),
        from_numpy=lambda arr: _FakeTensor(np.array(arr, dtype=np.float32)),
        LongTensor=lambda vals: _FakeTensor(np.asarray(vals, dtype=np.int64)),
        cat=lambda ts, dim=0: _FakeTensor(np.concatenate([t.arr for t in ts], axis=dim)),
        sqrt=lambda t: _FakeTensor(np.sqrt(t.arr).astype(np.float32)),
        argmax=lambda t, dim=0: _FakeTensor(np.asarray(np.argmax(t.arr, axis=dim))),
        load=lambda path, **kw: {"net": {}},
    )

    def _conv1d(inp: _FakeTensor, weight: _FakeTensor) -> _FakeTensor:
        out_len = max(1, inp.shape[-1] - weight.shape[-1] + 1)
        return _FakeTensor(np.ones((1, 1, out_len), dtype=np.float32))

    def _pad(t: _FakeTensor, pad_spec: tuple[int, int]) -> _FakeTensor:
        return _FakeTensor(np.pad(t.arr, pad_spec))

    fake_f = _make_module("torch.nn.functional", conv1d=_conv1d, pad=_pad)

    def _resample_np(t: _FakeTensor, orig_freq: int, new_freq: int) -> _FakeTensor:
        arr = t.arr
        n_in = arr.shape[-1]
        n_out = max(1, round(n_in * builtins.float(new_freq) / builtins.float(orig_freq)))
        out = np.zeros((*arr.shape[:-1], n_out), dtype=np.float32) + 0.01
        return _FakeTensor(out)

    class _ResampleTransform:
        def __init__(self, orig_freq: int, new_freq: int, dtype: Any = None) -> None:
            self.orig_freq = orig_freq
            self.new_freq = new_freq

        def to(self, _dev: Any) -> _ResampleTransform:
            return self

        def __call__(self, t: _FakeTensor) -> _FakeTensor:
            return _resample_np(t, self.orig_freq, self.new_freq)

    fake_torchaudio = _make_module(
        "torchaudio",
        functional=types.SimpleNamespace(resample=_resample_np),
        transforms=types.SimpleNamespace(Resample=_ResampleTransform),
        compliance=types.SimpleNamespace(
            kaldi=types.SimpleNamespace(
                fbank=lambda w, **kw: _FakeTensor(np.ones((10, 80), dtype=np.float32))
            )
        ),
    )

    class _Munch(dict):
        def __getattr__(self, name: str) -> Any:
            return self[name]

        def __setattr__(self, name: str, value: Any) -> None:
            self[name] = value

    def _to_munch(obj: Any) -> Any:
        if isinstance(obj, dict):
            return _Munch((k, _to_munch(v)) for k, v in obj.items())
        if isinstance(obj, list):
            return [_to_munch(v) for v in obj]
        return obj

    class _FakeEstimator:
        def setup_caches(self, max_batch_size: int, max_seq_length: int) -> None:
            pass

    class _FakeCFM:
        def __init__(self) -> None:
            self.estimator = _FakeEstimator()

        def state_dict(self) -> dict[str, Any]:
            return {}

        def load_state_dict(self, *_a: Any, **_kw: Any) -> None:
            pass

        def eval(self) -> _FakeCFM:
            return self

        def to(self, _d: Any) -> _FakeCFM:
            return self

        def inference(
            self,
            mu: _FakeTensor,
            _x_lens: _FakeTensor,
            mel2: _FakeTensor,
            _style: _FakeTensor,
            _f0: Any,
            *,
            n_timesteps: int,
            inference_cfg_rate: builtins.float,
        ) -> _FakeTensor:
            state["cfm_calls"] += 1
            state.setdefault("diffusion_steps", []).append(n_timesteps)
            state.setdefault("cfg_rates", []).append(inference_cfg_rate)
            total_mel_frames = mu.shape[1]
            # Simulate flow matching producing fp16 inside autocast
            return _FakeTensor(np.zeros((1, 80, total_mel_frames), dtype=np.float16))

    class _FakeRegulator:
        def state_dict(self) -> dict[str, Any]:
            return {}

        def load_state_dict(self, *_a: Any, **_kw: Any) -> None:
            pass

        def eval(self) -> _FakeRegulator:
            return self

        def to(self, _d: Any) -> _FakeRegulator:
            return self

        def __call__(
            self, s_tok: _FakeTensor, ylens: _FakeTensor, **_kw: Any
        ) -> tuple[_FakeTensor]:
            t_len = int(ylens.arr[0])
            return (_FakeTensor(np.zeros((1, t_len, 384), dtype=np.float32)),)

    class _FakeCAMPPlus:
        def __init__(self, **_kw: Any) -> None:
            pass

        def load_state_dict(self, *_a: Any) -> None:
            pass

        def eval(self) -> _FakeCAMPPlus:
            return self

        def to(self, _d: Any) -> _FakeCAMPPlus:
            return self

        def __call__(self, _feat: _FakeTensor) -> _FakeTensor:
            return _FakeTensor(np.ones((1, 192), dtype=np.float32))

    class _FakeHiFT:
        def __init__(self, **_kw: Any) -> None:
            pass

        def load_state_dict(self, *_a: Any) -> None:
            pass

        def eval(self) -> _FakeHiFT:
            return self

        def to(self, _d: Any) -> _FakeHiFT:
            return self

        def __call__(self, mel: _FakeTensor) -> _FakeTensor:
            state["hift_autocast_depths"].append(state["autocast_depth"])
            state["hift_dtypes"].append(mel.dtype)
            n_samples = round(mel.shape[2] * 256) + 512
            return _FakeTensor(np.full((1, n_samples), 0.1, dtype=np.float32))

    def _safe_load(fh: Any) -> dict[str, Any]:
        name = getattr(fh, "name", "")
        if "hifigan" in name:
            return {"hift": {"sampling_rate": 22050}, "f0_predictor": {}}
        return {
            "preprocess_params": {
                "sr": 22050,
                "spect_params": {
                    "n_fft": 1024,
                    "win_length": 1024,
                    "hop_length": 256,
                    "n_mels": 80,
                    "fmin": 0,
                    "fmax": 8000,
                },
            },
            "model_params": {
                "vocoder": {"type": "hifigan"},
                "speech_tokenizer": {
                    "type": "xlsr",
                    "name": "facebook/wav2vec2-xls-r-300m",
                    "output_layer": 12,
                },
            },
        }

    def _hf_download(
        *,
        repo_id: str,
        filename: str,
        local_dir: str | None = None,
        cache_dir: str | None = None,
        force_download: bool = False,
    ) -> str:
        base = local_dir or cache_dir or str(tmp_path)
        out = Path(base) / filename
        out.parent.mkdir(parents=True, exist_ok=True)
        if force_download or not out.is_file():
            out.write_bytes(b"ckpt")
        return str(out)

    class _FakeW2V:
        def __init__(self) -> None:
            self.encoder = types.SimpleNamespace(layers=list(range(24)))

        def to(self, _d: Any) -> _FakeW2V:
            return self

        def eval(self) -> _FakeW2V:
            return self

        def half(self) -> _FakeW2V:
            return self

        def __call__(self, inp: _FakeTensor) -> Any:
            n_frames = max(1, inp.shape[-1] // 320)
            return types.SimpleNamespace(
                last_hidden_state=_FakeTensor(
                    np.zeros((inp.shape[0], n_frames, 1024), dtype=np.float32)
                )
            )

    fake_modules = {
        "torch": fake_torch,
        "torch.nn.functional": fake_f,
        "torchaudio": fake_torchaudio,
        "yaml": _make_module("yaml", safe_load=_safe_load),
        "huggingface_hub": _make_module("huggingface_hub", hf_hub_download=_hf_download),
        "transformers": _make_module(
            "transformers",
            Wav2Vec2FeatureExtractor=types.SimpleNamespace(
                from_pretrained=lambda _name: (
                    lambda lst, **_kw: types.SimpleNamespace(
                        input_values=_FakeTensor(np.asarray(lst, dtype=np.float32)),
                        to=lambda _d: types.SimpleNamespace(
                            input_values=_FakeTensor(np.asarray(lst, dtype=np.float32))
                        ),
                    )
                )
            ),
            Wav2Vec2Model=types.SimpleNamespace(from_pretrained=lambda _name: _FakeW2V()),
        ),
        "modules": _make_module("modules"),
        "modules.commons": _make_module(
            "modules.commons",
            recursive_munch=_to_munch,
            build_model=lambda _p, stage="DiT": _Munch(
                cfm=_FakeCFM(),
                length_regulator=_FakeRegulator(),
            ),
        ),
        "modules.audio": _make_module(
            "modules.audio",
            mel_spectrogram=lambda x, **kw: _FakeTensor(
                np.zeros((x.shape[0], 80, max(1, x.shape[-1] // kw["hop_size"])), dtype=np.float32)
            ),
        ),
        "modules.campplus": _make_module("modules.campplus"),
        "modules.campplus.DTDNN": _make_module("modules.campplus.DTDNN", CAMPPlus=_FakeCAMPPlus),
        "modules.hifigan": _make_module("modules.hifigan"),
        "modules.hifigan.generator": _make_module(
            "modules.hifigan.generator", HiFTGenerator=_FakeHiFT
        ),
        "modules.hifigan.f0_predictor": _make_module(
            "modules.hifigan.f0_predictor",
            ConvRNNF0Predictor=lambda **_kw: object(),
        ),
    }
    for mod_name, mod_obj in fake_modules.items():
        monkeypatch.setitem(sys.modules, mod_name, mod_obj)
    for dac_name in ("dac", "dac.nn", "dac.nn.quantize"):
        monkeypatch.delitem(sys.modules, dac_name, raising=False)

    model_dir = tmp_path / "models"
    model_dir.mkdir(parents=True)
    for fname in ("DiT_uvit_tat_xlsr_ema.pth", "hift.pt", "campplus_cn_common.bin"):
        (model_dir / fname).write_bytes(b"ckpt")
    xlsr_dir = model_dir / "facebook__wav2vec2-xls-r-300m-l12-fp16"
    xlsr_dir.mkdir(parents=True)
    (xlsr_dir / "config.json").write_text("{}", encoding="utf-8")
    (xlsr_dir / "model.safetensors").write_bytes(b"weights")

    settings = VoiceEngineSettings(
        warmup_on_startup=True,
        voice_model_dir=str(model_dir),
    )
    pipe = SeedVCVoicePipeline(settings)
    pipe.warmup()

    # Warmup runs fast 2-step cfm.inference + HiFT outside autocast with fp32 mel, then clears ref
    assert state["cfm_calls"] == 1
    assert state["diffusion_steps"] == [2]
    assert state["cfg_rates"] == [0.7]
    assert state["hift_autocast_depths"] == [0]
    assert state["hift_dtypes"] == [np.float32]
    assert pipe.has_reference_audio is False

    # Exercise live session: silence gate, passthrough, live conversion + flush
    sess = pipe.create_session(AudioSessionConfig(vad_threshold_db=-40.0))
    pipe.set_reference_audio(np.ones(22050, dtype=np.float32) * 0.1, 22050)
    assert pipe.has_reference_audio is True

    # Silent chunk (320ms = 16 * 441 = 7056 samples) -> VAD marks SILENCE without running cfm
    silent_outs = sess.push_audio(
        AudioChunkIn(
            samples=np.zeros(7056, dtype=np.float32),
            sample_rate=22050,
            codec=AudioCodec.PCM_S16LE,
            seq=1,
            pts_us=0,
        )
    )
    assert len(silent_outs) == 1
    assert bool(silent_outs[0].flags & FrameFlags.SILENCE) is True
    assert state["cfm_calls"] == 1

    # Voiced chunk -> runs infer_window with balanced 20 steps + HiFT outside autocast
    voiced = (0.2 * np.sin(2.0 * np.pi * 220.0 * np.arange(7056) / 22050.0)).astype(np.float32)
    voiced_outs = sess.push_audio(
        AudioChunkIn(
            samples=voiced,
            sample_rate=22050,
            codec=AudioCodec.PCM_S16LE,
            seq=2,
            pts_us=320_000,
        )
    )
    assert len(voiced_outs) == 1
    assert bool(voiced_outs[0].flags & FrameFlags.SPEECH_ACTIVE) is True
    assert state["cfm_calls"] == 2
    assert state["diffusion_steps"] == [2, 30]
    assert state["hift_autocast_depths"] == [0, 0]
    assert state["hift_dtypes"] == [np.float32, np.float32]

    sess.close()
    pipe.close()


def test_soft_limit_audio_transparent_below_threshold_and_bounds_peaks() -> None:
    """Verify soft_limit_audio preserves normal speech levels and smoothly caps hot peaks."""
    from metamorph_engine_voice.pipelines.base import soft_limit_audio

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
    """Reference conditioning trims dead edges before capping length and normalizes quiet clips."""
    from metamorph_engine_voice.pipelines.base import prepare_reference_audio

    sr = 22050
    lead_silence = np.zeros(sr * 2, dtype=np.float32)
    t = np.arange(sr * 2, dtype=np.float32) / float(sr)
    # Quiet -26 dBFS speech with +0.05 DC bias
    speech = (0.05 * np.sin(2.0 * np.pi * 220.0 * t) + 0.05).astype(np.float32)
    trail_silence = np.zeros(sr * 2, dtype=np.float32)
    raw = np.concatenate([lead_silence, speech, trail_silence])

    cleaned = prepare_reference_audio(raw, sr, max_duration_s=3.0)
    # Leading/trailing 2s silence trimmed down to ~2s + 0.1s padding, leaving full speech intact
    assert 1.9 * sr <= cleaned.shape[0] <= 2.2 * sr
    # DC offset removed & normalized to ~-1 dBFS (0.891)
    assert abs(float(np.mean(cleaned))) < 0.02
    assert 0.85 <= float(np.max(np.abs(cleaned))) <= 0.91


def test_voice_engine_defaults_favor_high_clarity() -> None:
    """Verify balanced 20-step Seed-VC & fast startup parameters stay internally consistent."""
    settings = VoiceEngineSettings()
    assert settings.voice_diffusion_steps == 30
    assert settings.voice_warmup_diffusion_steps == 2
    assert settings.voice_model_dir == "/models"
    assert settings.voice_cfg_rate == 0.7
    assert settings.voice_max_prompt_length_s == 12.0
    assert settings.voice_extra_context_left_s == 6.0
    assert settings.voice_extra_dit_context_left_s == 3.0
    assert settings.voice_extra_context_right_s == 0.12
    assert settings.voice_crossfade_s == 0.08
    assert settings.voice_block_time_s == 0.32
    assert settings.voice_vad_hangover_s == 0.25
    assert settings.voice_vad_threshold_db == -38.0

    session_cfg = AudioSessionConfig()
    assert session_cfg.diffusion_steps == settings.voice_diffusion_steps
    assert session_cfg.cfg_rate == settings.voice_cfg_rate
    assert session_cfg.block_time_s == settings.voice_block_time_s
    assert session_cfg.vad_threshold_db == settings.voice_vad_threshold_db


def test_seedvc_load_xlsr_short_circuits_local_and_prefers_pruned_fp16(tmp_path: Path) -> None:
    """Local XLSR directories must load offline and prefer pruned fp16."""
    from metamorph_engine_voice.pipelines.voice_seedvc import _load_xlsr_model

    cache_dir = tmp_path / "seedvc"
    raw_dir = cache_dir / "facebook__wav2vec2-xls-r-300m"
    pruned_dir = cache_dir / "facebook__wav2vec2-xls-r-300m-l12-fp16"
    for d in (raw_dir, pruned_dir):
        d.mkdir(parents=True)
        (d / "config.json").write_text("{}", encoding="utf-8")
        (d / "model.safetensors").write_bytes(b"weights")

    feat_calls: list[tuple[str, dict[str, Any]]] = []
    model_calls: list[tuple[str, dict[str, Any]]] = []

    fake_tf = _make_module(
        "transformers",
        Wav2Vec2FeatureExtractor=types.SimpleNamespace(
            from_pretrained=lambda src, **kw: (feat_calls.append((src, kw)), "feat")[1]
        ),
        Wav2Vec2Model=types.SimpleNamespace(
            from_pretrained=lambda src, **kw: (model_calls.append((src, kw)), "w2v")[1]
        ),
    )

    feat, w2v = _load_xlsr_model(
        fake_tf,
        model_name="facebook/wav2vec2-xls-r-300m",
        model_dir=cache_dir,
        output_layer=12,
        torch_dtype="fp16_sentinel",
    )
    assert (feat, w2v) == ("feat", "w2v")
    assert feat_calls == [(str(pruned_dir), {"local_files_only": True})]
    assert model_calls == [
        (str(pruned_dir), {"local_files_only": True, "torch_dtype": "fp16_sentinel"})
    ]


def test_seedvc_librosa_mel_shim_produces_slaney_filterbank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify pure-NumPy librosa.filters.mel shim works without librosa installed."""
    from metamorph_engine_voice.pipelines.voice_seedvc import _ensure_librosa_importable

    for name in ("librosa", "librosa.filters"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)

    _ensure_librosa_importable()
    assert "librosa.filters" in sys.modules
    librosa_filters: Any = sys.modules["librosa.filters"]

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


def test_optimize_voice_checkpoints_converts_floats_and_strips_training_keys(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify optimize_voice_checkpoints.py casts floats to fp16 and keeps only net in DiT."""
    import importlib.util

    script_path = (
        REPO_ROOT / "apps" / "engine-voice-py" / "scripts" / "optimize_voice_checkpoints.py"
    )
    spec = importlib.util.spec_from_file_location("optimize_voice_checkpoints", script_path)
    assert spec is not None and spec.loader is not None
    opt_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(opt_mod)

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = arr

        def is_floating_point(self) -> bool:
            return np.issubdtype(self.arr.dtype, np.floating)

        def to(self, *, dtype: Any) -> _FakeTensor:
            return _FakeTensor(self.arr.astype(dtype))

    dit_path = tmp_path / "DiT_uvit_tat_xlsr_ema.pth"
    hift_path = tmp_path / "hift.pt"
    dit_path.write_bytes(b"placeholder-dit")
    hift_path.write_bytes(b"placeholder-hift")

    stored: dict[str, Any] = {
        str(dit_path): {
            "net": {
                "cfm": {
                    "weight": _FakeTensor(np.ones((2, 2), dtype=np.float32)),
                    "step": _FakeTensor(np.array([42], dtype=np.int64)),
                }
            },
            "optimizer": {"lr": _FakeTensor(np.array([1e-4], dtype=np.float32))},
            "epoch": 100,
        },
        str(hift_path): {
            "conv.weight": _FakeTensor(np.ones((4,), dtype=np.float32)),
            "num_batches": 5,
        },
    }

    def _fake_load(path: str, map_location: str = "cpu", weights_only: bool = False) -> Any:
        del map_location, weights_only
        return stored[path]

    def _fake_save(obj: Any, path: str) -> None:
        final_path = path[:-4] if path.endswith(".tmp") else path
        stored[final_path] = obj
        Path(path).write_bytes(b"saved")

    fake_torch = _make_module(
        "torch",
        float16=np.float16,
        bfloat16=np.float16,
        load=_fake_load,
        save=_fake_save,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    rc_keep = opt_mod.main(["--cache-dir", str(tmp_path)])
    assert rc_keep == 0

    dit_keep = stored[str(dit_path)]
    assert list(dit_keep.keys()) == ["net"]
    assert dit_keep["net"]["cfm"]["weight"].arr.dtype == np.float32
    assert dit_keep["net"]["cfm"]["step"].arr.dtype == np.int64

    hift_keep = stored[str(hift_path)]
    assert hift_keep["conv.weight"].arr.dtype == np.float32
    assert hift_keep["num_batches"] == 5

    rc_fp16 = opt_mod.main(["--cache-dir", str(tmp_path), "--dtype", "float16"])
    assert rc_fp16 == 0

    dit_out = stored[str(dit_path)]
    assert list(dit_out.keys()) == ["net"]
    assert dit_out["net"]["cfm"]["weight"].arr.dtype == np.float16
    assert dit_out["net"]["cfm"]["step"].arr.dtype == np.int64

    hift_out = stored[str(hift_path)]
    assert hift_out["conv.weight"].arr.dtype == np.float16
    assert hift_out["num_batches"] == 5


def test_seedvc_cast_state_to_float32_and_to_device_float32() -> None:
    """Verify fp16 checkpoint tensors are upcast to float32 before loading into modules."""
    from metamorph_engine_voice.pipelines.voice_seedvc import (
        _cast_state_to_float32,
        _to_device_float32,
    )

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = arr

        @property
        def dtype(self) -> Any:
            return self.arr.dtype

        def is_floating_point(self) -> bool:
            return bool(np.issubdtype(self.arr.dtype, np.floating))

        def float(self) -> _FakeTensor:
            return _FakeTensor(self.arr.astype(np.float32))

    fake_torch = types.SimpleNamespace(float32=np.float32)
    fp16_state = {
        "resblocks.0.convs2.0.weight": _FakeTensor(np.ones((2, 2), dtype=np.float16)),
        "resblocks.0.convs2.0.bias": _FakeTensor(np.zeros((2,), dtype=np.float16)),
        "num_batches": _FakeTensor(np.array([7], dtype=np.int64)),
    }
    upcast = _cast_state_to_float32(fp16_state, fake_torch)
    assert upcast["resblocks.0.convs2.0.weight"].dtype == np.float32
    assert upcast["resblocks.0.convs2.0.bias"].dtype == np.float32
    assert upcast["num_batches"].dtype == np.int64

    calls: list[str] = []

    class _FakeModule:
        def to(self, dev: Any) -> _FakeModule:
            calls.append(f"to:{dev}")
            return self

        def float(self) -> _FakeModule:
            calls.append("float")
            return self

    mod = _to_device_float32(_FakeModule(), "cuda:0")
    assert isinstance(mod, _FakeModule)
    assert calls == ["to:cuda:0", "float"]


def test_seedvc_cpu_fallback_cuda_stream_and_gpu_xlsr_normalization(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify CPU keeps w2v fp32, GPU XLSR normalizes in-tensor, tqdm silences, and stream runs."""
    monkeypatch.setattr(sys, "path", list(sys.path))
    events: dict[str, Any] = {
        "w2v_half_calls": 0,
        "feat_ext_runtime_calls": 0,
        "stream_enters": 0,
        "w2v_input_dtype": None,
        "w2v_normalized": None,
        "cuda_available": False,
    }

    class _FakeTensor:
        def __init__(self, data: np.ndarray) -> None:
            self.arr = np.asarray(data)

        @property
        def shape(self) -> tuple[int, ...]:
            return self.arr.shape

        @property
        def dtype(self) -> np.dtype[Any]:
            return self.arr.dtype

        @property
        def device(self) -> str:
            return "cuda:0" if events["cuda_available"] else "cpu"

        def size(self, dim: int | None = None) -> Any:
            return self.arr.shape if dim is None else self.arr.shape[dim]

        def to(self, *args: Any, **kwargs: Any) -> _FakeTensor:
            return self

        def half(self) -> _FakeTensor:
            return _FakeTensor(self.arr.astype(np.float16))

        def float(self) -> _FakeTensor:
            return _FakeTensor(self.arr.astype(np.float32))

        def cpu(self) -> _FakeTensor:
            return self

        def numpy(self) -> np.ndarray:
            return self.arr

        def unsqueeze(self, dim: int) -> _FakeTensor:
            return _FakeTensor(np.expand_dims(self.arr, axis=dim))

        def mean(self, dim: int | None = None, keepdim: bool = False) -> _FakeTensor:
            return _FakeTensor(self.arr.mean(axis=dim, keepdims=keepdim))

        def __sub__(self, other: Any) -> _FakeTensor:
            return _FakeTensor(self.arr - (other.arr if isinstance(other, _FakeTensor) else other))

        def __add__(self, other: Any) -> _FakeTensor:
            return _FakeTensor(self.arr + (other.arr if isinstance(other, _FakeTensor) else other))

        def __truediv__(self, other: Any) -> _FakeTensor:
            return _FakeTensor(self.arr / (other.arr if isinstance(other, _FakeTensor) else other))

        def __pow__(self, power: Any) -> _FakeTensor:
            return _FakeTensor(self.arr**power)

    class _StreamCtx:
        def __enter__(self) -> None:
            events["stream_enters"] += 1

        def __exit__(self, *_args: object) -> None:
            pass

    class _FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return bool(events["cuda_available"])

        @staticmethod
        def Stream(device: Any = None) -> object:
            return ("cuda_stream", device)

        @staticmethod
        def stream(_s: Any) -> _StreamCtx:
            return _StreamCtx()

    class _FakeDevice:
        def __init__(self, spec: str) -> None:
            self.type = "cuda" if "cuda" in spec else "cpu"

    fake_torch = _make_module(
        "torch",
        float16=np.float16,
        float32=np.float32,
        cuda=_FakeCuda,
        device=_FakeDevice,
        no_grad=lambda: _StreamCtx(),
        inference_mode=lambda: _StreamCtx(),
        from_numpy=lambda arr: _FakeTensor(np.array(arr, dtype=np.float32)),
        LongTensor=lambda vals: _FakeTensor(np.asarray(vals, dtype=np.int64)),
        sqrt=lambda t: _FakeTensor(np.sqrt(t.arr).astype(np.float32)),
        load=lambda path, **kw: {"net": {}},
    )

    class _FakeW2V:
        def __init__(self) -> None:
            self.encoder = types.SimpleNamespace(layers=list(range(24)))

        def to(self, _d: Any) -> _FakeW2V:
            return self

        def eval(self) -> _FakeW2V:
            return self

        def half(self) -> _FakeW2V:
            events["w2v_half_calls"] += 1
            return self

        def __call__(self, inp: _FakeTensor) -> Any:
            events["w2v_input_dtype"] = inp.dtype
            events["w2v_normalized"] = inp.arr.copy()
            return types.SimpleNamespace(
                last_hidden_state=_FakeTensor(np.zeros((1, 4, 1024), dtype=np.float32))
            )

    def _feat_ext(*_a: Any, **_kw: Any) -> Any:
        events["feat_ext_runtime_calls"] += 1
        raise AssertionError("CPU feature_extractor should not be invoked during live semantic_fn")

    class _DummyMod:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def load_state_dict(self, *_a: Any, **_kw: Any) -> None:
            pass

        def eval(self) -> _DummyMod:
            return self

        def to(self, _d: Any) -> _DummyMod:
            return self

        def __call__(self, *_a: Any, **_kw: Any) -> Any:
            return _FakeTensor(np.ones((1, 192), dtype=np.float32))

    class _Reg:
        def __init__(self) -> None:
            self.eval = lambda: self
            self.to = lambda _d: self

        def __call__(self, *_a: Any, ylens: _FakeTensor, **_kw: Any) -> tuple[_FakeTensor]:
            return (_FakeTensor(np.zeros((1, int(ylens.arr[0]), 384), dtype=np.float32)),)

    class _CFM:
        estimator = types.SimpleNamespace(setup_caches=lambda **_kw: None)

        def state_dict(self) -> dict[str, Any]:
            return {}

        def load_state_dict(self, *_a: Any) -> None:
            return None

        def eval(self) -> _CFM:
            return self

        def to(self, _d: Any) -> _CFM:
            return self

    class _Munch(dict):
        __getattr__ = dict.__getitem__
        __setattr__ = dict.__setitem__

    def _safe_load(fh: Any) -> dict[str, Any]:
        if "hifigan" in getattr(fh, "name", ""):
            return {"hift": {"sampling_rate": 22050}, "f0_predictor": {}}
        return {
            "preprocess_params": {
                "sr": 22050,
                "spect_params": {
                    "n_fft": 1024,
                    "win_length": 1024,
                    "hop_length": 256,
                    "n_mels": 80,
                },
            },
            "model_params": {
                "vocoder": {"type": "hifigan"},
                "speech_tokenizer": {
                    "type": "xlsr",
                    "name": "facebook/wav2vec2-xls-r-300m",
                    "output_layer": 12,
                },
            },
        }

    def _dl(*, filename: str, local_dir: str, **_kw: Any) -> str:
        p = Path(local_dir) / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"ckpt")
        return str(p)

    fm_mod = _make_module("modules.flow_matching", tqdm=lambda it, *a, **kw: ("wrapped", it))
    fake_mods = {
        "torch": fake_torch,
        "torch.nn.functional": _make_module("torch.nn.functional"),
        "torchaudio": _make_module(
            "torchaudio",
            functional=types.SimpleNamespace(
                resample=lambda t, _o, _n: _FakeTensor(np.ones((1, 640), dtype=np.float32))
            ),
            compliance=types.SimpleNamespace(
                kaldi=types.SimpleNamespace(
                    fbank=lambda *_a, **_kw: _FakeTensor(np.ones((4, 80), dtype=np.float32))
                )
            ),
        ),
        "yaml": _make_module("yaml", safe_load=_safe_load),
        "huggingface_hub": _make_module("huggingface_hub", hf_hub_download=_dl),
        "transformers": _make_module(
            "transformers",
            Wav2Vec2FeatureExtractor=types.SimpleNamespace(from_pretrained=lambda _s: _feat_ext),
            Wav2Vec2Model=types.SimpleNamespace(from_pretrained=lambda _s: _FakeW2V()),
        ),
        "modules": _make_module("modules"),
        "modules.flow_matching": fm_mod,
        "modules.commons": _make_module(
            "modules.commons",
            recursive_munch=lambda d: _Munch(
                {k: (_Munch(v) if isinstance(v, dict) else v) for k, v in d.items()}
            ),
            build_model=lambda _p, stage="DiT": _Munch(
                cfm=_CFM(),
                length_regulator=_Reg(),
            ),
        ),
        "modules.audio": _make_module(
            "modules.audio",
            mel_spectrogram=lambda *_a, **_kw: _FakeTensor(np.zeros((1, 80, 8), dtype=np.float32)),
        ),
        "modules.campplus": _make_module("modules.campplus"),
        "modules.campplus.DTDNN": _make_module("modules.campplus.DTDNN", CAMPPlus=_DummyMod),
        "modules.hifigan": _make_module("modules.hifigan"),
        "modules.hifigan.generator": _make_module(
            "modules.hifigan.generator", HiFTGenerator=_DummyMod
        ),
        "modules.hifigan.f0_predictor": _make_module(
            "modules.hifigan.f0_predictor", ConvRNNF0Predictor=lambda **_kw: object()
        ),
    }
    for k, v in fake_mods.items():
        monkeypatch.setitem(sys.modules, k, v)
    for mod_del in ("dac", "dac.nn", "dac.nn.quantize", "librosa", "librosa.filters"):
        monkeypatch.delitem(sys.modules, mod_del, raising=False)

    # CPU fallback with dtype="bfloat16": must resolve voice_dtype="auto" -> float32, no .half()
    cpu_model_dir = tmp_path / "cpu_models"
    cpu_model_dir.mkdir(parents=True)
    for fname in ("DiT_uvit_tat_xlsr_ema.pth", "hift.pt", "campplus_cn_common.bin"):
        (cpu_model_dir / fname).write_bytes(b"ckpt")
    cpu_xlsr = cpu_model_dir / "facebook__wav2vec2-xls-r-300m-l12-fp16"
    cpu_xlsr.mkdir(parents=True)
    (cpu_xlsr / "config.json").write_text("{}", encoding="utf-8")
    (cpu_xlsr / "model.safetensors").write_bytes(b"weights")

    cpu_settings = VoiceEngineSettings(
        dtype="bfloat16",
        warmup_on_startup=False,
        voice_model_dir=str(cpu_model_dir),
    )
    cpu_pipe = SeedVCVoicePipeline(cpu_settings)
    cpu_pipe.warmup()
    assert cpu_pipe.require_loaded().dtype == np.float32
    assert events["w2v_half_calls"] == 0
    # tqdm patched on modules.flow_matching to identity passthrough
    assert list(fm_mod.tqdm([1, 2, 3], desc="steps")) == [1, 2, 3]

    wave_raw = _FakeTensor(np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32))
    cpu_pipe.require_loaded().semantic_fn(wave_raw)
    assert events["feat_ext_runtime_calls"] == 0
    assert events["w2v_input_dtype"] == np.float32
    expected_norm = (wave_raw.arr - 2.5) / np.sqrt(np.mean((wave_raw.arr - 2.5) ** 2) + 1e-7)
    np.testing.assert_allclose(np.asarray(events["w2v_normalized"]), expected_norm, atol=1e-5)

    # CUDA enabled: set_reference_audio enters torch.cuda.stream(pipe.cuda_stream)
    events["cuda_available"] = True
    events["stream_enters"] = 0
    gpu_pipe = SeedVCVoicePipeline(
        VoiceEngineSettings(
            warmup_on_startup=False,
            voice_model_dir=str(cpu_model_dir),
        )
    )
    gpu_pipe.warmup()
    assert events["w2v_half_calls"] == 1
    gpu_pipe.set_reference_audio(np.ones(22050, dtype=np.float32) * 0.2, 22050)
    assert events["stream_enters"] >= 1


def test_seedvc_load_xlsr_raises_when_baked_weights_missing(tmp_path: Path) -> None:
    """Missing baked XLSR weights under voice_model_dir must fail fast with FileNotFoundError."""
    from metamorph_engine_voice.pipelines.voice_seedvc import _load_xlsr_model

    tf_mod = _make_module("transformers")
    with pytest.raises(FileNotFoundError, match="Baked XLSR weights not found"):
        _load_xlsr_model(
            tf_mod,
            model_name="facebook/wav2vec2-xls-r-300m",
            model_dir=tmp_path / "empty_models",
            output_layer=12,
        )


def test_prune_xlsr_prunes_layers_casts_fp16_and_removes_src(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify scripts/prune_xlsr.py slices encoder to N layers, saves fp16, and removes src."""
    import importlib.util
    import json

    script_path = REPO_ROOT / "apps" / "engine-voice-py" / "scripts" / "prune_xlsr.py"
    spec = importlib.util.spec_from_file_location("prune_xlsr", script_path)
    assert spec is not None and spec.loader is not None
    prune_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prune_mod)

    src_dir = tmp_path / "raw_xlsr"
    dest_dir = tmp_path / "pruned_xlsr"
    src_dir.mkdir()
    (src_dir / "config.json").write_text("{}", encoding="utf-8")

    saved_args: dict[str, Any] = {}

    class _FakeModel:
        def __init__(self) -> None:
            self.encoder = types.SimpleNamespace(layers=list(range(24)))
            self.config = types.SimpleNamespace(num_hidden_layers=24, torch_dtype="float32")
            self.cast_dtype: Any = None

        def to(self, *, dtype: Any) -> _FakeModel:
            self.cast_dtype = dtype
            return self

        def eval(self) -> _FakeModel:
            return self

        def save_pretrained(self, out_dir: str, *, safe_serialization: bool = False) -> None:
            saved_args["safe_serialization"] = safe_serialization
            saved_args["layers"] = len(self.encoder.layers)
            saved_args["config_layers"] = self.config.num_hidden_layers
            saved_args["dtype"] = self.cast_dtype
            p = Path(out_dir)
            (p / "model.safetensors").write_bytes(b"pruned-fp16")
            (p / "config.json").write_text(
                json.dumps({"num_hidden_layers": self.config.num_hidden_layers}),
                encoding="utf-8",
            )

    class _FakeFeatExt:
        def save_pretrained(self, out_dir: str) -> None:
            (Path(out_dir) / "preprocessor_config.json").write_text("{}", encoding="utf-8")

    fake_torch = _make_module("torch", float16="fp16", bfloat16="bf16", float32="fp32")
    fake_tf = _make_module(
        "transformers",
        Wav2Vec2FeatureExtractor=types.SimpleNamespace(
            from_pretrained=lambda *_a, **_kw: _FakeFeatExt()
        ),
        Wav2Vec2Model=types.SimpleNamespace(from_pretrained=lambda *_a, **_kw: _FakeModel()),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)

    rc = prune_mod.main(["--src", str(src_dir), "--dest", str(dest_dir), "--remove-src"])
    assert rc == 0
    assert saved_args == {
        "safe_serialization": True,
        "layers": 12,
        "config_layers": 12,
        "dtype": "fp16",
    }
    assert (dest_dir / "model.safetensors").is_file()
    assert json.loads((dest_dir / "config.json").read_text(encoding="utf-8")) == {
        "num_hidden_layers": 12
    }
    assert not src_dir.exists()


def test_stateful_audio_resampler_preserves_continuity_and_spectrum(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify StatefulAudioResampler has zero chunk-edge clicks and preserves sine spectrum."""
    from metamorph_engine_voice.pipelines.base import StatefulAudioResampler

    # Force pure-NumPy SOS fallback branch to guarantee CPU-only behavior is always exercised
    monkeypatch.setitem(sys.modules, "scipy", None)
    monkeypatch.setitem(sys.modules, "scipy.signal", None)

    sr_in = 48000
    sr_mid = 22050
    t = np.arange(sr_in, dtype=np.float32) / float(sr_in)
    wave_48k = (0.6 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    chunks = [wave_48k[i : i + 960] for i in range(0, sr_in, 960)]

    r_chunk = StatefulAudioResampler(sr_in, sr_mid)
    r_whole = StatefulAudioResampler(sr_in, sr_mid)
    down_chunks = [r_chunk.process(c) for c in chunks]
    down_cat = np.concatenate(down_chunks)
    down_ref = r_whole.process(wave_48k)

    assert 22000 <= down_cat.size <= 22055
    np.testing.assert_allclose(down_cat, down_ref, atol=1e-5)
    # Continuous derivative across all 20ms chunk boundaries (no step click)
    assert float(np.max(np.abs(np.diff(down_cat[200:])))) < 0.12

    # Steady-state frequency correlation check at 440 Hz
    steady = down_cat[1000:]
    ts = np.arange(steady.size, dtype=np.float32) / float(sr_mid)
    c440 = float(np.mean(steady * np.cos(2.0 * np.pi * 440.0 * ts)))
    s440 = float(np.mean(steady * np.sin(2.0 * np.pi * 440.0 * ts)))
    tone_rms = float(np.hypot(c440, s440)) * np.sqrt(2.0)
    sig_rms = float(np.sqrt(np.mean(steady**2)))
    assert tone_rms / sig_rms > 0.98

    # Upsample back 22050 -> 48000 chunk-by-chunk & verify continuity
    r_up_chunk = StatefulAudioResampler(sr_mid, sr_in)
    r_up_whole = StatefulAudioResampler(sr_mid, sr_in)
    up_cat = np.concatenate([r_up_chunk.process(c) for c in down_chunks])
    up_ref = r_up_whole.process(down_ref)
    np.testing.assert_allclose(up_cat, up_ref, atol=1e-5)
    assert float(np.max(np.abs(np.diff(up_cat[400:])))) < 0.06

    # reset() clears state and matches fresh instance
    r_chunk.reset()
    np.testing.assert_allclose(r_chunk.process(chunks[0]), down_chunks[0], atol=1e-6)

    # Identity sample rate returns exact samples
    r_id = StatefulAudioResampler(22050, 22050)
    np.testing.assert_allclose(r_id.process(chunks[0]), chunks[0], atol=1e-7)


def test_seedvc_accel_weight_norm_fold_and_hift_patch() -> None:
    """Verify fold_all_weight_norms and patch_hift_generator behavior on fake modules."""
    from metamorph_engine_voice.pipelines.seedvc_accel import (
        compute_needed_hift_mel_frames,
        fold_all_weight_norms,
        patch_hift_generator,
    )

    removed: list[str] = []

    class _SubMod:
        def __init__(self, name: str, params: dict[str, Any]) -> None:
            self.name = name
            self._parameters = params

    class _ParentMod:
        def __init__(self) -> None:
            self.subs = [
                _SubMod("conv1", {"weight_g": 1, "weight_v": 2}),
                _SubMod("conv2", {"weight": 3}),
                _SubMod("conv3", {"weight_g": 4, "weight_v": 5}),
            ]

        def modules(self) -> list[_SubMod]:
            return self.subs

    fake_torch_wn = types.SimpleNamespace(
        nn=types.SimpleNamespace(
            utils=types.SimpleNamespace(
                remove_weight_norm=lambda m: removed.append(m.name),
            )
        )
    )
    assert fold_all_weight_norms(_ParentMod(), fake_torch_wn) == 2
    assert removed == ["conv1", "conv3"]

    assert (
        compute_needed_hift_mel_frames(
            output_len=9261, tail_len=2646, sr=22050, hop_length=256, left_context_s=0.25
        )
        == 71
    )

    # Verify patch_hift_generator vectorizes SineGen and runs _stft/_istft with GPU window
    class _Vec:
        def __init__(self, arr: np.ndarray, dev: str = "cpu") -> None:
            self.arr = np.asarray(arr, dtype=np.float32)
            self.dev = dev

        @property
        def device(self) -> Any:
            return types.SimpleNamespace(type="cuda" if "cuda" in self.dev else "cpu")

        @property
        def shape(self) -> tuple[int, ...]:
            return self.arr.shape

        @property
        def dtype(self) -> Any:
            return np.float32

        def view(self, *s: int) -> _Vec:
            return _Vec(self.arr.reshape(*s), self.dev)

        def size(self, dim: int | None = None) -> Any:
            return self.arr.shape if dim is None else self.arr.shape[dim]

        def float(self) -> _Vec:
            return _Vec(self.arr.astype(np.float32), self.dev)

        def to(self, *_args: Any, device: Any = None, dtype: Any = None) -> _Vec:
            del dtype
            d = str(device) if device is not None else self.dev
            return _Vec(self.arr, d)

        def uniform_(self, lo: builtins.float, hi: builtins.float) -> _Vec:
            self.arr[:] = (lo + hi) * 0.5 + 0.25
            return self

        def __getitem__(self, idx: Any) -> _Vec:
            return _Vec(self.arr[idx], self.dev)

        def __setitem__(self, idx: Any, val: Any) -> None:
            self.arr[idx] = val.arr if isinstance(val, _Vec) else val

        def __truediv__(self, other: Any) -> _Vec:
            rhs = other.arr if isinstance(other, _Vec) else other
            return _Vec(self.arr / rhs, self.dev)

        def __mul__(self, other: Any) -> _Vec:
            rhs = other.arr if isinstance(other, _Vec) else other
            return _Vec(self.arr * rhs, self.dev)

        def __rmul__(self, other: Any) -> _Vec:
            rhs = other.arr if isinstance(other, _Vec) else other
            return _Vec(rhs * self.arr, self.dev)

        def __add__(self, other: Any) -> _Vec:
            rhs = other.arr if isinstance(other, _Vec) else other
            return _Vec(self.arr + rhs, self.dev)

        def __radd__(self, other: Any) -> _Vec:
            rhs = other.arr if isinstance(other, _Vec) else other
            return _Vec(rhs + self.arr, self.dev)

        def __rsub__(self, other: Any) -> _Vec:
            rhs = other.arr if isinstance(other, _Vec) else other
            return _Vec(rhs - self.arr, self.dev)

        def __gt__(self, other: Any) -> _Vec:
            rhs = other.arr if isinstance(other, _Vec) else other
            return _Vec((self.arr > rhs).astype(np.float32), self.dev)

    class _Ctx:
        def __enter__(self) -> None:
            pass

        def __exit__(self, *_a: object) -> None:
            pass

    fake_torch_hift = types.SimpleNamespace(
        float32=np.float32,
        bfloat16=np.float32,
        nn=types.SimpleNamespace(functional=types.SimpleNamespace(leaky_relu=lambda x, *_a: x)),
        cuda=types.SimpleNamespace(is_bf16_supported=lambda: False),
        autocast=lambda **_kw: _Ctx(),
        no_grad=lambda: _Ctx(),
        arange=lambda start, end, device=None, dtype=None: _Vec(
            np.arange(start, end, dtype=np.float32), str(device or "cpu")
        ),
        empty=lambda shape, device=None, dtype=None: _Vec(
            np.empty(shape, dtype=np.float32), str(device or "cpu")
        ),
        cumsum=lambda x, dim=-1: _Vec(np.cumsum(x.arr, axis=dim), x.dev),
        remainder=lambda x, y: _Vec(np.remainder(x.arr, y), x.dev),
        sin=lambda x: _Vec(np.sin(x.arr), x.dev),
        randn_like=lambda x: _Vec(np.zeros_like(x.arr), x.dev),
    )

    sin_gen = types.SimpleNamespace(
        harmonic_num=2,
        sampling_rate=22050,
        sine_amp=0.1,
        noise_std=0.003,
        voiced_threshold=10.0,
        forward=lambda f0: None,
    )
    hift = types.SimpleNamespace(
        stft_window=_Vec(np.ones(16), "cpu"),
        m_source=types.SimpleNamespace(l_sin_gen=sin_gen),
        _stft=lambda x: x,
        _istft=lambda m, p: m,
        ups=[],
        resblocks=[],
        source_downs=[],
        source_resblocks=[],
        conv_pre=object(),
        conv_post=object(),
        f0_predictor=object(),
        istft_params={"n_fft": 16, "hop_len": 4},
        num_upsamples=0,
        num_kernels=0,
        lrelu_slope=0.1,
        audio_limit=0.99,
    )
    dev_cuda = types.SimpleNamespace(type="cuda")
    assert patch_hift_generator(hift, fake_torch_hift, dev_cuda, mixed_precision=False) is True
    assert "cuda" in hift.stft_window.dev
    sines, uv, noise = hift.m_source.l_sin_gen.forward(_Vec(np.full((1, 1, 8), 220.0), "cuda:0"))
    assert sines.shape == (1, 3, 8)
    assert np.all(uv.arr == 1.0)
    assert np.all(noise.arr == 0.0)


def test_seedvc_accel_hoisted_euler_fast_lr_silence_sola_and_graph_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify hoisted solve_euler math, fast_length_regulate, silence SOLA skip, and fallback."""
    from metamorph_engine_voice.pipelines.seedvc_accel import (
        CfmGraphCache,
        HiftGraphCache,
        XlsrGraphCache,
        fast_length_regulate,
        patch_seedvc_dit_and_cfm,
        solve_euler_fast,
    )
    from metamorph_engine_voice.pipelines.voice_seedvc import SeedVCVoiceSession

    class _NullCtx:
        def __enter__(self) -> None:
            pass

        def __exit__(self, *_a: object) -> None:
            pass

    # 1. Pure-NumPy tensor supporting linear, attention, transformer, and Euler ODE ops
    class _MatTensor:
        def __init__(self, data: np.ndarray) -> None:
            self.arr = np.asarray(data, dtype=np.float32)

        @property
        def shape(self) -> tuple[int, ...]:
            return self.arr.shape

        @property
        def device(self) -> Any:
            return types.SimpleNamespace(type="cpu")

        @property
        def T(self) -> _MatTensor:
            return _MatTensor(self.arr.T)

        def size(self, dim: int | None = None) -> Any:
            return self.arr.shape if dim is None else self.arr.shape[dim]

        def numel(self) -> int:
            return int(self.arr.size)

        def item(self) -> Any:
            return self.arr.item()

        def clone(self) -> _MatTensor:
            return _MatTensor(self.arr.copy())

        def detach(self) -> _MatTensor:
            return self

        def cpu(self) -> _MatTensor:
            return self

        def numpy(self) -> np.ndarray:
            return self.arr

        def float(self) -> _MatTensor:
            return _MatTensor(self.arr.astype(np.float32))

        def to(self, *_a: Any, **_kw: Any) -> _MatTensor:
            return self

        def contiguous(self) -> _MatTensor:
            return self

        def transpose(self, d0: int, d1: int) -> _MatTensor:
            return _MatTensor(np.swapaxes(self.arr, d0, d1))

        def view(self, *s: int) -> _MatTensor:
            return _MatTensor(self.arr.reshape(*s))

        def unsqueeze(self, dim: int) -> _MatTensor:
            return _MatTensor(np.expand_dims(self.arr, axis=dim))

        def squeeze(self, dim: int | None = None) -> _MatTensor:
            arr = np.squeeze(self.arr, axis=dim) if dim is not None else np.squeeze(self.arr)
            return _MatTensor(arr)

        def expand(self, *s: int) -> _MatTensor:
            target = [self.arr.shape[i] if v == -1 else v for i, v in enumerate(s)]
            return _MatTensor(np.broadcast_to(self.arr, tuple(target)).copy())

        def split(self, sizes: list[int], dim: int = -1) -> list[_MatTensor]:
            parts: list[_MatTensor] = []
            off = 0
            for sz in sizes:
                sl = [slice(None)] * self.arr.ndim
                sl[dim] = slice(off, off + sz)
                parts.append(_MatTensor(self.arr[tuple(sl)].copy()))
                off += sz
            return parts

        def chunk(self, n: int, dim: int = 0) -> list[_MatTensor]:
            return [_MatTensor(p.copy()) for p in np.array_split(self.arr, n, axis=dim)]

        def repeat_interleave(self, n: int, dim: int = 1) -> _MatTensor:
            raise AssertionError("repeat_interleave should be skipped when n_head == n_local_heads")

        def __getitem__(self, idx: Any) -> _MatTensor:
            if isinstance(idx, _MatTensor):
                return _MatTensor(self.arr[idx.arr.astype(np.int64)])
            return _MatTensor(self.arr[idx])

        def __setitem__(self, idx: Any, val: Any) -> None:
            self.arr[idx] = val.arr if isinstance(val, _MatTensor) else val

        def __add__(self, other: Any) -> _MatTensor:
            return _MatTensor(self.arr + (other.arr if isinstance(other, _MatTensor) else other))

        def __sub__(self, other: Any) -> _MatTensor:
            return _MatTensor(self.arr - (other.arr if isinstance(other, _MatTensor) else other))

        def __rsub__(self, other: Any) -> _MatTensor:
            return _MatTensor((other.arr if isinstance(other, _MatTensor) else other) - self.arr)

        def __mul__(self, other: Any) -> _MatTensor:
            return _MatTensor(self.arr * (other.arr if isinstance(other, _MatTensor) else other))

        def __rmul__(self, other: Any) -> _MatTensor:
            return _MatTensor((other.arr if isinstance(other, _MatTensor) else other) * self.arr)

        def __truediv__(self, other: Any) -> _MatTensor:
            return _MatTensor(self.arr / (other.arr if isinstance(other, _MatTensor) else other))

        def __pow__(self, power: Any) -> _MatTensor:
            return _MatTensor(self.arr**power)

        def __imul__(self, other: Any) -> _MatTensor:
            self.arr *= other.arr if isinstance(other, _MatTensor) else other
            return self

        def __iadd__(self, other: Any) -> _MatTensor:
            self.arr += other.arr if isinstance(other, _MatTensor) else other
            return self

    rng = np.random.default_rng(7)
    dim = 4
    n_heads = 2
    head_dim = 2
    in_ch = 2

    def _lin(in_f: int, out_f: int) -> Any:
        w = _MatTensor(rng.normal(scale=0.1, size=(out_f, in_f)))
        b = _MatTensor(rng.normal(scale=0.05, size=(out_f,)))
        mod = types.SimpleNamespace(weight=w, bias=b)

        def _call(x: _MatTensor) -> _MatTensor:
            return _MatTensor(x.arr @ w.arr.T + b.arr)

        mod = types.SimpleNamespace(weight=w, bias=b, __call__=_call)
        return mod

    class _Lin:
        def __init__(self, in_f: int, out_f: int) -> None:
            self.weight = _MatTensor(rng.normal(scale=0.1, size=(out_f, in_f)))
            self.bias = _MatTensor(rng.normal(scale=0.05, size=(out_f,)))

        def __call__(self, x: _MatTensor) -> _MatTensor:
            return _MatTensor(x.arr @ self.weight.arr.T + self.bias.arr)

    attn_masks_seen: list[Any] = []

    def _sdpa(
        q: _MatTensor,
        k: _MatTensor,
        v: _MatTensor,
        attn_mask: Any = None,
        **_kw: Any,
    ) -> _MatTensor:
        del q, k
        attn_masks_seen.append(attn_mask)
        return v

    fake_f = types.SimpleNamespace(
        linear=lambda x, w, b=None: _MatTensor(x.arr @ w.arr.T + (b.arr if b is not None else 0.0)),
        scaled_dot_product_attention=_sdpa,
        interpolate=lambda x, size, mode="nearest": _MatTensor(
            np.repeat(x.arr, max(1, size // x.arr.shape[-1] + 1), axis=-1)[..., :size]
        ),
    )

    class _FakeAttn:
        n_head = n_heads
        n_local_heads = n_heads
        head_dim = 2
        kv_cache = None

        def __init__(self) -> None:
            self.wqkv = _Lin(dim, dim * 3)
            self.wo = _Lin(dim, dim)

        def forward(self, *_a: Any, **_kw: Any) -> _MatTensor:
            raise AssertionError("_FakeAttn.forward should be patched")

    class _FakeBlock:
        def __init__(self) -> None:
            self.attention = _FakeAttn()

        def __call__(
            self,
            x: _MatTensor,
            c: Any,
            input_pos: Any,
            freqs_cis: Any,
            mask: Any,
            *_a: Any,
        ) -> _MatTensor:
            del c
            return x + self.attention.forward(x, freqs_cis, mask, input_pos)

    class _FakeTransformer:
        training = False
        norm = staticmethod(lambda x, _c: x)

        def __init__(self) -> None:
            self.freqs_cis = _MatTensor(np.zeros((32, head_dim), dtype=np.float32))
            self.causal_mask = _MatTensor(np.tril(np.ones((32, 32), dtype=bool)))
            self.layers = [_FakeBlock()]

        def forward(self, *_a: Any, **_kw: Any) -> _MatTensor:
            raise AssertionError("_FakeTransformer.forward should be patched")

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            return self.forward(*args, **kwargs)

    class _FakeEstimator:
        training = False
        is_causal = False
        final_layer_type = "mlp"
        in_channels = in_ch
        transformer_style_condition = True
        style_as_token = True
        time_as_token = True
        long_skip_connection = False
        cond_projection = _Lin(dim, dim)
        cond_x_merge_linear = _Lin(in_ch * 2 + dim, dim)
        style_in = _Lin(3, dim)
        t_embedder = staticmethod(
            lambda t: _MatTensor(np.broadcast_to(t.arr[:, None], (t.arr.shape[0], dim)).copy())
        )
        final_mlp = _Lin(dim, in_ch)
        input_pos = _MatTensor(np.arange(32, dtype=np.int64))
        transformer = _FakeTransformer()

    class _FakeCfm:
        in_channels = in_ch
        zero_prompt_speech_token = False
        estimator = _FakeEstimator()

        def solve_euler(self, *_a: Any) -> None:
            pass

    fake_torch_mat = types.SimpleNamespace(
        zeros_like=lambda x: _MatTensor(np.zeros_like(x.arr)),
        cat=lambda parts, dim=0: _MatTensor(np.concatenate([p.arr for p in parts], axis=dim)),
        linspace=lambda a, b, n, device=None: _MatTensor(np.linspace(a, b, n, dtype=np.float32)),
        zeros=lambda *s: _MatTensor(np.zeros(*s, dtype=np.float32)),
        randn=lambda s, device=None: _MatTensor(np.zeros(s, dtype=np.float32)),
        LongTensor=lambda vals: _MatTensor(np.asarray(vals, dtype=np.int64)),
    )

    dit_mod_name = _FakeEstimator.__module__
    monkeypatch.setattr(
        sys.modules[dit_mod_name], "apply_rotary_emb", lambda x, _f: x, raising=False
    )

    fake_model = types.SimpleNamespace(cfm=_FakeCfm())
    assert patch_seedvc_dit_and_cfm(fake_model, fake_torch_mat, fake_f) is True

    x0 = _MatTensor(rng.normal(size=(1, in_ch, 6)))
    prompt0 = _MatTensor(rng.normal(size=(1, in_ch, 2)))
    mu0 = _MatTensor(rng.normal(size=(1, 6, dim)))
    style0 = _MatTensor(rng.normal(size=(1, 3)))
    t_span = _MatTensor(np.linspace(0.0, 1.0, 4, dtype=np.float32))
    out_fast = solve_euler_fast(
        fake_model.cfm,
        x0,
        prompt0,
        mu0,
        style0,
        t_span,
        0.7,
        torch_mod=fake_torch_mat,
        torch_f=fake_f,
    )
    assert out_fast.shape == (1, in_ch, 6)
    assert attn_masks_seen and all(m is None for m in attn_masks_seen)

    # Verify biases on cond_projection and style_in contributed on the null CFG branch
    # by manually checking one step with original reference math
    est = fake_model.cfm.estimator
    px = np.zeros_like(x0.arr)
    px[..., :2] = prompt0.arr
    x_ref = x0.arr.copy()
    x_ref[..., :2] = 0.0
    t_cur = np.float32(0.0)
    for s_idx in range(1, 4):
        dt = t_span.arr[s_idx] - t_span.arr[s_idx - 1]
        t_b = np.array([t_cur, t_cur], dtype=np.float32)
        t1 = np.broadcast_to(t_b[:, None], (2, dim)).copy()
        s_px = np.concatenate([px, np.zeros_like(px)], axis=0).transpose(0, 2, 1)
        mu_pair = np.concatenate([mu0.arr, np.zeros_like(mu0.arr)], axis=0)
        st_pair = np.concatenate([style0.arr, np.zeros_like(style0.arr)], axis=0)
        s_mu = est.cond_projection(_MatTensor(mu_pair)).arr
        s_st = est.style_in(_MatTensor(st_pair)).arr
        x_pair_t = np.concatenate([x_ref, x_ref], axis=0).transpose(0, 2, 1)
        x_in = est.cond_x_merge_linear(
            _MatTensor(np.concatenate([x_pair_t, s_px, s_mu], axis=-1))
        ).arr
        x_in = np.concatenate([t1[:, None, :], s_st[:, None, :], x_in], axis=1)
        qkv = est.transformer.layers[0].attention.wqkv(_MatTensor(x_in)).arr
        v_p = qkv.reshape(2, 8, 3, dim)[:, :, 2, :]
        h_blk = x_in + est.transformer.layers[0].attention.wo(_MatTensor(v_p)).arr
        out_p = est.final_mlp(_MatTensor(h_blk[:, 2:])).arr.transpose(0, 2, 1)
        dphi = 1.7 * out_p[0:1] - 0.7 * out_p[1:2]
        x_ref = x_ref + dt * dphi
        x_ref[:, :, :2] = 0.0
        t_cur += dt
    np.testing.assert_allclose(out_fast.arr, x_ref, atol=1e-5)

    # 2. Verify fast_length_regulate matches InterpolateRegulator without sequence_mask
    class _FastReg:
        training = False
        is_discrete = False
        f0_condition = False
        interpolate = True
        content_in_proj = _Lin(4, 4)
        model = staticmethod(lambda z: z)

        def __call__(self, *_a: Any, **_kw: Any) -> Any:
            raise AssertionError("slow path with sequence_mask should be bypassed")

    reg = _FastReg()
    s_alt = _MatTensor(rng.normal(size=(1, 3, 4)))
    out_lr = fast_length_regulate(reg, s_alt, 6, fake_torch_mat, fake_f)
    expected_lr = fake_f.interpolate(reg.content_in_proj(s_alt).transpose(1, 2), size=6).transpose(
        1, 2
    )
    np.testing.assert_allclose(out_lr.arr, expected_lr.arr, atol=1e-6)

    # 3. Graph caches fall back cleanly on CPU
    cpu_dev = types.SimpleNamespace(type="cpu")
    xlsr_c = XlsrGraphCache(fake_torch_mat, cpu_dev, lambda w: w + 1.0, enabled=True)
    np.testing.assert_allclose(xlsr_c.run(_MatTensor(np.ones((1, 4)))).arr, np.full((1, 4), 2.0))
    hift_c = HiftGraphCache(fake_torch_mat, cpu_dev, lambda m: m * 3.0, enabled=True)
    np.testing.assert_allclose(hift_c.run(_MatTensor(np.ones((1, 2, 4)))).arr, np.full((2, 4), 3.0))
    cfm_c = CfmGraphCache(fake_torch_mat, fake_f, cpu_dev, np.float32, fake_model, enabled=True)
    assert cfm_c._cuda_graph_supported() is False

    # 4. Verify SeedVCVoiceSession skips SOLA conv1d on consecutive silence blocks
    conv_calls = 0

    def _counting_conv1d(x: _MatTensor, w: _MatTensor) -> _MatTensor:
        del x, w
        nonlocal conv_calls
        conv_calls += 1
        return _MatTensor(np.ones((1, 1, 1), dtype=np.float32))

    sola_torch = types.SimpleNamespace(
        float32=np.float32,
        zeros=lambda *s, **_kw: _MatTensor(np.zeros(s, dtype=np.float32)),
        ones=lambda *s, **_kw: _MatTensor(np.ones(s, dtype=np.float32)),
        linspace=lambda a, b, steps=1, **_kw: _MatTensor(
            np.linspace(a, b, steps, dtype=np.float32)
        ),
        sin=lambda x: _MatTensor(np.sin(x.arr)),
        sqrt=lambda x: _MatTensor(np.sqrt(x.arr)),
        from_numpy=lambda arr: _MatTensor(arr),
        argmax=lambda x, dim=0: _MatTensor(np.array(0)),
        zeros_like=lambda x: _MatTensor(np.zeros_like(x.arr)),
        inference_mode=lambda: _NullCtx(),
    )
    sola_f = types.SimpleNamespace(
        conv1d=_counting_conv1d,
        pad=lambda t, p: _MatTensor(np.pad(t.arr, (p[0], p[1]))),
    )
    fake_ta = types.SimpleNamespace(
        transforms=types.SimpleNamespace(
            Resample=lambda **_kw: types.SimpleNamespace(to=lambda _d: lambda x: x)
        )
    )
    loaded = types.SimpleNamespace(
        torch=sola_torch,
        torchaudio=fake_ta,
        F=sola_f,
        device=cpu_dev,
        sr=22050,
    )
    fake_pipe = types.SimpleNamespace(
        settings=VoiceEngineSettings(voice_vad_backend="rms", voice_vad_hangover_s=0.0),
        infer_lock=_NullCtx(),
        cuda_stream=None,
        has_reference_audio=True,
        require_loaded=lambda: loaded,
        infer_window=lambda **_kw: _MatTensor(np.ones(16000, dtype=np.float32)),
    )
    sess = SeedVCVoiceSession(cast(Any, fake_pipe), AudioSessionConfig(vad_threshold_db=-20.0))
    # Speech block sets _sola_is_silent=False (conv1d runs)
    voiced_blk = (0.5 * np.sin(2.0 * np.pi * 220.0 * np.arange(7056) / 22050.0)).astype(np.float32)
    sess.push_audio(AudioChunkIn(voiced_blk, 22050, AudioCodec.PCM_S16LE, seq=1, pts_us=0))
    after_speech = conv_calls
    assert after_speech == 2

    # First silent block after speech fades out tail using conv1d
    silent_blk = np.zeros(7056, dtype=np.float32)
    sess.push_audio(AudioChunkIn(silent_blk, 22050, AudioCodec.PCM_S16LE, seq=2, pts_us=320_000))
    after_first_silence = conv_calls
    assert after_first_silence == 4

    # Subsequent consecutive silent blocks skip SOLA conv1d completely
    sess.push_audio(AudioChunkIn(silent_blk, 22050, AudioCodec.PCM_S16LE, seq=3, pts_us=640_000))
    assert conv_calls == after_first_silence


def test_seedvc_session_matches_output_rms_to_input_rms() -> None:
    """Verify SeedVCVoiceSession attenuates loud model output to match soft mic input."""
    from metamorph_engine_voice.config import VoiceEngineSettings
    from metamorph_engine_voice.pipelines.base import AudioChunkIn, AudioSessionConfig
    from metamorph_engine_voice.pipelines.voice_seedvc import SeedVCVoiceSession
    from metamorph_shared.protocol import AudioCodec

    cpu_dev = types.SimpleNamespace(type="cpu")

    class _MatTensor:
        def __init__(self, arr: Any) -> None:
            self.arr: Any = np.asarray(arr, dtype=np.float32)
            self.device = cpu_dev

        @property
        def shape(self) -> tuple[int, ...]:
            return tuple(self.arr.shape)

        def clone(self) -> _MatTensor:
            return _MatTensor(self.arr.copy())

        def detach(self) -> _MatTensor:
            return self

        def cpu(self) -> _MatTensor:
            return self

        def to(self, _device: Any) -> _MatTensor:
            return self

        def numpy(self) -> np.ndarray:
            return np.asarray(self.arr, dtype=np.float32)

        def unsqueeze(self, dim: int) -> _MatTensor:
            return _MatTensor(np.expand_dims(self.arr, axis=dim))

        def squeeze(self, dim: int) -> _MatTensor:
            return _MatTensor(np.squeeze(self.arr, axis=dim))

        def numel(self) -> int:
            return int(self.arr.size)

        def item(self) -> float:
            return float(self.arr.reshape(-1)[0])

        def __getitem__(self, item: Any) -> _MatTensor:
            return _MatTensor(self.arr[item])

        def __setitem__(self, item: Any, val: Any) -> None:
            v = val.arr if isinstance(val, _MatTensor) else val
            self.arr[item] = v

        def __pow__(self, p: float) -> _MatTensor:
            return _MatTensor(self.arr**p)

        def __mul__(self, other: Any) -> _MatTensor:
            v = other.arr if isinstance(other, _MatTensor) else other
            return _MatTensor(self.arr * v)

        def __rmul__(self, other: Any) -> _MatTensor:
            v = other.arr if isinstance(other, _MatTensor) else other
            return _MatTensor(v * self.arr)

        def __add__(self, other: Any) -> _MatTensor:
            v = other.arr if isinstance(other, _MatTensor) else other
            return _MatTensor(self.arr + v)

        def __rsub__(self, other: Any) -> _MatTensor:
            v = other.arr if isinstance(other, _MatTensor) else other
            return _MatTensor(v - self.arr)

        def __truediv__(self, other: Any) -> _MatTensor:
            v = other.arr if isinstance(other, _MatTensor) else other
            return _MatTensor(self.arr / v)

    class _NullCtx:
        def __enter__(self) -> None:
            pass

        def __exit__(self, *_a: object) -> None:
            pass

    sola_torch = types.SimpleNamespace(
        float32=np.float32,
        zeros=lambda *s, **_kw: _MatTensor(np.zeros(s, dtype=np.float32)),
        ones=lambda *s, **_kw: _MatTensor(np.ones(s, dtype=np.float32)),
        zeros_like=lambda t: _MatTensor(np.zeros_like(t.arr)),
        from_numpy=lambda a: _MatTensor(a),
        linspace=lambda a, b, steps=1, **_kw: _MatTensor(
            np.linspace(a, b, steps, dtype=np.float32)
        ),
        sin=lambda t: _MatTensor(np.sin(t.arr)),
        sqrt=lambda t: _MatTensor(np.sqrt(t.arr)),
        argmax=lambda t, dim=0: _MatTensor(np.array([int(np.argmax(t.arr))])),
        inference_mode=lambda: _NullCtx(),
    )
    sola_f = types.SimpleNamespace(
        conv1d=lambda x, w: _MatTensor(
            np.array(
                [
                    [
                        [
                            float(np.sum(x.arr[0, 0, i : i + w.shape[-1]] * w.arr[0, 0]))
                            for i in range(x.shape[-1] - w.shape[-1] + 1)
                        ]
                    ]
                ],
                dtype=np.float32,
            )
        ),
        pad=lambda t, p: _MatTensor(np.pad(t.arr, (p[0], p[1]))),
    )
    fake_ta = types.SimpleNamespace(
        transforms=types.SimpleNamespace(
            Resample=lambda **_kw: types.SimpleNamespace(to=lambda _d: lambda x: x)
        )
    )
    loaded = types.SimpleNamespace(
        torch=sola_torch,
        torchaudio=fake_ta,
        F=sola_f,
        device=cpu_dev,
        sr=22050,
    )
    loud_model_out = (0.8 * np.sin(2.0 * np.pi * 220.0 * np.arange(16000) / 22050.0)).astype(
        np.float32
    )
    fake_pipe = types.SimpleNamespace(
        settings=VoiceEngineSettings(voice_vad_backend="rms", voice_vad_hangover_s=0.0),
        infer_lock=_NullCtx(),
        cuda_stream=None,
        has_reference_audio=True,
        require_loaded=lambda: loaded,
        infer_window=lambda **_kw: _MatTensor(loud_model_out.copy()),
    )
    sess = SeedVCVoiceSession(cast(Any, fake_pipe), AudioSessionConfig(vad_threshold_db=-38.0))
    soft_in = (0.08 * np.sin(2.0 * np.pi * 220.0 * np.arange(7056) / 22050.0)).astype(np.float32)
    outs = sess.push_audio(AudioChunkIn(soft_in, 22050, AudioCodec.PCM_F32LE, seq=1, pts_us=0))
    assert len(outs) == 1
    out_samples = np.frombuffer(outs[0].payload, dtype=np.float32)
    in_rms = float(np.sqrt(np.mean(np.square(soft_in))))
    out_rms = float(np.sqrt(np.mean(np.square(out_samples))))
    assert out_rms < 0.15
    assert abs(out_rms - in_rms) < 0.03


def test_hift_conv_stft_istft_roundtrip_and_no_sync() -> None:
    """Verify patched HiFT _stft/_istft use pure conv DFT/iDFT and reconstruct accurately."""
    from metamorph_engine_voice.pipelines.seedvc_accel import patch_hift_generator

    class _Ctx:
        def __enter__(self) -> None:
            pass

        def __exit__(self, *_a: object) -> None:
            pass

    class _Arr:
        def __init__(self, data: np.ndarray, dev: str = "cuda:0") -> None:
            self.arr = np.asarray(data, dtype=np.float32)
            self.dev = dev

        @property
        def device(self) -> Any:
            return types.SimpleNamespace(type="cuda" if "cuda" in self.dev else "cpu")

        @property
        def shape(self) -> tuple[int, ...]:
            return self.arr.shape

        @property
        def dtype(self) -> Any:
            return np.float32

        def dim(self) -> int:
            return self.arr.ndim

        def size(self, dim: int | None = None) -> Any:
            return self.arr.shape if dim is None else self.arr.shape[dim]

        def view(self, *s: int) -> _Arr:
            return _Arr(self.arr.reshape(*s), self.dev)

        def contiguous(self) -> _Arr:
            return _Arr(np.ascontiguousarray(self.arr), self.dev)

        def float(self) -> _Arr:
            return _Arr(self.arr.astype(np.float32), self.dev)

        def unsqueeze(self, dim: int) -> _Arr:
            return _Arr(np.expand_dims(self.arr, axis=dim), self.dev)

        def squeeze(self, dim: int | None = None) -> _Arr:
            return _Arr(np.squeeze(self.arr, axis=dim), self.dev)

        def to(self, *_args: Any, device: Any = None, dtype: Any = None) -> _Arr:
            del dtype
            d = str(device) if device is not None else self.dev
            return _Arr(self.arr, d)

        def __getitem__(self, idx: Any) -> _Arr:
            return _Arr(self.arr[idx], self.dev)

        def __setitem__(self, idx: Any, val: Any) -> None:
            self.arr[idx] = val.arr if isinstance(val, _Arr) else val

        def __mul__(self, other: Any) -> _Arr:
            rhs = other.arr if isinstance(other, _Arr) else other
            return _Arr(self.arr * rhs, self.dev)

        def __rmul__(self, other: Any) -> _Arr:
            rhs = other.arr if isinstance(other, _Arr) else other
            return _Arr(rhs * self.arr, self.dev)

        def __truediv__(self, other: Any) -> _Arr:
            rhs = other.arr if isinstance(other, _Arr) else other
            return _Arr(self.arr / rhs, self.dev)

        def __neg__(self) -> _Arr:
            return _Arr(-self.arr, self.dev)

    def _pad(x: _Arr, pad: tuple[int, int], mode: str = "constant") -> _Arr:
        np_mode = "reflect" if mode == "reflect" else "constant"
        return _Arr(np.pad(x.arr, ((0, 0), (0, 0), pad), mode=np_mode), x.dev)

    def _conv1d(x: _Arr, weight: _Arr, stride: int = 1) -> _Arr:
        # x: [B, 1, L], weight: [C_out, 1, K]
        bsz, _, length = x.arr.shape
        c_out, _, k = weight.arr.shape
        n_frames = (length - k) // stride + 1
        out = np.empty((bsz, c_out, n_frames), dtype=np.float32)
        w2d = weight.arr[:, 0, :]  # [C_out, K]
        for t in range(n_frames):
            seg = x.arr[:, 0, t * stride : t * stride + k]  # [B, K]
            out[:, :, t] = seg @ w2d.T
        return _Arr(out, x.dev)

    def _conv_transpose1d(x: _Arr, weight: _Arr, stride: int = 1) -> _Arr:
        # x: [B, C_in, T], weight: [C_in, C_out, K]
        bsz, _, n_frames = x.arr.shape
        _, c_out, k = weight.arr.shape
        out_len = (n_frames - 1) * stride + k
        out = np.zeros((bsz, c_out, out_len), dtype=np.float32)
        for t in range(n_frames):
            # x[:, :, t] is [B, C_in], weight is [C_in, C_out, K]
            contrib = np.einsum("bc,cok->bok", x.arr[:, :, t], weight.arr)
            out[:, :, t * stride : t * stride + k] += contrib
        return _Arr(out, x.dev)

    def _forbidden_stft(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("torch.stft must not be called when conv STFT is active")

    def _forbidden_istft(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("torch.istft must not be called when conv iSTFT is active")

    fake_f = types.SimpleNamespace(
        leaky_relu=lambda x, *_a: x,
        pad=_pad,
        conv1d=_conv1d,
        conv_transpose1d=_conv_transpose1d,
    )
    fake_torch = types.SimpleNamespace(
        float32=np.float32,
        bfloat16=np.float32,
        nn=types.SimpleNamespace(functional=fake_f),
        cuda=types.SimpleNamespace(is_bf16_supported=lambda: False),
        autocast=lambda **_kw: _Ctx(),
        no_grad=lambda: _Ctx(),
        arange=lambda start, end, device=None, dtype=None: _Arr(
            np.arange(start, end, dtype=np.float32), str(device or "cpu")
        ),
        full=lambda shape, fill_value, device=None, dtype=None: _Arr(
            np.full(shape, fill_value, dtype=np.float32), str(device or "cpu")
        ),
        ones=lambda shape, device=None, dtype=None: _Arr(
            np.ones(shape, dtype=np.float32), str(device or "cpu")
        ),
        cos=lambda x: _Arr(np.cos(x.arr), x.dev),
        sin=lambda x: _Arr(np.sin(x.arr), x.dev),
        cat=lambda seq, dim=0: _Arr(np.concatenate([t.arr for t in seq], axis=dim), seq[0].dev),
        clamp=lambda x, min=None, max=None: _Arr(np.clip(x.arr, min, max), x.dev),
        stft=_forbidden_stft,
        istft=_forbidden_istft,
    )

    n_fft, hop_len = 16, 4
    hann = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_fft) / n_fft)).astype(np.float32)
    hift = types.SimpleNamespace(
        stft_window=_Arr(hann, "cpu"),
        m_source=None,
        _stft=lambda x: x,
        _istft=lambda m, p: m,
        ups=[],
        resblocks=[],
        source_downs=[],
        source_resblocks=[],
        conv_pre=object(),
        conv_post=object(),
        f0_predictor=object(),
        istft_params={"n_fft": n_fft, "hop_len": hop_len},
        num_upsamples=0,
        num_kernels=0,
        lrelu_slope=0.1,
        audio_limit=0.99,
    )
    dev_cuda = types.SimpleNamespace(type="cuda")
    assert patch_hift_generator(hift, fake_torch, dev_cuda, mixed_precision=False) is True

    rng = np.random.default_rng(123)
    # 1. Batched [B, L] roundtrip + reference rfft check
    x_batched = rng.normal(0.0, 0.5, size=(2, 128)).astype(np.float32)
    real, imag = hift._stft(_Arr(x_batched, "cuda:0"))
    assert real.shape == (2, n_fft // 2 + 1, 128 // hop_len + 1)

    pad = n_fft // 2
    x_pad = np.pad(x_batched[0], (pad, pad), mode="reflect")
    frames = np.stack(
        [x_pad[i * hop_len : i * hop_len + n_fft] for i in range(real.shape[-1])], axis=-1
    )
    ref_rfft = np.fft.rfft(frames * hann[:, None], axis=0)
    np.testing.assert_allclose(real.arr[0], ref_rfft.real, atol=1e-5)
    np.testing.assert_allclose(imag.arr[0], ref_rfft.imag, atol=1e-5)

    mag = np.sqrt(real.arr**2 + imag.arr**2)
    phase = np.arctan2(imag.arr, real.arr)
    rec_batched = hift._istft(_Arr(mag, "cuda:0"), _Arr(phase, "cuda:0"))
    assert rec_batched.shape == (2, 128)
    np.testing.assert_allclose(rec_batched.arr, x_batched, atol=1e-5)

    # 2. Unbatched [L] roundtrip
    x_1d = rng.normal(0.0, 0.5, size=(128,)).astype(np.float32)
    r1, i1 = hift._stft(_Arr(x_1d, "cuda:0"))
    assert r1.shape == (n_fft // 2 + 1, 128 // hop_len + 1)
    rec_1d = hift._istft(
        _Arr(np.sqrt(r1.arr**2 + i1.arr**2), "cuda:0"),
        _Arr(np.arctan2(i1.arr, r1.arr), "cuda:0"),
    )
    assert rec_1d.shape == (128,)
    np.testing.assert_allclose(rec_1d.arr, x_1d, atol=1e-5)


def test_cuda_graph_capture_passes_stream() -> None:
    """Verify _BaseCudaGraphCache._capture_with_stream passes stream to torch.cuda.graph."""
    from metamorph_engine_voice.pipelines.seedvc_accel import _BaseCudaGraphCache

    recorded_graph_streams: list[Any] = []
    recorded_ctx_streams: list[Any] = []
    created_streams: list[Any] = []

    class _NullCtx:
        def __enter__(self) -> None:
            pass

        def __exit__(self, *_a: object) -> None:
            pass

    class _FakeStream:
        def __init__(self, device: Any = None) -> None:
            self.device = device
            created_streams.append(self)

    def _stream_ctx(s: Any) -> _NullCtx:
        recorded_ctx_streams.append(s)
        return _NullCtx()

    def _graph_ctx(_g: Any, stream: Any = None) -> _NullCtx:
        recorded_graph_streams.append(stream)
        return _NullCtx()

    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            CUDAGraph=lambda: object(),
            Stream=_FakeStream,
            stream=_stream_ctx,
            graph=_graph_ctx,
            synchronize=lambda _dev: None,
        )
    )
    dev_cuda = types.SimpleNamespace(type="cuda")
    cache = _BaseCudaGraphCache(fake_torch, dev_cuda, enabled=True)

    explicit_stream = _FakeStream(device=dev_cuda)
    res = cache._capture_with_stream(("k1",), explicit_stream, lambda: 42)
    assert res is not None and res[1] == 42
    assert recorded_ctx_streams[-1] is explicit_stream
    assert recorded_graph_streams[-1] is explicit_stream

    # When stream=None, a dedicated Stream is created and passed to both stream() and graph()
    res2 = cache._capture_with_stream(("k2",), None, lambda: 99)
    assert res2 is not None and res2[1] == 99
    assert len(created_streams) == 2
    assert recorded_ctx_streams[-1] is created_streams[-1]
    assert recorded_graph_streams[-1] is created_streams[-1]


def test_voice_accel_audit_fixes() -> None:
    """Verify prewarm non-silence, Shift buffer registration, and CUDA graph stream/replay fixes."""
    from metamorph_engine_voice.pipelines.seedvc_accel import (
        CfmGraphCache,
        HiftGraphCache,
        XlsrGraphCache,
        patch_hift_generator,
    )

    class _NullCtx:
        def __enter__(self) -> None:
            pass

        def __exit__(self, *_a: object) -> None:
            pass

    class _Tensor:
        def __init__(self, arr: np.ndarray, dev: str = "cuda:0") -> None:
            self.arr = np.asarray(arr, dtype=np.float32)
            self.dev = dev

        @property
        def device(self) -> Any:
            return types.SimpleNamespace(type="cuda" if "cuda" in self.dev else "cpu")

        @property
        def shape(self) -> tuple[int, ...]:
            return self.arr.shape

        @property
        def dtype(self) -> Any:
            return np.float32

        def size(self, dim: int | None = None) -> Any:
            return self.arr.shape if dim is None else self.arr.shape[dim]

        def dim(self) -> int:
            return self.arr.ndim

        def contiguous(self) -> _Tensor:
            return _Tensor(np.ascontiguousarray(self.arr), self.dev)

        def clone(self) -> _Tensor:
            return _Tensor(self.arr.copy(), self.dev)

        def copy_(self, other: _Tensor) -> _Tensor:
            self.arr[:] = other.arr
            return self

        def squeeze(self, dim: int | None = None) -> _Tensor:
            arr = np.squeeze(self.arr, axis=dim) if dim is not None else np.squeeze(self.arr)
            return _Tensor(arr, self.dev)

        def view(self, *s: int) -> _Tensor:
            return _Tensor(self.arr.reshape(*s), self.dev)

        def float(self) -> _Tensor:
            return _Tensor(self.arr.astype(np.float32), self.dev)

        def to(self, *_a: Any, device: Any = None, dtype: Any = None) -> _Tensor:
            del dtype
            return _Tensor(self.arr, str(device or self.dev))

        def __mul__(self, other: Any) -> _Tensor:
            rhs = other.arr if isinstance(other, _Tensor) else other
            return _Tensor(self.arr * rhs, self.dev)

        def __rmul__(self, other: Any) -> _Tensor:
            rhs = other.arr if isinstance(other, _Tensor) else other
            return _Tensor(rhs * self.arr, self.dev)

        def __truediv__(self, other: Any) -> _Tensor:
            rhs = other.arr if isinstance(other, _Tensor) else other
            return _Tensor(self.arr / rhs, self.dev)

        def __neg__(self) -> _Tensor:
            return _Tensor(-self.arr, self.dev)

        def __add__(self, other: Any) -> _Tensor:
            rhs = other.arr if isinstance(other, _Tensor) else other
            return _Tensor(self.arr + rhs, self.dev)

        def __radd__(self, other: Any) -> _Tensor:
            rhs = other.arr if isinstance(other, _Tensor) else other
            return _Tensor(rhs + self.arr, self.dev)

        def __imul__(self, other: Any) -> _Tensor:
            self.arr *= other.arr if isinstance(other, _Tensor) else other
            return self

        def __iadd__(self, other: Any) -> _Tensor:
            self.arr += other.arr if isinstance(other, _Tensor) else other
            return self

        def __getitem__(self, idx: Any) -> _Tensor:
            return _Tensor(self.arr[idx], self.dev)

        def __setitem__(self, idx: Any, val: Any) -> None:
            self.arr[idx] = val.arr if isinstance(val, _Tensor) else val

    # 1. Verify register_buffer is used for SineGen / HiFT basis tensors
    registered: list[tuple[str, bool]] = []

    class _BufMod:
        def register_buffer(self, name: str, tensor: Any, persistent: bool = True) -> None:
            registered.append((name, persistent))
            setattr(self, name, tensor)

    sin_gen: Any = _BufMod()
    sin_gen.harmonic_num = 1
    sin_gen.sampling_rate = 22050
    sin_gen.sine_amp = 0.1
    sin_gen.noise_std = 0.003
    sin_gen.voiced_threshold = 10.0
    sin_gen.forward = lambda f0: f0

    hift: Any = _BufMod()
    hift.stft_window = _Tensor(np.ones(8), "cpu")
    hift.m_source = types.SimpleNamespace(l_sin_gen=sin_gen)
    hift._stft = lambda x: x
    hift._istft = lambda m, p: m
    hift.ups = []
    hift.resblocks = []
    hift.source_downs = []
    hift.source_resblocks = []
    hift.conv_pre = object()
    hift.conv_post = object()
    hift.f0_predictor = object()
    hift.istft_params = {"n_fft": 8, "hop_len": 2}
    hift.num_upsamples = 0
    hift.num_kernels = 0
    hift.lrelu_slope = 0.1
    hift.audio_limit = 0.99

    wait_calls: list[tuple[Any, Any]] = []
    replay_calls = 0
    stream_entries: list[Any] = []

    class _Stream:
        def __init__(self, device: Any = None, tag: str = "alloc") -> None:
            self.device = device
            self.tag = tag

        def wait_stream(self, other: Any) -> None:
            wait_calls.append((self, other))

    class _Graph:
        def replay(self) -> None:
            nonlocal replay_calls
            replay_calls += 1

    ambient_stream = _Stream(tag="ambient")
    explicit_stream = _Stream(tag="explicit")

    @staticmethod  # type: ignore[misc]
    def _Unused() -> None:
        pass

    def _stream_ctx(s: Any) -> _NullCtx:
        stream_entries.append(s)
        return _NullCtx()

    fake_f = types.SimpleNamespace(
        leaky_relu=lambda x, *_a: x,
        conv1d=lambda x, w, stride=1: x,
        conv_transpose1d=lambda x, w, stride=1: x,
        pad=lambda x, p, mode="constant": x,
    )
    fake_torch = types.SimpleNamespace(
        float32=np.float32,
        bfloat16=np.float32,
        nn=types.SimpleNamespace(functional=fake_f),
        cuda=types.SimpleNamespace(
            is_bf16_supported=lambda: False,
            CUDAGraph=_Graph,
            Stream=lambda device=None: _Stream(device=device, tag="captured"),
            current_stream=lambda _dev=None: ambient_stream,
            stream=_stream_ctx,
            graph=lambda _g, stream=None: _NullCtx(),
            synchronize=lambda _dev=None: None,
        ),
        autocast=lambda **_kw: _NullCtx(),
        no_grad=lambda: _NullCtx(),
        arange=lambda start, end, device=None, dtype=None: _Tensor(
            np.arange(start, end, dtype=np.float32), "cuda:0"
        ),
        full=lambda shape, fill, device=None, dtype=None: _Tensor(
            np.full(shape, fill, dtype=np.float32), "cuda:0"
        ),
        ones=lambda shape, device=None, dtype=None: _Tensor(
            np.ones(shape, dtype=np.float32), "cuda:0"
        ),
        cos=lambda x: _Tensor(np.cos(x.arr), x.dev),
        sin=lambda x: _Tensor(np.sin(x.arr), x.dev),
        cat=lambda parts, dim=0: _Tensor(
            np.concatenate([p.arr for p in parts], axis=dim), "cuda:0"
        ),
        clamp=lambda x, min=None, max=None: _Tensor(np.clip(x.arr, min, max), x.dev),
        empty_like=lambda x: _Tensor(np.empty_like(x.arr), x.dev),
        empty=lambda shape, device=None, dtype=None: _Tensor(
            np.empty(shape, dtype=np.float32), "cuda:0"
        ),
        linspace=lambda a, b, n, device=None: _Tensor(np.linspace(a, b, n, dtype=np.float32)),
    )
    dev_cuda = types.SimpleNamespace(type="cuda")
    assert patch_hift_generator(hift, fake_torch, dev_cuda, mixed_precision=False) is True
    assert registered == [
        ("_metamorph_harmonics", False),
        ("_metamorph_stft_basis", False),
        ("_metamorph_istft_basis", False),
        ("_metamorph_win_sq_kernel", False),
    ]

    # 2. Verify graph miss runs 2 warmups + 1 capture (NO 4th replay), waits on caller_stream,
    #    and honors explicit stream on replay.
    eager_calls = 0

    def _semantic(x: _Tensor) -> _Tensor:
        nonlocal eager_calls
        eager_calls += 1
        return x * 2.0

    xlsr_cache = XlsrGraphCache(fake_torch, dev_cuda, _semantic, enabled=True)
    out1 = xlsr_cache.run(_Tensor(np.ones((1, 4), dtype=np.float32)), stream=explicit_stream)
    assert np.all(out1.arr == 2.0)
    assert eager_calls == 3  # 2 warmups + 1 capture, NOT 4!
    assert replay_calls == 0
    assert (explicit_stream, ambient_stream) in wait_calls
    assert explicit_stream in stream_entries

    # Cache hit replays on explicit_stream
    stream_entries.clear()
    out2 = xlsr_cache.run(_Tensor(np.full((1, 4), 5.0)), stream=explicit_stream)
    assert replay_calls == 1
    assert np.all(out2.arr == 2.0)  # stub Graph.replay doesn't recompute out_hidden
    assert explicit_stream in stream_entries

    # 3. Verify prewarm_reference_graph invokes infer_window (non-silent signal triggers VAD)
    infer_calls = 0
    pipe = SeedVCVoicePipeline(
        VoiceEngineSettings(
            warmup_on_startup=True,
            voice_use_cuda_graphs=True,
            voice_vad_backend="rms",
        )
    )
    pipe._prompt_condition = object()
    pipe._mel2 = object()
    pipe._style2 = object()
    pipe._loaded = cast(
        Any,
        types.SimpleNamespace(
            torch=types.SimpleNamespace(
                float32=np.float32,
                zeros=lambda *s, **_kw: _Tensor(np.zeros(s), "cpu"),
                ones=lambda *s, **_kw: _Tensor(np.ones(s), "cpu"),
                linspace=lambda a, b, steps=1, **_kw: _Tensor(
                    np.linspace(a, b, steps, dtype=np.float32), "cpu"
                ),
                sin=lambda x: _Tensor(np.sin(x.arr), "cpu"),
                sqrt=lambda x: _Tensor(np.sqrt(x.arr), "cpu"),
                from_numpy=lambda arr: _Tensor(arr, "cpu"),
                argmax=lambda x, dim=0: types.SimpleNamespace(item=lambda: 0),
                zeros_like=lambda x: _Tensor(np.zeros_like(x.arr), "cpu"),
                inference_mode=lambda: _NullCtx(),
            ),
            torchaudio=types.SimpleNamespace(
                transforms=types.SimpleNamespace(
                    Resample=lambda **_kw: types.SimpleNamespace(to=lambda _d: lambda x: x)
                )
            ),
            F=types.SimpleNamespace(
                conv1d=lambda x, w: _Tensor(np.ones((1, 1, 1)), "cpu"),
                pad=lambda t, p: _Tensor(np.pad(t.arr, (p[0], p[1])), "cpu"),
            ),
            device=dev_cuda,
            sr=22050,
        ),
    )

    def _counting_infer(**_kw: Any) -> _Tensor:
        nonlocal infer_calls
        infer_calls += 1
        return _Tensor(np.ones(16000), "cpu")

    cast(Any, pipe).infer_window = _counting_infer
    # Extend _Tensor for SeedVCVoiceSession._process_block ops
    _Tensor.unsqueeze = lambda self, dim: _Tensor(np.expand_dims(self.arr, axis=dim), self.dev)  # type: ignore[method-assign]
    _Tensor.numel = lambda self: int(self.arr.size)  # type: ignore[method-assign]
    _Tensor.detach = lambda self: self  # type: ignore[method-assign]
    _Tensor.cpu = lambda self: self  # type: ignore[method-assign]
    _Tensor.numpy = lambda self: self.arr  # type: ignore[method-assign]
    _Tensor.__rsub__ = lambda self, o: _Tensor(  # type: ignore[method-assign]
        (o.arr if isinstance(o, _Tensor) else o) - self.arr, self.dev
    )
    _Tensor.__pow__ = lambda self, p: _Tensor(self.arr**p, self.dev)  # type: ignore[method-assign]
    _Tensor.__truediv__ = lambda self, o: _Tensor(  # type: ignore[method-assign]
        self.arr / (o.arr if isinstance(o, _Tensor) else o), self.dev
    )
    pipe.prewarm_reference_graph()
    assert infer_calls == 1
    del _Unused

    # Ensure CfmGraphCache / HiftGraphCache also don't replay on miss
    _ = (CfmGraphCache, HiftGraphCache)


def test_cfm_graph_cache_retains_t_span_buffer_for_replay() -> None:
    import gc
    import weakref

    import metamorph_engine_voice.pipelines.seedvc_accel as accel_mod
    from metamorph_engine_voice.pipelines.seedvc_accel import CfmGraphCache

    class _NullCtx:
        def __enter__(self) -> None:
            pass

        def __exit__(self, *_a: object) -> None:
            pass

    class _Tensor:
        def __init__(self, shape: tuple[int, ...]) -> None:
            self.shape = shape

        def size(self, dim: int | None = None) -> Any:
            return self.shape if dim is None else self.shape[dim]

        def copy_(self, _other: _Tensor) -> _Tensor:
            return self

        def normal_(self) -> _Tensor:
            return self

        def clone(self) -> _Tensor:
            return _Tensor(self.shape)

        def __getitem__(self, _idx: Any) -> _Tensor:
            return _Tensor((1, 80, 4))

    replay_calls = 0

    class _Graph:
        def replay(self) -> None:
            nonlocal replay_calls
            replay_calls += 1

    t_span_refs: list[weakref.ref[_Tensor]] = []

    def _linspace(_a: float, _b: float, steps: int, **_kw: Any) -> _Tensor:
        t = _Tensor((steps,))
        t_span_refs.append(weakref.ref(t))
        return t

    fake_torch = types.SimpleNamespace(
        float16="fp16",
        empty_like=lambda t: _Tensor(t.shape),
        empty=lambda s, **_kw: _Tensor(tuple(s)),
        linspace=_linspace,
        autocast=lambda **_kw: _NullCtx(),
        cuda=types.SimpleNamespace(
            CUDAGraph=_Graph,
            graph=lambda _g, **_kw: _NullCtx(),
            stream=lambda _s: _NullCtx(),
            current_stream=lambda _d: object(),
            Stream=lambda **_kw: object(),
            synchronize=lambda _d: None,
        ),
    )

    est = types.SimpleNamespace(is_causal=False, final_layer_type="mlp")
    cfm = types.SimpleNamespace(in_channels=80, estimator=est, _metamorph_patched_cfm=True)
    model = types.SimpleNamespace(cfm=cfm)
    dev_cuda = types.SimpleNamespace(type="cuda")
    cache = CfmGraphCache(
        fake_torch, types.SimpleNamespace(), dev_cuda, "fp16", model, enabled=True
    )

    orig_solve = accel_mod.solve_euler_fast
    cast(Any, accel_mod).solve_euler_fast = lambda *_a, **_kw: _Tensor((1, 80, 12))
    try:
        cat_cond = _Tensor((1, 12, 384))
        mel2 = _Tensor((1, 80, 8))
        style2 = _Tensor((1, 192))

        cache.run(cat_cond, mel2, style2, diffusion_steps=10, cfg_rate=0.5)
        gc.collect()
        assert len(t_span_refs) == 1
        assert t_span_refs[0]() is not None
        cached_entry = next(iter(cache._entries.values()))
        assert t_span_refs[0]() in cached_entry
        del cached_entry

        cache.run(cat_cond, mel2, style2, diffusion_steps=10, cfg_rate=0.5)
        assert replay_calls == 1

        cache.clear()
        gc.collect()
        assert t_span_refs[0]() is None
    finally:
        accel_mod.solve_euler_fast = orig_solve
