"""Seed-VC model loading, compatibility shims, and XLSR normalization helpers."""

from __future__ import annotations

import importlib
import importlib.machinery
import importlib.util
import logging
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np

from metamorph_engine.voice.accel import CfmGraphCache, HiftGraphCache, XlsrGraphCache
from metamorph_engine.voice.enhancer import LavaSREnhancer

logger = logging.getLogger("metamorph_engine.voice.seedvc")

VOICE_CROSSFADE_S = 0.04
VOICE_EXTRA_DIT_CONTEXT_LEFT_S = 1.0
VOICE_EXTRA_CONTEXT_RIGHT_S = 0.02
VOICE_WARMUP_DIFFUSION_STEPS = 2
VOICE_VAD_HANGOVER_S = 0.30
VOICE_VAD_RELEASE_MARGIN = 0.15
VOICE_HIFT_LEFT_CONTEXT_S = 0.35
VOICE_XLSR_NORM_STD_FLOOR = 0.03


def _normalize_xlsr_wave(
    waves: Any,
    torch_mod: Any,
    *,
    do_normalize: bool = True,
    std_floor: float = VOICE_XLSR_NORM_STD_FLOOR,
) -> Any:
    """Zero-mean unit-variance normalize 16 kHz audio with a variance floor for cold silence.

    Clamping variance at `std_floor**2` is CUDA-graph-safe, bit-for-bit identical on normal
    speech (`std >= 0.03`, ~-30.5 dBFS), and prevents amplifying quiet mic room tone when
    >95% of the sliding ring buffer is digital silence at speech onset.
    """
    x = waves.float()
    if not do_normalize:
        return x
    mean = x.mean(dim=-1, keepdim=True)
    var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
    min_var = float(std_floor) * float(std_floor)
    clamped_var = torch_mod.clamp(var, min=min_var) if min_var > 0.0 else var
    return (x - mean) / torch_mod.sqrt(clamped_var + 1e-7)


def _file_size_or_none(path: str | Path) -> int | None:
    try:
        return Path(path).stat().st_size
    except OSError:
        return None


def _has_local_hf_weights(directory: Path) -> bool:
    """Return True when a flat local HF directory contains config + non-empty weight file."""
    if not (directory / "config.json").is_file():
        return False
    for name in ("model.safetensors", "pytorch_model.bin"):
        weight_path = directory / name
        if weight_path.is_file() and (_file_size_or_none(weight_path) or 0) > 0:
            return True
    return False


def _from_pretrained_offline(
    fn: Any,
    source: str,
    *,
    torch_dtype: Any | None = None,
) -> Any:
    """Load a local HuggingFace model directory offline, handling minimal test stubs."""
    kwargs: dict[str, Any] = {"local_files_only": True}
    if torch_dtype is not None:
        kwargs["torch_dtype"] = torch_dtype
    while True:
        try:
            return fn(source, **kwargs)
        except TypeError:
            if "torch_dtype" in kwargs:
                kwargs.pop("torch_dtype")
            elif "local_files_only" in kwargs:
                kwargs.pop("local_files_only")
            else:
                raise


def _load_xlsr_model(
    transformers_mod: Any,
    *,
    model_name: str,
    model_dir: Path,
    output_layer: int | None = None,
    torch_dtype: Any | None = None,
) -> tuple[Any, Any]:
    """Load pre-baked XLSR feature extractor and encoder from `model_dir`."""
    slug = model_name.replace("/", "__")
    pruned_dir = model_dir / f"{slug}-l{output_layer}-fp16" if output_layer else None
    standard_dir = model_dir / slug

    if pruned_dir is not None and _has_local_hf_weights(pruned_dir):
        source = str(pruned_dir)
        logger.info("Loading pre-pruned XLSR checkpoint from %s (offline)", source)
    elif _has_local_hf_weights(standard_dir):
        source = str(standard_dir)
        logger.info("Loading cached XLSR checkpoint from %s (offline)", source)
    else:
        raise FileNotFoundError(f"Baked XLSR weights not found for {model_name} under {model_dir}.")

    feat_ext = _from_pretrained_offline(
        transformers_mod.Wav2Vec2FeatureExtractor.from_pretrained,
        source,
    )
    w2v = _from_pretrained_offline(
        transformers_mod.Wav2Vec2Model.from_pretrained,
        source,
        torch_dtype=torch_dtype,
    )
    return feat_ext, w2v


def _make_shim_module(name: str, *, is_package: bool = False) -> Any:
    """Create a synthetic module with a valid `__spec__` so `importlib.util.find_spec` succeeds."""
    mod: Any = types.ModuleType(name)
    mod.__spec__ = importlib.machinery.ModuleSpec(name, loader=None, is_package=is_package)
    if is_package:
        mod.__path__ = []
    return mod


def _ensure_dac_importable() -> None:
    """Provide a stub `dac.nn.quantize.VectorQuantize` when descript-audio-codec is absent.

    `vendor/seed-vc/modules/length_regulator.py` imports `VectorQuantize` at module
    import time even though `config_dit_mel_seed_uvit_xlsr_tiny.yml` keeps
    `vector_quantize: false` and never instantiates it.
    """
    if "dac.nn.quantize" in sys.modules or importlib.util.find_spec("dac") is not None:
        return

    dac_mod = _make_shim_module("dac", is_package=True)
    dac_nn_mod = _make_shim_module("dac.nn", is_package=True)
    dac_quantize_mod = _make_shim_module("dac.nn.quantize")

    class _UnavailableVectorQuantize:
        def __init__(self, *args: object, **kwargs: object) -> None:
            raise ImportError("Install descript-audio-codec to use vector_quantize=True")

    dac_quantize_mod.VectorQuantize = _UnavailableVectorQuantize
    dac_nn_mod.quantize = dac_quantize_mod
    dac_mod.nn = dac_nn_mod
    sys.modules["dac"] = dac_mod
    sys.modules["dac.nn"] = dac_nn_mod
    sys.modules["dac.nn.quantize"] = dac_quantize_mod


def _slaney_mel_filterbank(
    sr: float,
    n_fft: int,
    n_mels: int = 128,
    fmin: float = 0.0,
    fmax: float | None = None,
    htk: bool = False,
    norm: str | float | None = "slaney",
    dtype: Any = np.float32,
) -> np.ndarray:
    """Pure-NumPy Slaney mel filterbank matching `librosa.filters.mel`."""
    del htk  # Seed-VC always uses default Slaney mel scale (htk=False)
    if fmax is None:
        fmax = float(sr) / 2.0

    f_min = 0.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0

    def _hz_to_mel(freqs: np.ndarray) -> np.ndarray:
        mels = (freqs - f_min) / f_sp
        above = freqs >= min_log_hz
        mels = np.where(
            above, min_log_mel + np.log(np.maximum(freqs, 1e-12) / min_log_hz) / logstep, mels
        )
        return mels

    def _mel_to_hz(mels: np.ndarray) -> np.ndarray:
        freqs = f_min + f_sp * mels
        above = mels >= min_log_mel
        freqs = np.where(above, min_log_hz * np.exp(logstep * (mels - min_log_mel)), freqs)
        return freqs

    weights = np.zeros((n_mels, 1 + n_fft // 2), dtype=dtype)
    fftfreqs = np.fft.rfftfreq(n=n_fft, d=1.0 / float(sr))
    min_mel, max_mel = _hz_to_mel(np.array([float(fmin), float(fmax)], dtype=np.float64))
    mel_f = _mel_to_hz(np.linspace(min_mel, max_mel, n_mels + 2))

    fdiff = np.diff(mel_f)
    ramps = np.subtract.outer(mel_f, fftfreqs)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))

    if norm == "slaney":
        enorm = 2.0 / (mel_f[2 : n_mels + 2] - mel_f[:n_mels])
        weights *= enorm[:, np.newaxis]

    return weights.astype(dtype, copy=False)


def _ensure_librosa_importable() -> None:
    """Provide a pure-NumPy `librosa.filters.mel` shim unless already imported.

    `vendor/seed-vc/modules/audio.py` only imports `librosa.filters.mel`, so
    always shimming it in pure NumPy avoids importing slow or fragile system
    `librosa`, `numba`, and `llvmlite` packages.
    """
    if "librosa.filters" in sys.modules:
        return

    librosa_mod = _make_shim_module("librosa", is_package=True)
    librosa_filters_mod = _make_shim_module("librosa.filters")
    librosa_filters_mod.mel = _slaney_mel_filterbank
    librosa_mod.filters = librosa_filters_mod
    sys.modules["librosa"] = librosa_mod
    sys.modules["librosa.filters"] = librosa_filters_mod


def _cast_state_to_float32(obj: Any, torch_mod: Any) -> Any:
    """Recursively upcast half/bfloat16 checkpoint tensors to float32 before loading."""
    if isinstance(obj, dict):
        return {k: _cast_state_to_float32(v, torch_mod) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_cast_state_to_float32(v, torch_mod) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_cast_state_to_float32(v, torch_mod) for v in obj)
    if (
        hasattr(obj, "is_floating_point")
        and obj.is_floating_point()
        and getattr(obj, "dtype", None) != torch_mod.float32
    ):
        return obj.float()
    return obj


def _to_device_float32(module: Any, device: Any) -> Any:
    """Move a module to `device` and ensure all parameters/buffers are float32."""
    module = module.to(device)
    if callable(getattr(module, "float", None)):
        module = module.float()
    return module


def _torch_load_compat(torch_mod: Any, path: str) -> Any:
    """Load legacy Seed-VC checkpoints under PyTorch 2.6+ where `weights_only=True` by default."""
    try:
        return torch_mod.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch_mod.load(path, map_location="cpu")


def _load_seedvc_state_dict(model: Any, state: Any) -> None:
    """Apply loaded Seed-VC `net` state dicts onto the DiT/length-regulator modules."""
    params = state["net"]
    for key in model:
        if key not in params:
            continue
        sub_params = dict(params[key])
        for param_name in list(sub_params.keys()):
            if param_name.startswith("module."):
                sub_params[param_name[len("module.") :]] = sub_params.pop(param_name)
        model_state = model[key].state_dict()
        filtered = {
            k: v
            for k, v in sub_params.items()
            if k in model_state
            and getattr(v, "shape", None) == getattr(model_state[k], "shape", None)
        }
        model[key].load_state_dict(filtered, strict=False)
        model[key].eval()


def _load_seedvc_checkpoint(torch_mod: Any, model: Any, ckpt_path: str) -> None:
    """Load `net` state dicts from Seed-VC DiT/length-regulator checkpoints safely."""
    state = _torch_load_compat(torch_mod, ckpt_path)
    _load_seedvc_state_dict(model, state)


class _LoadedSeedVC:
    """Container for dynamically loaded Seed-VC modules and torch weights."""

    def __init__(
        self,
        *,
        torch_mod: Any,
        torchaudio_mod: Any,
        torch_f: Any,
        device: Any,
        dtype: Any,
        sr: int,
        hop_length: int,
        model: Any,
        semantic_fn: Any,
        semantic_fn_streaming: Any,
        vocoder_fn: Any,
        campplus_model: Any,
        to_mel: Any,
        xlsr_graph_cache: XlsrGraphCache,
        cfm_graph_cache: CfmGraphCache,
        hift_graph_cache: HiftGraphCache,
        enhancer: LavaSREnhancer | None = None,
    ) -> None:
        self.torch = torch_mod
        self.torchaudio = torchaudio_mod
        self.F = torch_f
        self.device = device
        self.dtype = dtype
        self.sr = sr
        self.out_sr = enhancer.output_sample_rate if enhancer is not None else sr
        self.hop_length = hop_length
        self.model = model
        self.semantic_fn = semantic_fn
        self.semantic_fn_streaming = semantic_fn_streaming
        self.vocoder_fn = vocoder_fn
        self.campplus_model = campplus_model
        self.to_mel = to_mel
        self.xlsr_graph_cache = xlsr_graph_cache
        self.cfm_graph_cache = cfm_graph_cache
        self.hift_graph_cache = hift_graph_cache
        self.enhancer = enhancer
