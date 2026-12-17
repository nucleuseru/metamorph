"""LavaSR v2 real-time bandwidth extension (48 kHz) and one-shot reference denoiser."""

from __future__ import annotations

import contextlib
import importlib
import importlib.machinery
import importlib.util
import inspect
import logging
import sys
import types
from collections.abc import Generator
from pathlib import Path
from typing import Any, cast

import numpy as np

from metamorph_engine.voice.accel import LavaSRGraphCache
from metamorph_engine.voice.dsp import resample_audio_hq

logger = logging.getLogger("metamorph_engine.voice.enhancer")

LAVASR_INPUT_SR = 16000
LAVASR_OUTPUT_SR = 48000
LAVASR_PAD_MULTIPLE = 512
LAVASR_DEFAULT_CUTOFF_HZ = 8000
LAVASR_BATCH_THRESHOLD_SAMPLES = LAVASR_INPUT_SR * 10


def _make_shim_module(name: str, *, is_package: bool = False) -> Any:
    mod: Any = types.ModuleType(name)
    mod.__spec__ = importlib.machinery.ModuleSpec(name, loader=None, is_package=is_package)
    if is_package:
        mod.__path__ = []
    return mod


def ensure_lavasr_importable() -> None:
    """Ensure lightweight `librosa`/`soundfile`/`encodec` shims exist for tensor-only LavaSR."""
    if "librosa" not in sys.modules and importlib.util.find_spec("librosa") is None:
        librosa_mod = _make_shim_module("librosa", is_package=True)
        librosa_filters_mod = _make_shim_module("librosa.filters")
        librosa_mod.filters = librosa_filters_mod
        sys.modules["librosa"] = librosa_mod
        sys.modules["librosa.filters"] = librosa_filters_mod
    if "soundfile" not in sys.modules and importlib.util.find_spec("soundfile") is None:
        sys.modules["soundfile"] = _make_shim_module("soundfile")
    if "encodec" not in sys.modules and importlib.util.find_spec("encodec") is None:
        encodec_mod = _make_shim_module("encodec", is_package=True)

        class _UnavailableEncodecModel:
            def __init__(self, *args: object, **kwargs: object) -> None:
                raise ImportError("Install encodec to use Vocos EncodecFeatures")

        encodec_mod.EncodecModel = _UnavailableEncodecModel
        sys.modules["encodec"] = encodec_mod


@contextlib.contextmanager
def _offline_local_snapshot(local_dir: Path) -> Generator[None]:
    """Intercept `huggingface_hub.snapshot_download` when `LavaEnhance2` loads baked weights."""
    hf_hub: Any = sys.modules.get("huggingface_hub")
    if hf_hub is None:
        try:
            hf_hub = importlib.import_module("huggingface_hub")
        except ImportError:
            yield
            return

    orig_snapshot = getattr(hf_hub, "snapshot_download", None)
    if not callable(orig_snapshot):
        yield
        return

    local_str = str(local_dir)

    def _patched_snapshot(repo_id: str, *args: Any, **kwargs: Any) -> str:
        if repo_id == local_str or Path(repo_id) == local_dir:
            return local_str
        return str(orig_snapshot(repo_id, *args, **kwargs))

    hf_hub_mod: Any = cast(Any, hf_hub)
    hf_hub_mod.snapshot_download = _patched_snapshot
    # Also patch already-imported alias on LavaSR.model if present
    lavasr_model_mod: Any = cast(Any, sys.modules.get("LavaSR.model"))
    orig_model_snapshot = (
        getattr(lavasr_model_mod, "snapshot_download", None)
        if lavasr_model_mod is not None
        else None
    )
    if lavasr_model_mod is not None and callable(orig_model_snapshot):
        lavasr_model_mod.snapshot_download = _patched_snapshot
    try:
        yield
    finally:
        hf_hub_mod.snapshot_download = orig_snapshot
        if lavasr_model_mod is not None and callable(orig_model_snapshot):
            lavasr_model_mod.snapshot_download = orig_model_snapshot


def _has_baked_lavasr_weights(directory: Path) -> bool:
    """Return True when `directory` contains baked LavaSR v2 enhancer & denoiser weights."""
    if not directory.is_dir():
        return False
    has_enhancer = (directory / "enhancer_v2").is_dir() or (directory / "enhancer").is_dir()
    has_denoiser = (directory / "denoiser").is_dir()
    return has_enhancer and has_denoiser


def _pad_to_multiple_1d(tensor: Any, multiple: int, torch_f: Any) -> tuple[Any, int]:
    """Right-pad a 1D or 2D tensor along the last dimension to a multiple of `multiple`."""
    length = int(tensor.shape[-1])
    rem = length % multiple
    if rem == 0:
        return tensor, 0
    pad = multiple - rem
    return torch_f.pad(tensor, (0, pad)), pad


def _invoke_enhance(
    model: Any,
    wav_16k: Any,
    *,
    denoise: bool,
    batch: bool,
    cutoff_hz: int | None,
) -> Any:
    """Call `LavaEnhance2.enhance(...)` passing only kwargs supported by the installed version."""
    enhance_fn = model.enhance
    try:
        params = inspect.signature(enhance_fn).parameters
    except (TypeError, ValueError):
        params = {}
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    kwargs: dict[str, Any] = {}
    if has_var_kw or "denoise" in params:
        kwargs["denoise"] = denoise
    if has_var_kw or "batch" in params:
        kwargs["batch"] = batch
    if cutoff_hz is not None and (has_var_kw or "cutoff" in params):
        kwargs["cutoff"] = cutoff_hz

    inp = wav_16k.unsqueeze(0) if wav_16k.ndim == 1 else wav_16k
    out = enhance_fn(inp, **kwargs)
    return out.squeeze() if hasattr(out, "squeeze") else out


class LavaSREnhancer:
    """GPU LavaSR v2 wrapper for reference denoising and real-time 48 kHz BWE."""

    def __init__(
        self,
        *,
        model: Any,
        torch_mod: Any,
        torchaudio_mod: Any | None,
        torch_f: Any,
        device: Any,
        input_sr: int = 22050,
        cutoff_hz: int | None = LAVASR_DEFAULT_CUTOFF_HZ,
        enable_cuda_graph: bool = True,
    ) -> None:
        self._model = model
        self._torch = torch_mod
        self._torchaudio = torchaudio_mod
        self._F = torch_f
        self._device = device
        self._default_input_sr = input_sr
        self._cutoff_hz = cutoff_hz
        self.output_sample_rate = LAVASR_OUTPUT_SR

        self._resamplers_to_16k: dict[int, Any] = {}
        if torchaudio_mod is not None and input_sr != LAVASR_INPUT_SR:
            self._resamplers_to_16k[input_sr] = torchaudio_mod.transforms.Resample(
                orig_freq=input_sr,
                new_freq=LAVASR_INPUT_SR,
                dtype=torch_mod.float32,
            ).to(device)

        # Configure optional static cutoff attribute on model if exposed
        if cutoff_hz is not None and hasattr(model, "cutoff"):
            with contextlib.suppress(Exception):
                model.cutoff = cutoff_hz

        def _bwe_eager(wav_16k_2d: Any) -> Any:
            return _invoke_enhance(
                self._model,
                wav_16k_2d,
                denoise=False,
                batch=False,
                cutoff_hz=self._cutoff_hz,
            )

        self._graph_cache = LavaSRGraphCache(
            torch_mod,
            device,
            _bwe_eager,
            enabled=enable_cuda_graph,
        )

    @classmethod
    def from_pretrained(
        cls,
        *,
        model_dir: Path,
        device: Any,
        torch_mod: Any,
        torchaudio_mod: Any | None,
        torch_f: Any,
        input_sr: int = 22050,
        cutoff_hz: int | None = LAVASR_DEFAULT_CUTOFF_HZ,
        enable_cuda_graph: bool = True,
    ) -> LavaSREnhancer:
        """Load baked LavaSR v2 weights offline from `<model_dir>/lavasr`."""
        lavasr_dir = Path(model_dir) / "lavasr"
        if not _has_baked_lavasr_weights(lavasr_dir):
            raise FileNotFoundError(
                f"Baked LavaSR v2 weights not found under {lavasr_dir}. "
                "Run `apps/engine-py/scripts/prepare_voice_models.py` to bake them."
            )

        ensure_lavasr_importable()
        lavasr_mod = importlib.import_module("LavaSR.model")
        lava_cls = lavasr_mod.LavaEnhance2
        device_arg = str(device)
        with _offline_local_snapshot(lavasr_dir):
            model = lava_cls(str(lavasr_dir), device_arg)

        # Put any underlying torch submodules in eval mode
        for attr in ("bwe_model", "denoiser", "vocos", "model"):
            sub = getattr(model, attr, None)
            if sub is not None and callable(getattr(sub, "eval", None)):
                sub.eval()

        logger.info("Loaded baked LavaSR v2 enhancer from %s on %s", lavasr_dir, device_arg)
        return cls(
            model=model,
            torch_mod=torch_mod,
            torchaudio_mod=torchaudio_mod,
            torch_f=torch_f,
            device=device,
            input_sr=input_sr,
            cutoff_hz=cutoff_hz,
            enable_cuda_graph=enable_cuda_graph,
        )

    def _resample_to_16k_tensor(self, wav: Any, orig_sr: int) -> Any:
        if orig_sr == LAVASR_INPUT_SR:
            return wav
        resampler = self._resamplers_to_16k.get(orig_sr)
        if resampler is None and self._torchaudio is not None:
            resampler = self._torchaudio.transforms.Resample(
                orig_freq=orig_sr,
                new_freq=LAVASR_INPUT_SR,
                dtype=self._torch.float32,
            ).to(self._device)
            self._resamplers_to_16k[orig_sr] = resampler
        if resampler is not None:
            if wav.ndim == 1:
                return resampler(wav.unsqueeze(0)).squeeze(0)
            return resampler(wav)
        # Fallback for stubbed environments without torchaudio
        arr = wav.detach().cpu().numpy().astype(np.float32).reshape(-1)
        resampled = resample_audio_hq(arr, orig_sr, LAVASR_INPUT_SR)
        return self._torch.from_numpy(resampled).to(self._device)

    def denoise_reference(
        self,
        audio_f32: np.ndarray,
        sample_rate: int,
        *,
        stream: Any = None,
    ) -> tuple[np.ndarray, int]:
        """Run one-shot LavaSR v2 UL-UNAS denoising + restoration on a reference speaker clip."""
        arr = np.asarray(audio_f32, dtype=np.float32).reshape(-1)
        if arr.size == 0 or sample_rate <= 0:
            return arr, sample_rate

        torch = self._torch
        stream_ctx = (
            torch.cuda.stream(stream)
            if stream is not None and getattr(self._device, "type", None) == "cuda"
            else contextlib.nullcontext()
        )
        with torch.inference_mode(), stream_ctx:
            wav_in = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to(self._device)
            wav_16k = self._resample_to_16k_tensor(wav_in, sample_rate)
            orig_16k_len = int(wav_16k.shape[-1])
            if orig_16k_len == 0:
                return arr, sample_rate
            wav_16k_padded, _ = _pad_to_multiple_1d(wav_16k, LAVASR_PAD_MULTIPLE, self._F)
            use_batch = orig_16k_len > LAVASR_BATCH_THRESHOLD_SAMPLES
            enhanced = _invoke_enhance(
                self._model,
                wav_16k_padded,
                denoise=True,
                batch=use_batch,
                cutoff_hz=self._cutoff_hz,
            )
            out_1d = enhanced.reshape(-1)
            expected_48k = orig_16k_len * (LAVASR_OUTPUT_SR // LAVASR_INPUT_SR)
            if int(out_1d.shape[0]) > expected_48k:
                out_1d = out_1d[:expected_48k]
            elif int(out_1d.shape[0]) < expected_48k:
                out_1d = self._F.pad(out_1d, (0, expected_48k - int(out_1d.shape[0])))
            out_np = out_1d.detach().cpu().numpy().astype(np.float32, copy=False)

        out_np = np.nan_to_num(out_np, nan=0.0, posinf=1.0, neginf=-1.0)
        return np.clip(out_np, -1.0, 1.0).astype(np.float32, copy=False), LAVASR_OUTPUT_SR

    def upscale_tensor(
        self,
        wav_in: Any,
        *,
        input_sr: int | None = None,
        stream: Any = None,
    ) -> Any:
        """Upscale a padded GPU vocoder waveform (`input_sr` -> `48 kHz`) with zero extra delay."""
        sr = input_sr if input_sr is not None else self._default_input_sr
        wav_1d = wav_in.reshape(-1).float()
        in_len = int(wav_1d.shape[0])
        if in_len == 0:
            return wav_1d

        wav_16k = self._resample_to_16k_tensor(wav_1d, sr)
        orig_16k_len = int(wav_16k.shape[-1])
        wav_16k_padded, _ = _pad_to_multiple_1d(wav_16k, LAVASR_PAD_MULTIPLE, self._F)
        wav_16k_2d = wav_16k_padded.unsqueeze(0)

        out_raw = self._graph_cache.run(wav_16k_2d, stream=stream)
        out_1d = out_raw.reshape(-1).float()

        expected_48k = round(in_len * float(LAVASR_OUTPUT_SR) / float(sr))
        unpadded_48k = orig_16k_len * (LAVASR_OUTPUT_SR // LAVASR_INPUT_SR)
        # Keep the unpadded prefix matching `orig_16k_len`, then align to exact `expected_48k`
        target_len = min(int(out_1d.shape[0]), unpadded_48k)
        out_1d = out_1d[:target_len]
        if int(out_1d.shape[0]) > expected_48k:
            out_1d = out_1d[:expected_48k]
        elif int(out_1d.shape[0]) < expected_48k:
            out_1d = self._F.pad(out_1d, (0, expected_48k - int(out_1d.shape[0])))
        return out_1d

    def clear(self) -> None:
        """Release cached CUDA graphs."""
        self._graph_cache.clear()
