"""LavaSR v2 real-time bandwidth extension (48 kHz) via direct `LavaBWE`."""

from __future__ import annotations

import contextlib
import importlib
import importlib.machinery
import importlib.util
import logging
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np

from metamorph_engine.voice.dsp import resample_audio_hq

logger = logging.getLogger("metamorph_engine.voice.enhancer")

LAVASR_INPUT_SR = 16000
LAVASR_OUTPUT_SR = 48000
LAVASR_PAD_MULTIPLE = 512
LAVASR_48K_PAD_MULTIPLE = LAVASR_PAD_MULTIPLE * (LAVASR_OUTPUT_SR // LAVASR_INPUT_SR)
LAVASR_DEFAULT_CUTOFF_HZ = 8000
LAVASR_TRANSITION_BINS = 512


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


def _resolve_bwe_dir(model_dir: Path) -> Path:
    """Resolve baked `<model_dir>/lavasr/enhancer_v2` directory."""
    lavasr_dir = Path(model_dir) / "lavasr"
    for subdir in ("enhancer_v2", "enhancer"):
        candidate = lavasr_dir / subdir
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(
        f"Baked LavaSR v2 weights not found under {lavasr_dir}. "
        "Run `apps/engine-py/scripts/prepare_voice_models.py` to bake them."
    )


def _pad_to_multiple_1d(tensor: Any, multiple: int, torch_f: Any) -> tuple[Any, int]:
    """Right-pad a 1D or 2D tensor along the last dimension to a multiple of `multiple`."""
    length = int(tensor.shape[-1])
    rem = length % multiple
    if rem == 0:
        return tensor, 0
    pad = multiple - rem
    return torch_f.pad(tensor, (0, pad)), pad


def _configure_lr_refiner(bwe_model: Any, cutoff_hz: int | None, device: Any) -> int | None:
    """Configure LavaBWE's Linkwitz-Riley merge (`FastLRMerge`) to `cutoff_hz`.

    Upstream `LavaBWE` initializes `lr_refiner = FastLRMerge()` with a hardcoded 4 kHz cutoff.
    Updating `lr_refiner` explicitly preserves real Seed-VC speech up to `cutoff_hz` (8 kHz for
    HiFT) while letting Vocos synthesize only the upper harmonics.
    """
    if cutoff_hz is None:
        lr = getattr(bwe_model, "lr_refiner", None)
        existing = getattr(lr, "cutoff", None) if lr is not None else None
        return int(existing) if existing is not None else None

    clamped = max(1000, min(int(cutoff_hz), LAVASR_OUTPUT_SR // 2 - 500))
    lr = getattr(bwe_model, "lr_refiner", None)
    fast_lr_cls: Any = None
    with contextlib.suppress(ImportError):
        lr_mod = importlib.import_module("LavaSR.enhancer.linkwitz_merge")
        fast_lr_cls = getattr(lr_mod, "FastLRMerge", None)

    if callable(fast_lr_cls) and (lr is None or isinstance(lr, fast_lr_cls)):
        bwe_device = str(getattr(bwe_model, "device", device))
        bwe_model.lr_refiner = fast_lr_cls(
            sample_rate=LAVASR_OUTPUT_SR,
            cutoff=clamped,
            transition_bins=LAVASR_TRANSITION_BINS,
            device=bwe_device,
        )
        return clamped

    if lr is not None:
        if hasattr(lr, "cutoff"):
            lr.cutoff = clamped
        if hasattr(lr, "transition_bins"):
            lr.transition_bins = LAVASR_TRANSITION_BINS
        mask_cache = getattr(lr, "mask_cache", None)
        if isinstance(mask_cache, dict):
            mask_cache.clear()
    return clamped


class LavaSREnhancer:
    """GPU LavaSR v2 wrapper for real-time 48 kHz bandwidth extension (no denoiser loaded)."""

    def __init__(
        self,
        *,
        bwe_model: Any,
        torch_mod: Any,
        torchaudio_mod: Any | None,
        torch_f: Any,
        device: Any,
        input_sr: int = 22050,
        cutoff_hz: int | None = LAVASR_DEFAULT_CUTOFF_HZ,
    ) -> None:
        self._bwe_model = bwe_model
        self._torch = torch_mod
        self._torchaudio = torchaudio_mod
        self._F = torch_f
        self._device = device
        self._default_input_sr = input_sr
        self.output_sample_rate = LAVASR_OUTPUT_SR
        self._cutoff_hz = _configure_lr_refiner(bwe_model, cutoff_hz, device)

        self._resamplers_to_48k: dict[int, Any] = {}
        if torchaudio_mod is not None and input_sr != LAVASR_OUTPUT_SR:
            self._resamplers_to_48k[input_sr] = torchaudio_mod.transforms.Resample(
                orig_freq=input_sr,
                new_freq=LAVASR_OUTPUT_SR,
                dtype=torch_mod.float32,
            ).to(device)

    @property
    def cutoff_hz(self) -> int | None:
        """Configured Linkwitz-Riley crossover frequency (Hz) for BWE merging."""
        return self._cutoff_hz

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
    ) -> LavaSREnhancer:
        """Load baked LavaSR v2 `LavaBWE` weights offline from `<model_dir>/lavasr/enhancer_v2`."""
        bwe_dir = _resolve_bwe_dir(model_dir)
        ensure_lavasr_importable()
        enhancer_mod = importlib.import_module("LavaSR.enhancer.enhancer")
        bwe_cls = enhancer_mod.LavaBWE
        device_arg = str(device)
        bwe_model = bwe_cls(str(bwe_dir), device=device_arg)

        inner = getattr(bwe_model, "bwe_model", None)
        if inner is not None and callable(getattr(inner, "eval", None)):
            inner.eval()

        enhancer = cls(
            bwe_model=bwe_model,
            torch_mod=torch_mod,
            torchaudio_mod=torchaudio_mod,
            torch_f=torch_f,
            device=device,
            input_sr=input_sr,
            cutoff_hz=cutoff_hz,
        )
        logger.info(
            "Loaded baked LavaSR v2 BWE enhancer from %s on %s (cutoff=%s Hz)",
            bwe_dir,
            device_arg,
            enhancer.cutoff_hz,
        )
        return enhancer

    def _resample_to_48k_tensor(self, wav: Any, orig_sr: int) -> Any:
        if orig_sr == LAVASR_OUTPUT_SR:
            return wav
        resampler = self._resamplers_to_48k.get(orig_sr)
        if resampler is None and self._torchaudio is not None:
            resampler = self._torchaudio.transforms.Resample(
                orig_freq=orig_sr,
                new_freq=LAVASR_OUTPUT_SR,
                dtype=self._torch.float32,
            ).to(self._device)
            self._resamplers_to_48k[orig_sr] = resampler
        if resampler is not None:
            if wav.ndim == 1:
                return resampler(wav.unsqueeze(0)).squeeze(0)
            return resampler(wav)
        arr = wav.detach().cpu().numpy().astype(np.float32).reshape(-1)
        resampled = resample_audio_hq(arr, orig_sr, LAVASR_OUTPUT_SR)
        return self._torch.from_numpy(resampled).to(self._device)

    def upscale_tensor(
        self,
        wav_in: Any,
        *,
        input_sr: int | None = None,
        stream: Any = None,
    ) -> Any:
        """Upscale a padded GPU vocoder waveform (`input_sr` -> `48 kHz`) with zero extra delay."""
        del stream
        sr = input_sr if input_sr is not None else self._default_input_sr
        wav_1d = wav_in.reshape(-1).float()
        in_len = int(wav_1d.shape[0])
        if in_len == 0:
            return wav_1d

        expected_48k = round(in_len * float(LAVASR_OUTPUT_SR) / float(sr))
        wav_48k = self._resample_to_48k_tensor(wav_1d, sr)
        orig_48k_len = int(wav_48k.shape[-1])
        wav_48k_padded, _ = _pad_to_multiple_1d(wav_48k, LAVASR_48K_PAD_MULTIPLE, self._F)
        out_raw = self._bwe_model.infer(wav_48k_padded.unsqueeze(0))
        out_1d = out_raw.reshape(-1).float()
        target_len = min(int(out_1d.shape[0]), orig_48k_len)

        out_1d = out_1d[:target_len]
        if int(out_1d.shape[0]) > expected_48k:
            out_1d = out_1d[:expected_48k]
        elif int(out_1d.shape[0]) < expected_48k:
            out_1d = self._F.pad(out_1d, (0, expected_48k - int(out_1d.shape[0])))
        return out_1d

    def clear(self) -> None:
        """Release cached resamplers."""
        self._resamplers_to_48k.clear()
