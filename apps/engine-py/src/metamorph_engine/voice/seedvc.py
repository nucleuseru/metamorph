"""Real-time Seed-VC voice cloning pipeline wrapper."""

from __future__ import annotations

import contextlib
import importlib
import importlib.machinery
import importlib.util
import logging
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from metamorph_engine.config import EngineSettings
from metamorph_engine.server.protocol import FrameFlags
from metamorph_engine.voice.accel import (
    CfmGraphCache,
    HiftGraphCache,
    XlsrGraphCache,
    compute_needed_hift_mel_frames,
    configure_torch_cuda_backends,
    fast_length_regulate,
    fold_all_weight_norms,
    patch_hift_generator,
    patch_seedvc_dit_and_cfm,
)
from metamorph_engine.voice.base import (
    AudioChunkIn,
    AudioChunkOut,
    AudioSessionConfig,
    VoicePipeline,
    VoiceSession,
)
from metamorph_engine.voice.dsp import (
    LightVocalPolish,
    SileroStreamingVad,
    StudioVocalChain,
    prepare_reference_audio,
    resample_audio_hq,
    soft_limit_audio,
)
from metamorph_engine.voice.enhancer import LavaSREnhancer

logger = logging.getLogger("metamorph_engine.voice.seedvc")

VOICE_BLOCK_TIME_S = 0.2
VOICE_CROSSFADE_S = 0.04
VOICE_EXTRA_CONTEXT_LEFT_S = 3.0
VOICE_EXTRA_DIT_CONTEXT_LEFT_S = 1.0
VOICE_EXTRA_CONTEXT_RIGHT_S = 0.02
VOICE_WARMUP_DIFFUSION_STEPS = 2
VOICE_MAX_PROMPT_LENGTH_S = 5.0
VOICE_DTYPE = "auto"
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
        self._rms_in_ema: float | None = None
        self._rms_out_ema: float | None = None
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
        self._vocal_chain: LightVocalPolish | StudioVocalChain | None = self._build_vocal_chain(
            config.output_sample_rate
        )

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
        extra_left_s = float(
            getattr(
                self._pipeline.settings, "voice_extra_context_left_s", VOICE_EXTRA_CONTEXT_LEFT_S
            )
        )
        self._extra_frame = max(1, round(extra_left_s * self._sr / self._zc)) * self._zc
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
        self._rms_in_ema = None
        self._rms_out_ema = None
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
            assert self._vocal_chain is not None
            if self._vocal_chain.sample_rate != self._config.output_sample_rate:
                self._vocal_chain = self._build_vocal_chain(self._config.output_sample_rate)
            else:
                self._vocal_chain.reset()

    def _build_vocal_chain(self, sample_rate: int) -> LightVocalPolish | StudioVocalChain | None:
        if not self._pipeline.settings.voice_dsp_enabled:
            return None
        mode = getattr(self._pipeline.settings, "voice_dsp_mode", "light")
        if mode == "studio":
            return StudioVocalChain(sample_rate=sample_rate)
        return LightVocalPolish(sample_rate=sample_rate)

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
            and not cfg.passthrough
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
                if self._config.passthrough or not self._pipeline.has_reference_audio:
                    infer_wav = self._passthrough_at_sola_sr()
                    if self._config.passthrough:
                        flags |= FrameFlags.PASSTHROUGH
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
                    if (
                        not self._config.passthrough
                        and self._pipeline.has_reference_audio
                        and emitted_np.size > 0
                    ):
                        if self._vocal_chain is not None:
                            emitted_np = self._vocal_chain.process(emitted_np)
                        else:
                            if not is_silent:
                                in_rms = float(np.sqrt(np.mean(np.square(block, dtype=np.float32))))
                                out_rms = float(
                                    np.sqrt(np.mean(np.square(emitted_np, dtype=np.float32)))
                                )
                                if in_rms > 1e-4 and out_rms > 1e-5:
                                    if self._rms_in_ema is None or self._rms_out_ema is None:
                                        self._rms_in_ema = in_rms
                                        self._rms_out_ema = out_rms
                                    else:
                                        alpha = 0.25
                                        self._rms_in_ema = (
                                            1.0 - alpha
                                        ) * self._rms_in_ema + alpha * in_rms
                                        self._rms_out_ema = (
                                            1.0 - alpha
                                        ) * self._rms_out_ema + alpha * out_rms
                            if self._rms_in_ema is not None and self._rms_out_ema is not None:
                                gain = float(
                                    np.clip(
                                        self._rms_in_ema / max(self._rms_out_ema, 1e-5), 0.1, 1.5
                                    )
                                )
                                emitted_np = emitted_np * gain
                            emitted_np = soft_limit_audio(emitted_np)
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
            pipeline = getattr(self, "_pipeline", None)
            settings = getattr(pipeline, "settings", None)
            prompt_max_s = float(
                getattr(settings, "voice_max_prompt_length_s", VOICE_MAX_PROMPT_LENGTH_S)
            )
            log_fn(
                "Voice block latency: avg=%.1fms max=%.1fms budget=%.0fms "
                "(steps=%d, prompt_max=%.1fs)",
                avg_ms,
                max_ms,
                budget_ms,
                self._config.diffusion_steps,
                prompt_max_s,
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


class SeedVCVoicePipeline(VoicePipeline):
    """Seed-VC v1 real-time zero-shot voice conversion pipeline."""

    def __init__(self, settings: EngineSettings) -> None:
        self.settings = settings
        self.infer_lock = threading.Lock()
        self.cuda_stream: Any | None = None
        self._loaded: _LoadedSeedVC | None = None

        # Precomputed reference speaker features
        self._prompt_condition: Any | None = None
        self._mel2: Any | None = None
        self._style2: Any | None = None

    @property
    def has_reference_audio(self) -> bool:
        return (
            self._prompt_condition is not None
            and self._mel2 is not None
            and self._style2 is not None
        )

    def require_loaded(self) -> _LoadedSeedVC:
        """Return loaded Seed-VC state or raise if warmup hasn't completed."""
        if self._loaded is None:
            raise RuntimeError("Seed-VC pipeline is not loaded; call warmup() first.")
        return self._loaded

    def warmup(self) -> None:
        if self._loaded is not None:
            return

        seed_vc_dir = self.settings.resolved_vendor_dir / "seed-vc"
        if not seed_vc_dir.is_dir():
            raise FileNotFoundError(f"vendor/seed-vc directory not found at {seed_vc_dir}")
        if str(seed_vc_dir) not in sys.path:
            sys.path.insert(0, str(seed_vc_dir))

        torch = importlib.import_module("torch")
        torchaudio = importlib.import_module("torchaudio")
        torch_f = importlib.import_module("torch.nn.functional")
        yaml = importlib.import_module("yaml")
        transformers = importlib.import_module("transformers")
        _ensure_dac_importable()
        _ensure_librosa_importable()
        commons = importlib.import_module("modules.commons")
        audio_mod = importlib.import_module("modules.audio")
        campplus_mod = importlib.import_module("modules.campplus.DTDNN")

        device = torch.device(self.settings.device if torch.cuda.is_available() else "cpu")
        if VOICE_DTYPE == "float32":
            dtype = torch.float32
        elif VOICE_DTYPE == "bfloat16":
            dtype = getattr(torch, "bfloat16", torch.float16)
        elif VOICE_DTYPE == "float16":
            dtype = torch.float16
        else:
            dtype = (
                torch.float16
                if (device.type == "cuda" and self.settings.dtype in ("float16", "bfloat16"))
                else torch.float32
            )
        if device.type == "cuda":
            self.cuda_stream = torch.cuda.Stream(device=device)
        configure_torch_cuda_backends(torch, device)

        model_dir = Path(self.settings.voice_model_dir)
        preset_cfg = seed_vc_dir / "configs" / "presets" / "config_dit_mel_seed_uvit_xlsr_tiny.yml"
        fallback_cfg = model_dir / "config_dit_mel_seed_uvit_xlsr_tiny.yml"
        if preset_cfg.is_file():
            cfg_path = str(preset_cfg)
        elif fallback_cfg.is_file():
            cfg_path = str(fallback_cfg)
        else:
            raise FileNotFoundError(f"Seed-VC config not found at {preset_cfg} or {fallback_cfg}.")

        t0 = time.monotonic()

        with open(cfg_path, encoding="utf-8") as fh:
            config = yaml.safe_load(fh)
        model_params = commons.recursive_munch(config["model_params"])
        model_params.dit_type = "DiT"
        sr = int(config["preprocess_params"]["sr"])
        hop_length = int(config["preprocess_params"]["spect_params"]["hop_length"])

        vocoder_type = model_params.vocoder.type
        if vocoder_type != "hifigan":
            raise ValueError(f"Unsupported Seed-VC vocoder type: {vocoder_type}")
        tokenizer_type = model_params.speech_tokenizer.type
        if tokenizer_type != "xlsr":
            raise ValueError(f"Unsupported Seed-VC speech tokenizer: {tokenizer_type}")

        hifigan_gen_mod = importlib.import_module("modules.hifigan.generator")
        hifigan_f0_mod = importlib.import_module("modules.hifigan.f0_predictor")
        hift_cfg_path = seed_vc_dir / "configs" / "hifigan.yml"
        with open(hift_cfg_path, encoding="utf-8") as fh:
            hift_config = yaml.safe_load(fh)

        model_name = config["model_params"]["speech_tokenizer"]["name"]
        output_layer = int(config["model_params"]["speech_tokenizer"]["output_layer"])
        xlsr_dtype = torch.float16 if device.type == "cuda" else None

        def _require_checkpoint(path: Path, label: str) -> str:
            if not path.is_file() or (_file_size_or_none(path) or 0) <= 0:
                raise FileNotFoundError(f"Baked {label} not found at {path}.")
            return str(path)

        def _load_dit_state() -> Any:
            path = _require_checkpoint(
                model_dir / "DiT_uvit_tat_xlsr_ema.pth",
                "Seed-VC DiT checkpoint",
            )
            return _torch_load_compat(torch, path)

        def _load_campplus_state() -> Any:
            local_campplus = seed_vc_dir / "campplus_cn_common.bin"
            if local_campplus.is_file() and (_file_size_or_none(local_campplus) or 0) > 0:
                return _torch_load_compat(torch, str(local_campplus))
            path = _require_checkpoint(
                model_dir / "campplus_cn_common.bin",
                "CAMPPlus speaker encoder",
            )
            return _torch_load_compat(torch, path)

        def _load_hift_state() -> Any:
            return _torch_load_compat(
                torch,
                _require_checkpoint(model_dir / "hift.pt", "HiFT vocoder checkpoint"),
            )

        def _load_xlsr_pair() -> tuple[Any, Any]:
            return _load_xlsr_model(
                transformers,
                model_name=model_name,
                model_dir=model_dir,
                output_layer=output_layer,
                torch_dtype=xlsr_dtype,
            )

        # Load CPU weights concurrently to overlap file I/O and deserialization
        with ThreadPoolExecutor(max_workers=4, thread_name_prefix="seedvc-load") as pool:
            fut_dit = pool.submit(_load_dit_state)
            fut_campplus = pool.submit(_load_campplus_state)
            fut_hift = pool.submit(_load_hift_state)
            fut_xlsr = pool.submit(_load_xlsr_pair)

            model = commons.build_model(model_params, stage="DiT")
            campplus_model = campplus_mod.CAMPPlus(feat_dim=80, embedding_size=192)
            hift_gen = hifigan_gen_mod.HiFTGenerator(
                **hift_config["hift"],
                f0_predictor=hifigan_f0_mod.ConvRNNF0Predictor(**hift_config["f0_predictor"]),
            )

            dit_state = fut_dit.result()
            campplus_state = fut_campplus.result()
            hift_state = fut_hift.result()
            feat_ext, w2v = fut_xlsr.result()

        fm_mod: Any = sys.modules.get("modules.flow_matching")
        if fm_mod is not None and hasattr(fm_mod, "tqdm"):
            fm_mod.tqdm = lambda it, *_a, **_kw: it

        _load_seedvc_state_dict(model, _cast_state_to_float32(dit_state, torch))
        for key in model:
            model[key].eval()
            model[key] = _to_device_float32(model[key], device)
        model.cfm.estimator.setup_caches(max_batch_size=1, max_seq_length=8192)

        campplus_model.load_state_dict(_cast_state_to_float32(campplus_state, torch))
        campplus_model.eval()
        campplus_model = _to_device_float32(campplus_model, device)

        fold_all_weight_norms(model.cfm, torch)
        fold_all_weight_norms(model.length_regulator, torch)
        fold_all_weight_norms(campplus_model, torch)

        hift_gen.load_state_dict(_cast_state_to_float32(hift_state, torch))
        hift_gen.eval()
        hift_gen = _to_device_float32(hift_gen, device)
        fold_all_weight_norms(hift_gen, torch)
        patch_hift_generator(hift_gen, torch, device, mixed_precision=False)
        patch_seedvc_dit_and_cfm(model, torch, torch_f)
        vocoder_fn = hift_gen

        w2v_dtype = xlsr_dtype if xlsr_dtype is not None else torch.float32
        if len(w2v.encoder.layers) > output_layer:
            w2v.encoder.layers = w2v.encoder.layers[:output_layer]
        w2v = w2v.to(device).eval()
        fold_all_weight_norms(w2v, torch)
        if w2v_dtype == torch.float16:
            w2v = w2v.half()

        do_normalize = bool(getattr(feat_ext, "do_normalize", True))

        def semantic_fn(waves_16k: Any) -> Any:
            normalized = _normalize_xlsr_wave(waves_16k, torch, do_normalize=do_normalize)
            inp = normalized.half() if w2v_dtype == torch.float16 else normalized
            with torch.no_grad():
                outputs = w2v(inp)
            return outputs.last_hidden_state.float()

        xlsr_graph_cache = XlsrGraphCache(torch, device, semantic_fn, enabled=True)
        cfm_graph_cache = CfmGraphCache(torch, torch_f, device, dtype, model, enabled=True)
        hift_graph_cache = HiftGraphCache(torch, device, vocoder_fn, enabled=True)

        def semantic_fn_streaming(waves_16k: Any) -> Any:
            return xlsr_graph_cache.run(waves_16k, stream=self.cuda_stream)

        spect_cfg = config["preprocess_params"]["spect_params"]
        mel_fn_args = {
            "n_fft": spect_cfg["n_fft"],
            "win_size": spect_cfg["win_length"],
            "hop_size": spect_cfg["hop_length"],
            "num_mels": spect_cfg["n_mels"],
            "sampling_rate": sr,
            "fmin": spect_cfg.get("fmin", 0),
            "fmax": None if spect_cfg.get("fmax", "None") == "None" else 8000,
            "center": False,
        }

        def to_mel(x: Any) -> Any:
            return audio_mod.mel_spectrogram(x, **mel_fn_args)

        enhancer: LavaSREnhancer | None = None
        if self.settings.voice_enhance:
            enhancer = LavaSREnhancer.from_pretrained(
                model_dir=model_dir,
                device=device,
                torch_mod=torch,
                torchaudio_mod=torchaudio,
                torch_f=torch_f,
                input_sr=sr,
                cutoff_hz=self.settings.voice_lavasr_cutoff_hz,
                # LavaSR's BWE merge is not CUDA-graph safe (FFT + dynamic mask cache). A failed
                # capture aborts in capture_end() before the RNG epilogue runs, leaving the default
                # CUDA generator stuck in "capturing" mode so later normal_()/randn calls fail.
                enable_cuda_graph=False,
            )

        self._loaded = _LoadedSeedVC(
            torch_mod=torch,
            torchaudio_mod=torchaudio,
            torch_f=torch_f,
            device=device,
            dtype=dtype,
            sr=sr,
            hop_length=hop_length,
            model=model,
            semantic_fn=semantic_fn,
            semantic_fn_streaming=semantic_fn_streaming,
            vocoder_fn=vocoder_fn,
            campplus_model=campplus_model,
            to_mel=to_mel,
            xlsr_graph_cache=xlsr_graph_cache,
            cfm_graph_cache=cfm_graph_cache,
            hift_graph_cache=hift_graph_cache,
            enhancer=enhancer,
        )

        # Fast warmup pass (2 steps by default) to initialize CUDA/cuBLAS/cuDNN/mel/LavaSR caches
        if self.settings.warmup_on_startup:
            warmup_steps = min(
                VOICE_WARMUP_DIFFUSION_STEPS,
                self.settings.voice_diffusion_steps,
            )
            t_ref = np.arange(sr, dtype=np.float32) / float(sr)
            dummy_ref = (0.05 * np.sin(2.0 * np.pi * 220.0 * t_ref)).astype(np.float32)
            self.set_reference_audio(dummy_ref, sr)
            block_time_s = float(getattr(self.settings, "voice_block_time_s", VOICE_BLOCK_TIME_S))
            sess = self.create_session(
                AudioSessionConfig(
                    input_sample_rate=sr,
                    output_sample_rate=self._loaded.out_sr,
                    diffusion_steps=warmup_steps,
                    cfg_rate=self.settings.voice_cfg_rate,
                    block_time_s=block_time_s,
                    vad_threshold=0.0,
                )
            )
            zc = sr // 50
            blk_len = max(1, round(block_time_s * sr / zc)) * zc
            t_blk = np.arange(blk_len, dtype=np.float32) / float(sr)
            dummy_blk = (0.05 * np.sin(2.0 * np.pi * 220.0 * t_blk)).astype(np.float32)
            sess.push_audio(
                AudioChunkIn(
                    samples=dummy_blk,
                    sample_rate=sr,
                    seq=1,
                    pts_us=0,
                )
            )
            sess.close()
            # Clear warmup dummy reference so real user audio isn't confused with warmup
            self._prompt_condition = None
            self._mel2 = None
            self._style2 = None

        logger.info("Seed-VC voice pipeline loaded and warmed up in %.1fs", time.monotonic() - t0)

    def set_reference_audio(self, audio_f32: np.ndarray, sample_rate: int) -> None:
        loaded = self.require_loaded()
        torch = loaded.torch
        torchaudio = loaded.torchaudio
        sr = loaded.sr
        max_prompt_s = float(
            getattr(self.settings, "voice_max_prompt_length_s", VOICE_MAX_PROMPT_LENGTH_S)
        )
        cleaned_ref = prepare_reference_audio(
            audio_f32,
            sample_rate,
            max_duration_s=max_prompt_s,
        )
        max_samples = int(sr * max_prompt_s)

        stream_ctx = (
            torch.cuda.stream(self.cuda_stream)
            if self.cuda_stream is not None
            else contextlib.nullcontext()
        )
        with (
            self.infer_lock,
            torch.no_grad(),
            stream_ctx,
        ):
            if (
                loaded.enhancer is not None
                and getattr(self.settings, "voice_denoise_reference", False)
                and cleaned_ref.size > 0
            ):
                cleaned_ref, sample_rate = loaded.enhancer.denoise_reference(
                    cleaned_ref,
                    sample_rate,
                    stream=self.cuda_stream,
                )
                peak = float(np.max(np.abs(cleaned_ref))) if cleaned_ref.size > 0 else 0.0
                if peak >= 0.003:
                    cleaned_ref = np.clip(cleaned_ref * (0.891 / peak), -1.0, 1.0).astype(
                        np.float32, copy=False
                    )
            if sample_rate == sr:
                ref_tensor = torch.from_numpy(
                    np.asarray(cleaned_ref[:max_samples], dtype=np.float32)
                ).to(loaded.device)
            elif torchaudio is not None:
                raw_tensor = torch.from_numpy(np.asarray(cleaned_ref, dtype=np.float32)).to(
                    loaded.device
                )
                ref_tensor = torchaudio.functional.resample(raw_tensor, sample_rate, sr)[
                    :max_samples
                ]
            else:
                resampled = resample_audio_hq(cleaned_ref, sample_rate, sr)
                ref_tensor = torch.from_numpy(resampled[:max_samples]).to(loaded.device)
            waves_16k = torchaudio.functional.resample(ref_tensor, sr, 16000)
            s_ori = loaded.semantic_fn(waves_16k.unsqueeze(0))
            feat2 = torchaudio.compliance.kaldi.fbank(
                waves_16k.unsqueeze(0),
                num_mel_bins=80,
                dither=0,
                sample_frequency=16000,
            )
            feat2 = feat2 - feat2.mean(dim=0, keepdim=True)
            style2 = loaded.campplus_model(feat2.unsqueeze(0))
            mel2 = loaded.to_mel(ref_tensor.unsqueeze(0))
            target2_lengths = torch.LongTensor([mel2.size(2)]).to(mel2.device)
            prompt_condition = loaded.model.length_regulator(
                s_ori, ylens=target2_lengths, n_quantizers=3, f0=None
            )[0]

            self._prompt_condition = prompt_condition
            self._mel2 = mel2
            self._style2 = style2

    def infer_window(
        self,
        *,
        input_wav_res: Any,
        skip_head: int,
        skip_tail: int,
        return_length: int,
        diffusion_steps: int,
        cfg_rate: float,
        ce_dit_diff_s: float,
    ) -> Any:
        """Run one causal sliding-window inference through Seed-VC."""
        loaded = self.require_loaded()
        torch = loaded.torch
        if self._prompt_condition is None or self._mel2 is None or self._style2 is None:
            raise RuntimeError("No reference audio loaded for Seed-VC.")

        s_alt = loaded.semantic_fn_streaming(input_wav_res.unsqueeze(0))
        ce_frames = int(ce_dit_diff_s * 50)
        s_alt = s_alt[:, ce_frames:]
        target_len = int(
            (skip_head + return_length + skip_tail - ce_frames)
            / 50
            * loaded.sr
            // loaded.hop_length
        )
        cond = fast_length_regulate(
            loaded.model.length_regulator,
            s_alt,
            target_len,
            torch,
            loaded.F,
        )
        cat_cond = torch.cat([self._prompt_condition, cond], dim=1)

        if getattr(loaded.device, "type", None) == "cuda":
            vc_target = loaded.cfm_graph_cache.run(
                cat_cond,
                self._mel2,
                self._style2,
                diffusion_steps=diffusion_steps,
                cfg_rate=cfg_rate,
                stream=self.cuda_stream,
            )
        else:
            with torch.autocast(device_type=loaded.device.type, dtype=loaded.dtype):
                vc_target = loaded.model.cfm.inference(
                    cat_cond,
                    torch.LongTensor([cat_cond.size(1)]).to(self._mel2.device),
                    self._mel2,
                    self._style2,
                    None,
                    n_timesteps=diffusion_steps,
                    inference_cfg_rate=cfg_rate,
                )
                vc_target = vc_target[:, :, self._mel2.size(-1) :]

        output_len = return_length * loaded.sr // 50
        tail_len = skip_tail * loaded.sr // 50
        needed_mel_frames = compute_needed_hift_mel_frames(
            output_len=output_len,
            tail_len=tail_len,
            sr=loaded.sr,
            hop_length=loaded.hop_length,
            left_context_s=VOICE_HIFT_LEFT_CONTEXT_S,
        )
        if vc_target.size(-1) > needed_mel_frames:
            vc_target = vc_target[:, :, -needed_mel_frames:]

        # Keep HiFT call boundary outside autocast; patched HiFT handles conv bf16 internally.
        if (
            getattr(loaded.vocoder_fn, "_metamorph_patched_hift", False)
            and getattr(loaded.device, "type", None) == "cuda"
        ):
            vc_wave = loaded.hift_graph_cache.run(vc_target.float(), stream=self.cuda_stream)
        else:
            vc_wave = loaded.vocoder_fn(vc_target.float()).squeeze()

        if loaded.enhancer is not None:
            vc_wave = loaded.enhancer.upscale_tensor(
                vc_wave,
                input_sr=loaded.sr,
                stream=self.cuda_stream,
            )
            out_sr = loaded.enhancer.output_sample_rate
        else:
            out_sr = loaded.sr

        output_len_out = return_length * out_sr // 50
        tail_len_out = skip_tail * out_sr // 50
        end_idx = -tail_len_out if tail_len_out > 0 else None
        return vc_wave[-output_len_out - tail_len_out : end_idx]

    def create_session(self, config: AudioSessionConfig) -> VoiceSession:
        return SeedVCVoiceSession(self, config)

    def close(self) -> None:
        if self._loaded is not None:
            self._loaded.xlsr_graph_cache.clear()
            self._loaded.cfm_graph_cache.clear()
            self._loaded.hift_graph_cache.clear()
            if self._loaded.enhancer is not None:
                self._loaded.enhancer.clear()
        self._prompt_condition = None
        self._mel2 = None
        self._style2 = None
        self._loaded = None
