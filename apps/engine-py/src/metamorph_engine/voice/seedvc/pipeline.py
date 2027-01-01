"""Seed-VC voice cloning pipeline lifecycle, warmup, and CUDA graph pre-capture."""

from __future__ import annotations

import contextlib
import importlib
import logging
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from metamorph_engine.config import EngineSettings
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
    VOICE_BLOCK_TIME_S,
    VOICE_CFG_RATE,
    VOICE_DIFFUSION_STEPS,
    VOICE_LAVASR_CUTOFF_HZ,
    VOICE_MAX_PROMPT_LENGTH_S,
    AudioChunkIn,
    AudioSessionConfig,
    VoicePipeline,
    VoiceSession,
)
from metamorph_engine.voice.dsp import prepare_reference_audio, resample_audio_hq
from metamorph_engine.voice.enhancer import LavaSREnhancer
from metamorph_engine.voice.seedvc.loader import (
    VOICE_HIFT_LEFT_CONTEXT_S,
    VOICE_WARMUP_DIFFUSION_STEPS,
    _cast_state_to_float32,
    _ensure_dac_importable,
    _ensure_librosa_importable,
    _file_size_or_none,
    _load_seedvc_state_dict,
    _load_xlsr_model,
    _LoadedSeedVC,
    _normalize_xlsr_wave,
    _to_device_float32,
    _torch_load_compat,
)
from metamorph_engine.voice.seedvc.session import SeedVCVoiceSession

logger = logging.getLogger("metamorph_engine.voice.seedvc")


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

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if device.type == "cuda" else torch.float32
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

        enhancer = LavaSREnhancer.from_pretrained(
            model_dir=model_dir,
            device=device,
            torch_mod=torch,
            torchaudio_mod=torchaudio,
            torch_f=torch_f,
            input_sr=sr,
            cutoff_hz=VOICE_LAVASR_CUTOFF_HZ,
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
            warmup_steps = min(VOICE_WARMUP_DIFFUSION_STEPS, VOICE_DIFFUSION_STEPS)
            t_ref = np.arange(sr, dtype=np.float32) / float(sr)
            dummy_ref = (0.05 * np.sin(2.0 * np.pi * 220.0 * t_ref)).astype(np.float32)
            self.set_reference_audio(dummy_ref, sr)
            sess = self.create_session(
                AudioSessionConfig(
                    input_sample_rate=sr,
                    output_sample_rate=self._loaded.out_sr,
                    diffusion_steps=warmup_steps,
                    cfg_rate=VOICE_CFG_RATE,
                    block_time_s=VOICE_BLOCK_TIME_S,
                    vad_threshold=0.0,
                )
            )
            zc = sr // 50
            blk_len = max(1, round(VOICE_BLOCK_TIME_S * sr / zc)) * zc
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
        cleaned_ref = prepare_reference_audio(
            audio_f32,
            sample_rate,
            max_duration_s=VOICE_MAX_PROMPT_LENGTH_S,
        )
        max_samples = int(sr * VOICE_MAX_PROMPT_LENGTH_S)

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
