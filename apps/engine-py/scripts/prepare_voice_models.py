#!/usr/bin/env python3
"""Download, prune (XLSR-L12 FP16), optimize (DiT FP16), and bake LavaSR v2 voice checkpoints."""

from __future__ import annotations

import argparse
import importlib
import shutil
import sys
from pathlib import Path
from typing import Any


def _convert_state_dict(obj: Any, target_dtype: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _convert_state_dict(v, target_dtype) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_convert_state_dict(v, target_dtype) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_convert_state_dict(v, target_dtype) for v in obj)
    if hasattr(obj, "is_floating_point") and obj.is_floating_point():
        return obj.to(dtype=target_dtype)
    return obj


def prune_xlsr(src: Path, dest: Path, *, layers: int = 12) -> None:
    """Slice `facebook/wav2vec2-xls-r-300m` to `layers` FP16 safetensors and remove `src`."""
    torch: Any = importlib.import_module("torch")
    transformers: Any = importlib.import_module("transformers")

    dest.mkdir(parents=True, exist_ok=True)
    feat_ext = transformers.Wav2Vec2FeatureExtractor.from_pretrained(
        str(src), local_files_only=True
    )
    model = transformers.Wav2Vec2Model.from_pretrained(str(src), local_files_only=True)

    orig_layers = len(model.encoder.layers)
    if orig_layers > layers:
        model.encoder.layers = model.encoder.layers[:layers]
    model.config.num_hidden_layers = min(orig_layers, layers)
    model = model.to(dtype=torch.float16).eval()
    model.config.torch_dtype = "float16"

    feat_ext.save_pretrained(str(dest))
    model.save_pretrained(str(dest), safe_serialization=True)
    if not (dest / "model.safetensors").is_file() or not (dest / "config.json").is_file():
        raise RuntimeError(f"Pruned XLSR output incomplete in {dest}")

    if src.is_dir() and src.resolve() != dest.resolve():
        shutil.rmtree(src, ignore_errors=True)


def optimize_dit_checkpoint(dit_path: Path, *, dtype: str = "float16") -> None:
    """Strip training keys from `DiT_uvit_tat_xlsr_ema.pth` and optionally cast to `dtype`."""
    if not dit_path.is_file():
        return
    torch: Any = importlib.import_module("torch")
    target_dtype = None if dtype == "keep" else getattr(torch, dtype)
    try:
        state = torch.load(str(dit_path), map_location="cpu", weights_only=False)
    except TypeError:
        state = torch.load(str(dit_path), map_location="cpu")

    has_extra_keys = isinstance(state, dict) and "net" in state and len(state) > 1
    if target_dtype is None and not has_extra_keys:
        return
    base = {"net": state["net"]} if isinstance(state, dict) and "net" in state else state
    optimized = _convert_state_dict(base, target_dtype) if target_dtype is not None else base
    tmp_path = dit_path.with_suffix(dit_path.suffix + ".tmp")
    torch.save(optimized, str(tmp_path))
    tmp_path.replace(dit_path)


def prepare_voice_models(
    dest: Path,
    *,
    dit_dtype: str = "float16",
    xlsr_layers: int = 12,
    force: bool = False,
) -> None:
    """Download Seed-VC v1 checkpoints, prune XLSR, optimize DiT (HiFT FP32), and bake LavaSR v2."""
    hf_hub: Any = importlib.import_module("huggingface_hub")
    dest.mkdir(parents=True, exist_ok=True)

    hf_hub.hf_hub_download(
        repo_id="Plachta/Seed-VC",
        filename="DiT_uvit_tat_xlsr_ema.pth",
        local_dir=str(dest),
        force_download=force,
    )
    hf_hub.hf_hub_download(
        repo_id="Plachta/Seed-VC",
        filename="config_dit_mel_seed_uvit_xlsr_tiny.yml",
        local_dir=str(dest),
        force_download=force,
    )
    hf_hub.hf_hub_download(
        repo_id="FunAudioLLM/CosyVoice-300M",
        filename="hift.pt",
        local_dir=str(dest),
        force_download=force,
    )

    xlsr_src = dest / "facebook__wav2vec2-xls-r-300m"
    xlsr_pruned = dest / f"facebook__wav2vec2-xls-r-300m-l{xlsr_layers}-fp16"
    if force or not (xlsr_pruned / "model.safetensors").is_file():
        hf_hub.snapshot_download(
            repo_id="facebook/wav2vec2-xls-r-300m",
            local_dir=str(xlsr_src),
            force_download=force,
            allow_patterns=[
                "config.json",
                "preprocessor_config.json",
                "pytorch_model.bin",
                "model.safetensors",
            ],
        )
        prune_xlsr(xlsr_src, xlsr_pruned, layers=xlsr_layers)

    lavasr_dir = dest / "lavasr"
    if force or not ((lavasr_dir / "enhancer_v2").is_dir() and (lavasr_dir / "denoiser").is_dir()):
        hf_hub.snapshot_download(
            repo_id="YatharthS/LavaSR",
            local_dir=str(lavasr_dir),
            force_download=force,
            allow_patterns=[
                "config.json",
                "denoiser/*",
                "enhancer_v2/*",
            ],
        )

    optimize_dit_checkpoint(dest / "DiT_uvit_tat_xlsr_ema.pth", dtype=dit_dtype)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("/models"))
    parser.add_argument("--dit-dtype", choices=("keep", "float16", "bfloat16"), default="float16")
    parser.add_argument("--xlsr-layers", type=int, default=12)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    if args.xlsr_layers <= 0:
        raise SystemExit("--xlsr-layers must be >= 1")
    prepare_voice_models(
        args.dest,
        dit_dtype=args.dit_dtype,
        xlsr_layers=args.xlsr_layers,
        force=args.force,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
