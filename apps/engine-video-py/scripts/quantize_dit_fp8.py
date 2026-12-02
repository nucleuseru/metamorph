#!/usr/bin/env python3
"""Offline FP8 per-channel quantization tool for JoyAI-Video-Edit DiT checkpoints."""

from __future__ import annotations

import argparse
import importlib
import os
import re
from pathlib import Path
from typing import Any

_FP8_LAYER_RE = re.compile(
    r"^(?:double_blocks\.\d+)\."
    r"(?:img_attn_qkv|img_attn_proj|img_mlp\.net\.0\.proj|img_mlp\.net\.2|"
    r"txt_attn_qkv|txt_attn_proj|txt_mlp\.net\.0\.proj|txt_mlp\.net\.2)\.weight$"
)

_FA_QMAX_W = 14.0


def _strip_known_prefixes(state_dict: dict[str, Any]) -> dict[str, Any]:
    out = state_dict
    for prefix in ("model.", "module.", "transformer."):
        if any(k.startswith(prefix) for k in out):
            out = {(k[len(prefix) :] if k.startswith(prefix) else k): v for k, v in out.items()}
    return out


def quantize_dit_state_dict(
    state_dict: dict[str, Any],
    *,
    fast_accum: bool = True,
    device: str = "cpu",
) -> tuple[dict[str, Any], dict[str, str]]:
    """Quantize double-block linear weights to per-channel E4M3 FP8 + float32 scales."""
    torch: Any = importlib.import_module("torch")

    fp8_dtype = torch.float8_e4m3fn
    fp8_max = float(torch.finfo(fp8_dtype).max)
    qmax_w = _FA_QMAX_W if fast_accum else fp8_max

    raw = state_dict.get("model", state_dict)
    raw = _strip_known_prefixes(raw)

    dev = torch.device(device)
    out: dict[str, Any] = {}
    quantized_count = 0

    for key, tensor in raw.items():
        if _FP8_LAYER_RE.match(key):
            prefix = key[: -len(".weight")]
            w_bf16 = tensor.to(device=dev, dtype=torch.bfloat16)
            w_kn = w_bf16.t().contiguous()
            absmax = w_kn.abs().amax(dim=0).to(torch.float32).clamp_min(1e-8)
            scale = absmax / qmax_w
            w_q_rm = (w_kn.float() / scale.unsqueeze(0)).clamp(-fp8_max, fp8_max).to(fp8_dtype)
            # Store transposed (N, K) row-major so .t() after load gives exact (K, N) col-major
            w_q_nk = w_q_rm.t().contiguous()
            out[f"{prefix}.weight_fp8"] = w_q_nk.cpu()
            out[f"{prefix}.weight_scale"] = scale.cpu()
            quantized_count += 1
        else:
            if tensor.is_floating_point():
                out[key] = tensor.to(dtype=torch.bfloat16).cpu().contiguous()
            else:
                out[key] = tensor.cpu().contiguous()

    metadata = {
        "metamorph_fp8_format": "1",
        "metamorph_fp8_fast_accum": "1" if fast_accum else "0",
        "metamorph_fp8_qmax_w": str(qmax_w),
        "metamorph_fp8_layers": str(quantized_count),
    }
    return out, metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Convert a bf16 JoyAI DiT .pth checkpoint into pre-quantized FP8 .safetensors."
    )
    parser.add_argument("--input", required=True, help="Path to source bf16 .pth checkpoint")
    parser.add_argument("--output", required=True, help="Output .safetensors path")
    parser.add_argument(
        "--mode",
        choices=("fast_accum", "standard"),
        default="fast_accum",
        help="Quantization range: fast_accum (QMAX_W=14.0, default) or standard (FP8_MAX=448.0)",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Compute device for quantization (default: cuda if available else cpu)",
    )
    args = parser.parse_args(argv)

    torch: Any = importlib.import_module("torch")
    save_file = importlib.import_module("safetensors.torch").save_file

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    state_dict = torch.load(
        str(input_path),
        map_location="cpu",
        weights_only=True,
        mmap="SPACE_ID" not in os.environ,
    )
    quantized, metadata = quantize_dit_state_dict(
        state_dict,
        fast_accum=(args.mode == "fast_accum"),
        device=device,
    )
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    save_file(quantized, str(tmp_path), metadata=metadata)
    tmp_path.replace(output_path)
    print(
        f"Saved FP8 DiT ({metadata['metamorph_fp8_layers']} layers, "
        f"mode={args.mode}) -> {output_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
