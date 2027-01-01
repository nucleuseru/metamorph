"""Low-RAM DiT checkpoint loading hook for JoyAI-Video-Edit."""

from __future__ import annotations

import functools
import gc
import importlib
import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger("metamorph_engine.video.accel")


def _load_pth_dit_low_ram(
    cfg: Any,
    device_obj: Any,
    *,
    models_mod: Any,
    torch_mod: Any,
) -> Any:
    """Load a `.pth` DiT via `meta` + `assign=True` so mmap pages are never duplicated in RAM."""
    pipe_mod: Any = importlib.import_module("xvideo.models.pipeline")

    logger.info("Loading DiT checkpoint (zero-copy meta+assign): %s", cfg.dit_ckpt)
    mmap_ok = "SPACE_ID" not in os.environ
    try:
        raw = torch_mod.load(cfg.dit_ckpt, map_location="cpu", weights_only=True, mmap=mmap_ok)
    except TypeError:
        raw = torch_mod.load(cfg.dit_ckpt, map_location="cpu", weights_only=True)

    state_dict = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
    del raw

    for prefix in ("model.", "module.", "transformer."):
        if any(k.startswith(prefix) for k in state_dict):
            state_dict = {
                (k[len(prefix) :] if k.startswith(prefix) else k): v for k, v in state_dict.items()
            }

    dtype = pipe_mod.PRECISION_TO_TYPE[cfg.dit_precision]
    with torch_mod.device("meta"):
        model = models_mod.Transformer3DModel(
            dtype=dtype, device="meta", **models_mod._arch_params(cfg.dit_arch_config)
        )

    load_state_dict: dict[str, Any] = {}
    for k, v in state_dict.items():
        if (
            k == "img_in.weight"
            and hasattr(model, "img_in")
            and model.img_in.weight.shape != v.shape
        ):
            logger.info("Inflate %s from %s to %s", k, v.shape, model.img_in.weight.shape)
            v = v.reshape_as(v.new_zeros(model.img_in.weight.shape))
        load_state_dict[k] = v
    del state_dict

    missing_keys, unexpected_keys = model.load_state_dict(load_state_dict, strict=True, assign=True)
    del load_state_dict
    if missing_keys:
        logger.warning("Missing keys when loading DiT: %s", list(missing_keys)[:20])
    if unexpected_keys:
        logger.warning("Unexpected keys when loading DiT: %s", list(unexpected_keys)[:20])

    model = model.to(device=device_obj, dtype=dtype)
    gc.collect()

    if hasattr(model, "requires_grad_"):
        model.requires_grad_(False)
    return model.eval()


def _patch_load_dit(torch_mod: Any) -> None:
    """Hook `xvideo.models.models.load_dit` for low-RAM `.pth` loading."""
    try:
        models_mod: Any = importlib.import_module("xvideo.models.models")
    except Exception:
        return
    if getattr(models_mod, "_metamorph_patched", False) or not hasattr(models_mod, "load_dit"):
        return

    orig_load_dit = models_mod.load_dit

    @functools.wraps(orig_load_dit)
    def _fast_load_dit(cfg: Any, device: Any) -> Any:
        ckpt = getattr(cfg, "dit_ckpt", None)
        if isinstance(ckpt, str) and Path(ckpt).is_file():
            return _load_pth_dit_low_ram(
                cfg, torch_mod.device(device), models_mod=models_mod, torch_mod=torch_mod
            )
        return orig_load_dit(cfg, device)

    models_mod.load_dit = _fast_load_dit
    models_mod._metamorph_patched = True

    stream_mod: Any = importlib.import_module("xvideo.serving.joyomni_streaming")
    if hasattr(stream_mod, "load_dit"):
        stream_mod.load_dit = _fast_load_dit
