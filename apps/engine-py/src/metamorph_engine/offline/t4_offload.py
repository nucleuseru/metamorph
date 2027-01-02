"""Colab T4 / low-VRAM 3-tier INT8 weight-only + CPU-INT8 KV cache + SSD disk-offloading hooks.

Allows the 15.5B JoyAI-Video-Edit DiT + 7B MiMo-VL text encoder + xVAE to run cleanly at
native 720p (720x1248 or 1248x720) @ 24 FPS on a 15 GB Tesla T4 (sm_75, 12 GB host RAM)
without modifying `vendor/`:
  - MiMo-VL-7B: disk-offloaded via `accelerate`, encodes prompt with anchor frame, then unloaded.
  - DiT (40 MMDoubleStreamBlocks): per-channel symmetric INT8 weight-only split across
    8 GPU VRAM blocks (~3.1 GiB) + 12 CPU RAM blocks (~4.65 GiB) + 20 SSD disk blocks (~7.7 GiB)
    with 1-block-ahead async prefetch.
  - 40-layer KV cache: stored in CPU RAM as per-head INT8 (~0.15 GiB VRAM instead of ~10 GiB).
  - Kernels: bit-exact pure-PyTorch `sgl_fused_ops` + autocast-disabled `fp16` Turing Tensor Core
    Linear & contiguous `SDPBackend.EFFICIENT_ATTENTION`.
"""

from __future__ import annotations

import contextlib
import gc
import hashlib
import importlib
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from PIL import Image

logger = logging.getLogger("metamorph_engine.offline.t4_offload")

DEFAULT_GPU_BLOCKS = 8
DEFAULT_CPU_BLOCKS = 12


def should_use_t4_disk_offload() -> bool:
    """Return True when the active CUDA GPU requires low-VRAM/T4 disk offloading."""
    override = os.environ.get("OFFLINE_FORCE_DISK_OFFLOAD", "").strip().lower()
    if override in {"1", "true", "yes"}:
        return True
    if override in {"0", "false", "no"}:
        return False
    try:
        torch = importlib.import_module("torch")
        if not torch.cuda.is_available():
            return False
        cap = torch.cuda.get_device_capability(0)
        total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        return cap < (8, 0) or total_gb < 40.0
    except Exception:
        return False


def _prompt_cache_key(formatted_prompt: str, anchor_rgb: Image.Image) -> str:
    h = hashlib.sha256()
    h.update(formatted_prompt.encode("utf-8"))
    thumb = anchor_rgb.resize((64, 64))
    h.update(thumb.tobytes())
    return h.hexdigest()[:24]


def preencode_prompt_with_disk_offload(
    *,
    prompt: str,
    anchor_rgb: Image.Image,
    vendor_dir: Path,
    text_encoder_ckpt: str,
    offload_dir: Path,
) -> tuple[str, tuple[Any, Any]]:
    """Encode a single JoyAI prompt with disk-offloaded MiMo-VL-7B, then completely unload it."""
    torch = importlib.import_module("torch")
    nn = torch.nn

    deploy_dir = vendor_dir / "JoyAI-Video-Edit" / "deploy"
    if str(deploy_dir) not in sys.path:
        sys.path.insert(0, str(deploy_dir))

    formatted = f"<|im_start|>user\n<image>\n{prompt}<|im_end|>\n"
    cache_dir = offload_dir / "prompt_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{_prompt_cache_key(formatted, anchor_rgb)}.pt"
    if cache_file.is_file():
        logger.info("Reusing cached MiMo-VL-7B prompt embeddings from %s", cache_file.name)
        loaded = torch.load(cache_file, map_location="cpu", weights_only=True)
        return formatted, (loaded["emb"], loaded["mask"])

    transformers = importlib.import_module("transformers")
    cfg_mod = importlib.import_module("xvideo.config")
    pipe_mod = importlib.import_module("xvideo.models.pipeline")

    te_offload = offload_dir / "text_encoder"
    te_offload.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    logger.info("Encoding prompt via disk-offloaded MiMo-VL-7B (%s)...", te_offload)

    model = transformers.Qwen2_5_VLForConditionalGeneration.from_pretrained(
        text_encoder_ckpt,
        dtype=torch.bfloat16,
        local_files_only=True,
        attn_implementation="sdpa",
        device_map="auto",
        max_memory={0: "4GiB", "cpu": "3GiB"},
        offload_folder=str(te_offload),
        offload_state_dict=True,
        low_cpu_mem_usage=True,
    )
    model.lm_head = nn.Identity()
    model = model.eval().requires_grad_(False)
    tokenizer = transformers.Qwen2Tokenizer.from_pretrained(
        text_encoder_ckpt, local_files_only=True
    )

    class _DummyVae(nn.Module):  # type: ignore[misc]
        ffactor_spatial = 8
        ffactor_temporal = 4

    cfg = cfg_mod.ExpConfig(
        text_encoder_arch_config={"params": {"text_encoder_ckpt": text_encoder_ckpt}},
    )
    dummy_pipe = pipe_mod.Pipeline(
        vae=_DummyVae(),
        tokenizer=tokenizer,
        text_encoder=model,
        transformer=nn.Identity(),
        scheduler=nn.Identity(),
        args=cfg,
    )

    with torch.no_grad():
        emb, mask = dummy_pipe.encode_prompt(
            prompt=[formatted],
            images=[anchor_rgb],
            device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
            num_videos_per_prompt=1,
            max_sequence_length=int(cfg.text_token_max_length),
            template_type="video",
        )
        pair = (emb.detach().cpu(), mask.detach().cpu())

    torch.save({"emb": pair[0], "mask": pair[1]}, cache_file)
    del dummy_pipe, model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    logger.info("Encoded prompt & unloaded MiMo-VL-7B in %.1fs", time.perf_counter() - t0)
    return formatted, pair


def install_t4_disk_offload_hooks(
    *,
    vendor_dir: Path,
    offload_dir: Path,
    prompt_cache: dict[str, tuple[Any, Any]],
    gpu_blocks: int = DEFAULT_GPU_BLOCKS,
    cpu_blocks: int = DEFAULT_CPU_BLOCKS,
) -> None:
    """Install T4 disk-offload + INT8 DiT + CPU-INT8 KV cache + fp16 SDPA hooks idempotently."""
    torch: Any = importlib.import_module("torch")
    nn = torch.nn
    torch_f = torch.nn.functional
    sdp_mod: Any = importlib.import_module("torch.nn.attention")

    os.environ["JOYOMNI_PE_BACKEND"] = "none"
    os.environ["JOYOMNI_FP8_IMG"] = "0"
    os.environ["JOYOMNI_FP8_TXT"] = "0"
    os.environ["JOYOMNI_CUDA_GRAPH"] = "0"
    os.environ["JOYOMNI_FA4_ATTN"] = "0"
    os.environ["JOYOMNI_SAGE_ATTN"] = "0"
    os.environ["JOYOMNI_LOW_VRAM"] = "1"
    os.environ["JOYOMNI_TE_OFFLOAD"] = "1"
    os.environ["JOYOMNI_TE_PIN"] = "0"
    os.environ["JOYOMNI_SKIP_LOAD_WARMUP"] = "1"

    deploy_dir = vendor_dir / "JoyAI-Video-Edit" / "deploy"
    if str(deploy_dir) not in sys.path:
        sys.path.insert(0, str(deploy_dir))

    from metamorph_engine.video import cache as video_cache
    from metamorph_engine.video.accel import loader as accel_loader

    video_cache_mod: Any = video_cache
    accel_loader_mod: Any = accel_loader

    def _no_compile_mode(**_kw: Any) -> str:
        return "none"

    video_cache_mod._resolve_video_compile_mode = _no_compile_mode

    models_mod: Any = importlib.import_module("xvideo.models.models")
    stream_mod: Any = importlib.import_module("xvideo.serving.joyomni_streaming")
    pipe_mod: Any = importlib.import_module("xvideo.models.pipeline")
    dit_mod: Any = importlib.import_module("xvideo.models.dit.dit")
    sgl_mod: Any = importlib.import_module("xvideo.models.dit.sgl_fused_ops")

    dit_int8_dir = offload_dir / "dit_int8"

    class _Int8Linear(nn.Module):  # type: ignore[misc]
        def __init__(self, qweight: Any, scale: Any, bias: Any | None = None) -> None:
            super().__init__()
            self.register_buffer("qweight", qweight)
            self.register_buffer("scale", scale)
            if bias is not None:
                self.register_buffer("bias", bias)
            else:
                self.bias = None

        @classmethod
        def from_linear(cls, lin: Any, *, compute_device: Any) -> _Int8Linear:
            with torch.no_grad():
                w = lin.weight.data.to(device=compute_device, dtype=torch.float32)
                scale = (w.abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-8)
                q = torch.round(w / scale).clamp(-127, 127).to(torch.int8)
                scale_fp16 = scale.to(torch.float16)
                bias_fp16 = (
                    lin.bias.data.to(device=compute_device, dtype=torch.float16).contiguous()
                    if lin.bias is not None
                    else None
                )
                return cls(q.contiguous(), scale_fp16.contiguous(), bias_fp16)

        def forward(self, x: Any) -> Any:
            orig_dtype = x.dtype
            with torch.amp.autocast("cuda", enabled=False):
                w_fp16 = self.qweight.to(torch.float16) * self.scale
                out = torch_f.linear(x.to(torch.float16), w_fp16, self.bias)
            return out.to(orig_dtype)

    def _quantize_block_linears(block: Any, *, compute_device: Any) -> None:
        for name, child in list(block.named_children()):
            if isinstance(child, nn.Linear):
                setattr(block, name, _Int8Linear.from_linear(child, compute_device=compute_device))
            else:
                _quantize_block_linears(child, compute_device=compute_device)

    def _replace_with_empty_int8(mod: Any) -> None:
        for cname, child in list(mod.named_children()):
            if isinstance(child, nn.Linear):
                has_b = child.bias is not None
                setattr(
                    mod,
                    cname,
                    _Int8Linear(
                        torch.empty(0, dtype=torch.int8),
                        torch.empty(0, dtype=torch.float16),
                        torch.empty(0, dtype=torch.float16) if has_b else None,
                    ),
                )
            else:
                _replace_with_empty_int8(child)

    # 1) Pure-PyTorch bit-exact fallbacks for joyomni_ops
    def _pt_rmsnorm_qk_bf16(x: Any, weight: Any, eps: float = 1e-6) -> Any:
        xf = x.float()
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        return (xf * inv_rms * weight.float()).to(x.dtype)

    def _pt_fused_layernorm_modulate(
        x: Any,
        shift: Any,
        scale: Any,
        *,
        weight: Any | None = None,
        bias: Any | None = None,
        eps: float = 1e-6,
    ) -> Any:
        normed = torch_f.layer_norm(
            x.float(),
            (x.shape[-1],),
            weight.float() if weight is not None else None,
            bias.float() if bias is not None else None,
            eps,
        )
        if scale.dim() == 2:
            scale = scale.unsqueeze(1)
            shift = shift.unsqueeze(1)
        return (normed * (1.0 + scale.float()) + shift.float()).to(x.dtype)

    def _pt_fused_qk_norm_rope_3d(
        q: Any,
        k: Any,
        q_norm_weight: Any,
        k_norm_weight: Any,
        freqs_cis: tuple[Any, Any],
        *,
        eps: float = 1e-6,
    ) -> tuple[Any, Any]:
        qf = q.float()
        kf = k.float()
        qf = qf * torch.rsqrt(qf.pow(2).mean(dim=-1, keepdim=True) + eps) * q_norm_weight.float()
        kf = kf * torch.rsqrt(kf.pow(2).mean(dim=-1, keepdim=True) + eps) * k_norm_weight.float()

        cos, sin = freqs_cis
        cos = cos.to(device=q.device, dtype=torch.float32)
        sin = sin.to(device=q.device, dtype=torch.float32)
        while cos.dim() > 2:
            cos = cos.squeeze(0)
            sin = sin.squeeze(0)
        if cos.shape[-1] == q.shape[-1]:
            cos = cos[..., ::2]
            sin = sin[..., ::2]
        cos = cos.unsqueeze(0).unsqueeze(2)
        sin = sin.unsqueeze(0).unsqueeze(2)

        def _apply_rope(t: Any) -> Any:
            t_even = t[..., 0::2]
            t_odd = t[..., 1::2]
            return torch.stack(
                (t_even * cos - t_odd * sin, t_even * sin + t_odd * cos), dim=-1
            ).flatten(-2)

        return _apply_rope(qf).to(q.dtype), _apply_rope(kf).to(k.dtype)

    sgl_mod._try_import = lambda: True
    sgl_mod.available = lambda: True
    sgl_mod.fused_layernorm_modulate = _pt_fused_layernorm_modulate
    sgl_mod.fused_qk_norm_rope_3d = _pt_fused_qk_norm_rope_3d
    sgl_mod.rmsnorm_qk_bf16 = _pt_rmsnorm_qk_bf16
    sgl_mod._metamorph_patched = True
    dit_mod._metamorph_patched = True

    # 2) Turing fp16 Memory-Efficient SDPA (autocast disabled to avoid outer bf16 override)
    def _t4_sdpa_attention(query: Any, key: Any, value: Any) -> Any:
        orig_dtype = query.dtype
        with torch.amp.autocast("cuda", enabled=False):
            q = query.transpose(1, 2).to(torch.float16).contiguous()
            k = key.transpose(1, 2).to(torch.float16).contiguous()
            v = value.transpose(1, 2).to(torch.float16).contiguous()
            with sdp_mod.sdpa_kernel([sdp_mod.SDPBackend.EFFICIENT_ATTENTION]):
                out = torch_f.scaled_dot_product_attention(q, k, v, is_causal=False)
        return out.transpose(1, 2).to(orig_dtype)

    dit_mod._sdpa_attention = _t4_sdpa_attention

    # 3) CPU-RAM INT8 KV cache offload (saves ~10 GiB VRAM across 40 layers)
    def _quant_kv_to_cpu(t: Any) -> tuple[Any, Any]:
        tf = t.detach().float()
        scale = (tf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-8)
        q = torch.round(tf / scale).clamp(-127, 127).to(torch.int8)
        return q.cpu(), scale.to(torch.float16).cpu()

    def _dequant_kv_to_gpu(q_cpu: Any, s_cpu: Any, *, device: Any, dtype: Any) -> Any:
        return (q_cpu.to(device=device, dtype=torch.float16) * s_cpu.to(device=device)).to(
            dtype=dtype
        )

    def _offloaded_write_layer_kv_cache(
        self: Any, layer_idx: int | None, key: Any, value: Any
    ) -> None:
        scope_store = self._get_cache_scope_store()
        if scope_store is None or layer_idx is None or self._kv_cache_chunk_id is None:
            return
        chunk_store = scope_store.setdefault(self._kv_cache_chunk_id, {})
        kq, ks = _quant_kv_to_cpu(key)
        vq, vs = _quant_kv_to_cpu(value)
        chunk_store[layer_idx] = {
            "key_q": kq,
            "key_s": ks,
            "val_q": vq,
            "val_s": vs,
            "pre_rope": bool(self._kv_cache_pre_rope),
        }
        self._kv_cache_generation += 1

    def _offloaded_assemble_layer_kv_cache(
        self: Any,
        layer_idx: int | None,
        *,
        device: Any,
        dtype: Any,
        cached_freqs_cis: tuple[Any, Any] | None,
    ) -> tuple[Any | None, Any | None]:
        entries = self._read_layer_kv_cache(layer_idx)
        keys: list[Any] = []
        values: list[Any] = []
        pre_rope_offset = 0
        for entry in entries:
            if entry is None:
                continue
            if "key_q" in entry:
                key = _dequant_kv_to_gpu(entry["key_q"], entry["key_s"], device=device, dtype=dtype)
                value = _dequant_kv_to_gpu(
                    entry["val_q"], entry["val_s"], device=device, dtype=dtype
                )
            else:
                key = entry.get("key")
                value = entry.get("value")
                if key is None or value is None:
                    continue
                key = key.to(device=device, dtype=dtype)
                value = value.to(device=device, dtype=dtype)
            if entry.get("pre_rope", False) and cached_freqs_cis is not None:
                cos_all, sin_all = cached_freqs_cis
                seg_len = key.shape[1]
                cos_seg = cos_all[..., pre_rope_offset : pre_rope_offset + seg_len, :]
                sin_seg = sin_all[..., pre_rope_offset : pre_rope_offset + seg_len, :]
                key = dit_mod.apply_rotary_emb(key, (cos_seg, sin_seg))
                pre_rope_offset += seg_len
            keys.append(key)
            values.append(value)
        if not keys:
            return None, None
        return torch.cat(keys, dim=1), torch.cat(values, dim=1)

    dit_mod.Transformer3DModel._write_layer_kv_cache = _offloaded_write_layer_kv_cache
    dit_mod.Transformer3DModel._assemble_layer_kv_cache_cached = _offloaded_assemble_layer_kv_cache

    # 4) Pre-encoded prompt lookup (MiMo-VL-7B unloaded before DiT runs)
    def _stub_load_text_encoder(
        text_encoder_ckpt: str,
        device: Any = None,
        torch_dtype: Any = None,
        cpu_offload: bool = False,
    ) -> tuple[Any, Any]:
        del device, torch_dtype, cpu_offload
        tokenizer = models_mod.Qwen2Tokenizer.from_pretrained(
            text_encoder_ckpt, local_files_only=True
        )
        return tokenizer, nn.Identity()

    models_mod.load_text_encoder = _stub_load_text_encoder

    orig_encode_prompt = pipe_mod.Pipeline.encode_prompt

    def _cached_encode_prompt(self: Any, prompt: Any, *args: Any, **kwargs: Any) -> Any:
        key = prompt[0] if isinstance(prompt, list) else str(prompt)
        if key in prompt_cache:
            emb, mask = prompt_cache[key]
            dev = kwargs.get("device") or torch.device("cuda")
            return emb.to(device=dev), mask.to(device=dev)
        return orig_encode_prompt(self, prompt, *args, **kwargs)

    pipe_mod.Pipeline.encode_prompt = _cached_encode_prompt

    # 5) 3-Tier INT8 + Disk-Offloaded DiT loader
    def _int8_disk_offload_load_dit(cfg: Any, device: Any) -> Any:
        device_obj = torch.device(device)
        ckpt = cfg.dit_ckpt
        dtype = pipe_mod.PRECISION_TO_TYPE[cfg.dit_precision]
        dit_int8_dir.mkdir(parents=True, exist_ok=True)
        t_start = time.perf_counter()

        raw = torch.load(ckpt, map_location="cpu", weights_only=True, mmap=True)
        state_dict = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
        del raw

        for prefix in ("model.", "module.", "transformer."):
            if any(k.startswith(prefix) for k in state_dict):
                state_dict = {
                    (k[len(prefix) :] if k.startswith(prefix) else k): v
                    for k, v in state_dict.items()
                }

        with torch.device("meta"):
            model = models_mod.Transformer3DModel(
                dtype=dtype, device="meta", **models_mod._arch_params(cfg.dit_arch_config)
            )

        load_sd: dict[str, Any] = {}
        for k, v in state_dict.items():
            if (
                k == "img_in.weight"
                and hasattr(model, "img_in")
                and model.img_in.weight.shape != v.shape
            ):
                v = v.reshape_as(v.new_zeros(model.img_in.weight.shape))
            load_sd[k] = v
        del state_dict

        model.load_state_dict(load_sd, strict=True, assign=True)
        del load_sd
        model.requires_grad_(False)
        model.eval()

        for name, child in model.named_children():
            if name == "double_blocks":
                continue
            child.to(device=device_obj, dtype=dtype)

        dit_fd = os.open(ckpt, os.O_RDONLY)
        num_blocks = len(model.double_blocks)
        cpu_end = min(num_blocks, gpu_blocks + cpu_blocks)
        io_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dit-disk-prefetch")
        prefetch_state: dict[str, Any] = {"idx": None, "fut": None}

        def _load_disk_sd(b_idx: int) -> dict[str, Any]:
            return torch.load(
                dit_int8_dir / f"block_{b_idx:02d}.pt", map_location="cpu", weights_only=True
            )

        def _schedule_prefetch(next_idx: int) -> None:
            if cpu_end <= next_idx < num_blocks:
                prefetch_state["idx"] = next_idx
                prefetch_state["fut"] = io_pool.submit(_load_disk_sd, next_idx)

        for idx, block in enumerate(model.double_blocks):
            disk_path = dit_int8_dir / f"block_{idx:02d}.pt"
            if idx < gpu_blocks:
                _quantize_block_linears(block, compute_device=device_obj)
                block.to(device=device_obj)
            elif idx < cpu_end:
                _quantize_block_linears(block, compute_device=device_obj)
                block.to(device="cpu")
                cpu_params = {n: p.data for n, p in block.named_parameters()}
                cpu_bufs = {n: b.data for n, b in block.named_buffers()}
                trigger_disk = idx == cpu_end - 1

                def _make_cpu_hooks(
                    p_map: dict[str, Any], b_map: dict[str, Any], kick_disk: bool
                ) -> tuple[Any, Any]:
                    def _pre(mod: Any, _inp: Any) -> None:
                        if kick_disk:
                            _schedule_prefetch(cpu_end)
                        for n, p in mod.named_parameters():
                            p.data = p_map[n].to(device=device_obj, non_blocking=True)
                        for n, b in mod.named_buffers():
                            b.data = b_map[n].to(device=device_obj, non_blocking=True)

                    def _post(mod: Any, _inp: Any, _out: Any) -> None:
                        for n, p in mod.named_parameters():
                            p.data = p_map[n]
                        for n, b in mod.named_buffers():
                            b.data = b_map[n]

                    return _pre, _post

                pre_h, post_h = _make_cpu_hooks(cpu_params, cpu_bufs, trigger_disk)
                block.register_forward_pre_hook(pre_h)
                block.register_forward_hook(post_h)
            else:
                if not disk_path.is_file():
                    _quantize_block_linears(block, compute_device=device_obj)
                    block.to(device="cpu")
                    torch.save(block.state_dict(), disk_path)
                else:
                    _replace_with_empty_int8(block)

                empty_params = {
                    n: torch.empty(0, dtype=p.dtype) for n, p in block.named_parameters()
                }
                empty_bufs = {n: torch.empty(0, dtype=b.dtype) for n, b in block.named_buffers()}
                for n, p in block.named_parameters():
                    p.data = empty_params[n]
                for n, b in block.named_buffers():
                    b.data = empty_bufs[n]

                def _make_disk_hooks(
                    b_idx: int, ep: dict[str, Any], eb: dict[str, Any]
                ) -> tuple[Any, Any]:
                    def _pre(mod: Any, _inp: Any) -> None:
                        if prefetch_state["idx"] == b_idx and prefetch_state["fut"] is not None:
                            sd = prefetch_state["fut"].result()
                            prefetch_state["idx"] = None
                            prefetch_state["fut"] = None
                        else:
                            sd = _load_disk_sd(b_idx)
                        _schedule_prefetch(b_idx + 1)
                        for n, p in mod.named_parameters():
                            p.data = sd[n].to(device=device_obj, non_blocking=True)
                        for n, b in mod.named_buffers():
                            b.data = sd[n].to(device=device_obj, non_blocking=True)
                        del sd

                    def _post(mod: Any, _inp: Any, _out: Any) -> None:
                        for n, p in mod.named_parameters():
                            p.data = ep[n]
                        for n, b in mod.named_buffers():
                            b.data = eb[n]

                    return _pre, _post

                pre_h, post_h = _make_disk_hooks(idx, empty_params, empty_bufs)
                block.register_forward_pre_hook(pre_h)
                block.register_forward_hook(post_h)

            if (idx + 1) % 4 == 0 or idx == num_blocks - 1:
                with contextlib.suppress(OSError):
                    os.posix_fadvise(dit_fd, 0, 0, os.POSIX_FADV_DONTNEED)
                torch.cuda.empty_cache()

        os.close(dit_fd)
        gc.collect()
        torch.cuda.empty_cache()
        logger.info(
            "3-tier INT8 DiT ready in %.1fs (GPU=%d, CPU=%d, Disk=%d)",
            time.perf_counter() - t_start,
            gpu_blocks,
            cpu_blocks,
            num_blocks - cpu_end,
        )
        return model

    def _noop_patch_load_dit(_torch: Any) -> None:
        return None

    models_mod.load_dit = _int8_disk_offload_load_dit
    models_mod._metamorph_patched = True
    stream_mod.load_dit = _int8_disk_offload_load_dit
    accel_loader_mod._patch_load_dit = _noop_patch_load_dit


def wrap_vae_cache_flush(video_pipeline: Any) -> None:
    """Sync and flush CUDA allocator right before heavy xVAE encode/decode calls on T4."""
    torch = importlib.import_module("torch")
    if not torch.cuda.is_available():
        return
    rt = video_pipeline.require_modules().runtime
    for vae_inst in (rt.pipeline.vae, rt.decode_vae, rt.pseudo_encode_vae):
        if vae_inst is None or getattr(vae_inst, "_t4_cache_hooked", False):
            continue
        if hasattr(vae_inst, "_encode"):
            orig_enc = vae_inst._encode

            def _enc_wrap(x: Any, _orig: Any = orig_enc) -> Any:
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                return _orig(x)

            vae_inst._encode = _enc_wrap
        if hasattr(vae_inst, "_decode"):
            orig_dec = vae_inst._decode

            def _dec_wrap(z: Any, _orig: Any = orig_dec) -> Any:
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                return _orig(z)

            vae_inst._decode = _dec_wrap
        vae_inst._t4_cache_hooked = True
