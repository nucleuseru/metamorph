"""Runtime acceleration hooks for JoyAI-Video-Edit (without modifying `vendor/`)."""

from __future__ import annotations

import contextlib
import functools
import gc
import importlib
import importlib.util
import logging
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger("metamorph_engine.video.accel")

_BROADCAST_NORM_OK: bool | None = None
_HOOK_LOCK = threading.Lock()


@dataclass(slots=True)
class _GpuNv12Chunk:
    """CUDA-resident NV12 frame slice produced by GPU postprocess for zero-copy NVENC."""

    tensor: Any  # torch.Tensor CUDA uint8 (H * 3 // 2, W)
    width: int
    height: int
    event: Any | None = None


@dataclass(slots=True)
class _CpuI420Chunk:
    """CPU I420 frame slice pre-converted on GPU (1.5 B/px) for fast libx264 encode."""

    planes: np.ndarray  # uint8 (H * 3 // 2, W)
    width: int
    height: int


@dataclass(slots=True)
class _Yuv420Frame:
    """CPU I420 decoded ingress frame waiting for GPU BT.709->RGB conversion."""

    i420: np.ndarray  # uint8 (H * 3 // 2, W)
    width: int
    height: int


def is_nvenc_available() -> bool:
    """Return True when PyNvVideoCodec is installed and a CUDA GPU is available."""
    if importlib.util.find_spec("PyNvVideoCodec") is None:
        return False
    try:
        torch_mod = importlib.import_module("torch")
        return bool(torch_mod.cuda.is_available())
    except Exception:
        return False


def _patch_streaming_session(
    torch_mod: Any,
    *,
    use_nvenc_pack: bool,
    upscaler: Any = None,
) -> None:
    """Hook `JoyOmniV2VStreamingSession` for static CUDA graphs, GPU YUV, and zero-PIL ingress."""
    try:
        stream_mod: Any = importlib.import_module("xvideo.serving.joyomni_streaming")
    except Exception:
        return

    sess_cls = getattr(stream_mod, "JoyOmniV2VStreamingSession", None)
    if sess_cls is None:
        return
    sess_cls._metamorph_use_nvenc_pack = bool(use_nvenc_pack)
    sess_cls._metamorph_upscaler = upscaler
    if getattr(stream_mod, "_metamorph_patched", False):
        return

    f_mod = torch_mod.nn.functional

    def _graph_runner_for_chunk(
        self: Any,
        *,
        chunk_idx: int,
        selected_chunk_ids: list[int],
        gather_chunk_ids: list[int],
    ) -> Any:
        mti = self.settings.max_temporal_ids
        mti = stream_mod.GRAPH_WINDOW_CHUNKS - 1 if mti is None else mti
        if not stream_mod.graph_env_enabled() or self.settings.num_inference_steps < 1:
            return None
        if (
            self.chunk_size != 1
            or len(selected_chunk_ids) != stream_mod.GRAPH_WINDOW_CHUNKS
            or not self.settings.store_clean_self_only
        ):
            return None
        if gather_chunk_ids != [0, chunk_idx - 1, chunk_idx]:
            return None
        # Allow both [0, k-1, k] and static-frozen [0, anchor_id, k] windows on the graph!
        if selected_chunk_ids[0] != 0 or selected_chunk_ids[-1] != chunk_idx:
            return None

        runner = self.runtime.graph_runners.get(self._graph_key())
        if runner is None or not getattr(runner, "ready", False):
            return None

        if runner.bound_token != self._session_serial:
            runner.bind_session(self._session_serial, self.streaming_cond_embeds)

        prev1_id = selected_chunk_ids[1]
        prev1_pos = min(chunk_idx - 1, int(mti) - 1)
        scope_store = self.pipeline.transformer._inference_kv_cache["cond"]
        sink_mem_id = self.pipeline._kv_cache_memory_id("clean", 0)
        prev1_mem_id = self.pipeline._kv_cache_memory_id("clean", prev1_id)
        ref_mem_id = (
            self.pipeline._kv_cache_memory_id("ref_image") if self.ref_image_kv_prefilled else None
        )

        if runner.pool_dirty or runner.last_graph_chunk != chunk_idx - 1:
            needed = [sink_mem_id, prev1_mem_id] + ([ref_mem_id] if ref_mem_id is not None else [])
            if any(mem_id not in scope_store for mem_id in needed):
                return None
            runner.seed_from_cache(
                scope_store,
                sink_mem_id=sink_mem_id,
                prev1_mem_id=prev1_mem_id,
                prev1_pos=prev1_pos,
                ref_mem_id=ref_mem_id,
            )
        elif prev1_id != chunk_idx - 1:
            if hasattr(runner, "seed_prev1_only"):
                if prev1_mem_id not in scope_store:
                    return None
                runner.seed_prev1_only(
                    scope_store,
                    prev1_mem_id=prev1_mem_id,
                    prev1_pos=prev1_pos,
                )
            else:
                needed = [sink_mem_id, prev1_mem_id] + (
                    [ref_mem_id] if ref_mem_id is not None else []
                )
                if any(mem_id not in scope_store for mem_id in needed):
                    return None
                runner.seed_from_cache(
                    scope_store,
                    sink_mem_id=sink_mem_id,
                    prev1_mem_id=prev1_mem_id,
                    prev1_pos=prev1_pos,
                    ref_mem_id=ref_mem_id,
                )

        runner.set_positions(chunk_idx)
        return runner

    def _pack_decoded_pixels(
        self: Any,
        decoded_pixels: Any,
        *,
        profile: dict[str, Any] | None = None,
        chunk_idx: int,
    ) -> list[Any]:
        no_grad_ctx = (
            torch_mod.no_grad() if hasattr(torch_mod, "no_grad") else contextlib.nullcontext()
        )
        with no_grad_ctx:
            post_device = self.postprocess_device
            dev_type = getattr(torch_mod.device(post_device), "type", "cpu")
            x = decoded_pixels.to(device=post_device)
            if x.dtype != torch_mod.float16 and dev_type == "cuda":
                x = x.to(torch_mod.float16)
            elif dev_type != "cuda":
                x = x.to(torch_mod.float32)

            if self.runtime.lossless_output:
                # (1, 3, T, H, W) -> (T, 3, H, W) uint8 RGB in [0, 255]
                rgb_f = x[0].mul(127.5).add_(127.5).clamp_(0.0, 255.0).permute(1, 0, 2, 3)
                frames_hwc = rgb_f.round().to(torch_mod.uint8).permute(0, 2, 3, 1).contiguous()
                return list(frames_hwc.cpu().numpy())

            if self.settings.output_codec == "h264":
                rgb_01 = x[0].mul(0.5).add_(0.5).clamp_(0.0, 1.0).permute(1, 0, 2, 3)
                upscaler = getattr(sess_cls, "_metamorph_upscaler", None)
                if upscaler is not None:
                    rgb_01 = upscaler.upscale(rgb_01)
                rgb_f = rgb_01.mul_(255.0).clamp_(0.0, 255.0)
                t_frames, _, height, width = rgb_f.shape
                rgb_calc = rgb_f if dev_type == "cuda" else rgb_f.float()
                r, g, b = rgb_calc[:, 0], rgb_calc[:, 1], rgb_calc[:, 2]
                y_plane = (
                    (0.256788 * r + 0.504129 * g + 0.097906 * b + 16.0)
                    .round()
                    .clamp(16, 235)
                    .to(torch_mod.uint8)
                )
                rgb_half = f_mod.avg_pool2d(rgb_calc.float(), kernel_size=2, stride=2)
                r2, g2, b2 = rgb_half[:, 0], rgb_half[:, 1], rgb_half[:, 2]
                u_plane = (
                    (-0.148223 * r2 - 0.290993 * g2 + 0.439216 * b2 + 128.0)
                    .round()
                    .clamp(16, 240)
                    .to(torch_mod.uint8)
                )
                v_plane = (
                    (0.439216 * r2 - 0.367788 * g2 - 0.071427 * b2 + 128.0)
                    .round()
                    .clamp(16, 240)
                    .to(torch_mod.uint8)
                )

                if (
                    getattr(sess_cls, "_metamorph_use_nvenc_pack", True)
                    and dev_type == "cuda"
                    and is_nvenc_available()
                ):
                    uv = torch_mod.stack([u_plane, v_plane], dim=-1).reshape(
                        t_frames, height // 2, width
                    )
                    nv12 = torch_mod.cat([y_plane, uv], dim=1).contiguous()
                    ev = torch_mod.cuda.Event()
                    ev.record(torch_mod.cuda.current_stream(post_device))
                    return [
                        _GpuNv12Chunk(tensor=nv12[t], width=width, height=height, event=ev)
                        for t in range(t_frames)
                    ]

                y_flat = y_plane.reshape(t_frames, height * width)
                u_flat = u_plane.reshape(t_frames, (height // 2) * (width // 2))
                v_flat = v_plane.reshape(t_frames, (height // 2) * (width // 2))
                i420_cpu = (
                    torch_mod.cat([y_flat, u_flat, v_flat], dim=1)
                    .reshape(t_frames, height + height // 2, width)
                    .cpu()
                    .numpy()
                )
                return [
                    _CpuI420Chunk(planes=i420_cpu[t], width=width, height=height)
                    for t in range(t_frames)
                ]

            rgb_f = x[0].mul(127.5).add_(127.5).clamp_(0.0, 255.0).permute(1, 0, 2, 3)
            quality = max(1, min(100, int(self.runtime.output_quality)))
            chw_u8 = rgb_f.round().to(torch_mod.uint8).contiguous()
            if getattr(stream_mod, "_NVJPEG_OK", False) and chw_u8.device.type == "cuda":
                started = time.perf_counter()
                try:
                    cur_stream = torch_mod.cuda.current_stream(chw_u8.device)
                    cur_stream.synchronize()
                    encoded = stream_mod._tv_encode_jpeg(list(chw_u8.unbind(0)), quality=quality)
                    torch_mod.cuda.synchronize(chw_u8.device)
                    jpegs = [bytes(e.cpu().numpy()) for e in encoded]
                    if profile is not None:
                        profile["jpeg_encode_s"] = float(profile.get("jpeg_encode_s", 0.0)) + (
                            time.perf_counter() - started
                        )
                    return jpegs
                except Exception as exc:
                    stream_mod._NVJPEG_OK = False
                    print(
                        f"#####[STREAM] nvJPEG encode failed, falling back to cv2: {exc!r}",
                        flush=True,
                    )

            cv2: Any = importlib.import_module("cv2")

            arr_hwc = chw_u8.permute(0, 2, 3, 1).contiguous().cpu().numpy()
            started = time.perf_counter()
            enc_params = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
            jpegs = []
            for t in range(arr_hwc.shape[0]):
                bgr = cv2.cvtColor(arr_hwc[t], cv2.COLOR_RGB2BGR)
                ok, buf = cv2.imencode(".jpg", bgr, enc_params)
                if not ok:
                    raise RuntimeError(f"cv2.imencode failed for frame {t} of chunk {chunk_idx}")
                jpegs.append(buf.tobytes())
            if profile is not None:
                profile["jpeg_encode_s"] = float(profile.get("jpeg_encode_s", 0.0)) + (
                    time.perf_counter() - started
                )
            return jpegs

    def _resize_frame(self: Any, frame: Any) -> Any:
        target_w, target_h = self.settings.width, self.settings.height
        if isinstance(frame, _Yuv420Frame):
            return frame
        if torch_mod.is_tensor(frame):
            return frame
        if isinstance(frame, np.ndarray):
            if frame.shape[1] == target_w and frame.shape[0] == target_h:
                return frame
            cv2: Any = importlib.import_module("cv2")

            return cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

        from PIL import Image

        if frame.mode != "RGB":
            frame = frame.convert("RGB")
        if frame.size == (target_w, target_h):
            return frame
        resampling_cls: Any = getattr(Image, "Resampling", Image)
        return frame.resize((target_w, target_h), resampling_cls.BICUBIC)

    def _frames_to_tensor(self: Any, frames: list[Any]) -> Any:
        target_w, target_h = self.settings.width, self.settings.height
        encode_device = stream_mod._module_device(self.pipeline.vae)
        on_cuda = torch_mod.cuda.is_available() and encode_device.type == "cuda"

        first = frames[0]
        if torch_mod.is_tensor(first):
            # nvJPEG path: CUDA uint8 (3, H, W) tensors
            if any(f.shape[-2:] != (target_h, target_w) for f in frames):
                resized_tensors = [
                    f_mod.interpolate(
                        f.to(encode_device).unsqueeze(0).float(),
                        size=(target_h, target_w),
                        mode="bilinear",
                        align_corners=False,
                    ).squeeze(0)
                    if f.shape[-2:] != (target_h, target_w)
                    else f.to(encode_device).float()
                    for f in frames
                ]
                stacked = torch_mod.stack(resized_tensors, dim=0)
            else:
                stacked = torch_mod.stack([f.to(encode_device) for f in frames], dim=0).float()
            pixel = stacked.permute(1, 0, 2, 3).unsqueeze(0)
            return pixel / 127.5 - 1.0

        def _yuv_chunk_to_rgb(stacked_yuv: np.ndarray) -> Any:
            t_frames, h_yuv, src_w = stacked_yuv.shape
            src_h = h_yuv * 2 // 3
            yuv_t = torch_mod.from_numpy(stacked_yuv)
            if on_cuda:
                yuv_t = yuv_t.to(encode_device, non_blocking=True)
            flat = yuv_t.reshape(t_frames, -1)
            y_n = src_h * src_w
            uv_n = (src_h // 2) * (src_w // 2)
            y_f = flat[:, :y_n].reshape(t_frames, 1, src_h, src_w).float()
            u_f = flat[:, y_n : y_n + uv_n].reshape(t_frames, 1, src_h // 2, src_w // 2).float()
            v_f = flat[:, y_n + uv_n :].reshape(t_frames, 1, src_h // 2, src_w // 2).float()
            uv_up = f_mod.interpolate(
                torch_mod.cat([u_f, v_f], dim=1),
                size=(src_h, src_w),
                mode="bilinear",
                align_corners=False,
            )
            cb = uv_up[:, 0:1] - 128.0
            cr = uv_up[:, 1:2] - 128.0
            y_c = (y_f - 16.0) * (255.0 / 219.0)
            chroma_scale = 255.0 / 224.0
            r = (y_c + (1.5748 * chroma_scale) * cr).clamp(0.0, 255.0)
            g = (y_c - (0.187324 * chroma_scale) * cb - (0.468124 * chroma_scale) * cr).clamp(
                0.0, 255.0
            )
            b = (y_c + (1.8556 * chroma_scale) * cb).clamp(0.0, 255.0)
            rgb = torch_mod.cat([r, g, b], dim=1)
            if src_h != target_h or src_w != target_w:
                rgb = f_mod.interpolate(
                    rgb, size=(target_h, target_w), mode="bilinear", align_corners=False
                )
            return rgb

        if isinstance(first, _Yuv420Frame):
            # H.264 YUV420p (BT.709 limited-range) -> RGB directly on GPU
            if all(
                isinstance(f, _Yuv420Frame) and f.width == first.width and f.height == first.height
                for f in frames
            ):
                rgb = _yuv_chunk_to_rgb(np.stack([f.i420 for f in frames], axis=0))
            else:
                parts = []
                for f in frames:
                    if isinstance(f, _Yuv420Frame):
                        parts.append(_yuv_chunk_to_rgb(f.i420[None, :, :]))
                    else:
                        resized_f = self._resize_frame(f)
                        arr_f = (
                            resized_f
                            if isinstance(resized_f, np.ndarray)
                            else np.asarray(resized_f, dtype=np.uint8)
                        )
                        t_f = torch_mod.from_numpy(arr_f[None, ...])
                        if on_cuda:
                            t_f = t_f.to(encode_device, non_blocking=True)
                        parts.append(t_f.permute(0, 3, 1, 2).float())
                rgb = torch_mod.cat(parts, dim=0)
            pixel = rgb.permute(1, 0, 2, 3).unsqueeze(0)
            return pixel / 127.5 - 1.0

        resized = [self._resize_frame(f) for f in frames]
        arrays = [
            f if isinstance(f, np.ndarray) else np.asarray(f, dtype=np.uint8) for f in resized
        ]
        stacked_np = np.stack(arrays, axis=0)
        u8 = torch_mod.from_numpy(stacked_np)
        if on_cuda:
            pin_shape = tuple(stacked_np.shape)
            ring = getattr(self, "_metamorph_pinned_ring", None)
            if ring is None or len(ring) != 2 or tuple(ring[0][0].shape) != pin_shape:
                ring = None
                with contextlib.suppress(RuntimeError):
                    ring = [
                        [torch_mod.empty(pin_shape, dtype=torch_mod.uint8, pin_memory=True), None],
                        [torch_mod.empty(pin_shape, dtype=torch_mod.uint8, pin_memory=True), None],
                    ]
                    self._metamorph_pinned_ring = ring
                    self._metamorph_pinned_idx = 0
            if ring is not None:
                slot_idx = getattr(self, "_metamorph_pinned_idx", 0) % 2
                self._metamorph_pinned_idx = slot_idx ^ 1
                slot: list[Any] = ring[slot_idx]
                staging, prev_ev = slot[0], slot[1]
                if prev_ev is not None:
                    prev_ev.synchronize()
                staging.copy_(u8)
                u8 = staging.to(encode_device, non_blocking=True)
                cuda_mod = getattr(torch_mod, "cuda", None)
                if (
                    cuda_mod is not None
                    and hasattr(cuda_mod, "Event")
                    and hasattr(cuda_mod, "current_stream")
                ):
                    ev = cuda_mod.Event()
                    ev.record(cuda_mod.current_stream(encode_device))
                    slot[1] = ev
            else:
                u8 = u8.to(encode_device, non_blocking=True)
        pixel = u8.permute(3, 0, 1, 2).unsqueeze(0).to(torch_mod.float32)
        return pixel / 127.5 - 1.0

    @staticmethod
    def _chunk_last_frame_gray(source_frames: list[Any]) -> np.ndarray | None:
        if not source_frames:
            return None
        last = source_frames[-1]
        if isinstance(last, _Yuv420Frame):
            y_plane = last.i420[: last.height, :]
            cv2: Any = importlib.import_module("cv2")

            return cv2.resize(y_plane, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
        if torch_mod.is_tensor(last):
            lum = 0.299 * last[0].float() + 0.587 * last[1].float() + 0.114 * last[2].float()
            small = f_mod.interpolate(lum.unsqueeze(0).unsqueeze(0), size=(36, 64), mode="area")
            return small.squeeze(0).squeeze(0).cpu().numpy().astype(np.float32)
        if isinstance(last, np.ndarray):
            cv2_np: Any = importlib.import_module("cv2")

            small_rgb = cv2_np.resize(last, (64, 36), interpolation=cv2_np.INTER_AREA)
            return cv2_np.cvtColor(small_rgb, cv2_np.COLOR_RGB2GRAY).astype(np.float32)
        return np.asarray(last.convert("L").resize((64, 36)), dtype=np.float32)

    def _encode_streaming_prompt(self: Any, anchor_frame: Any) -> None:
        from PIL import Image

        no_grad_ctx = (
            torch_mod.no_grad() if hasattr(torch_mod, "no_grad") else contextlib.nullcontext()
        )
        with no_grad_ctx:
            prompt_image: Any
            if isinstance(anchor_frame, _Yuv420Frame):
                cv2_y: Any = importlib.import_module("cv2")

                rgb = cv2_y.cvtColor(anchor_frame.i420, cv2_y.COLOR_YUV2RGB_I420)
                if hasattr(cv2_y, "transform"):
                    bt601_to_bt709 = np.array(
                        [
                            [1.086529, -0.072448, -0.014080],
                            [0.096451, 0.844939, 0.058610],
                            [-0.014082, -0.027645, 1.041727],
                        ],
                        dtype=np.float32,
                    )
                    rgb = cv2_y.transform(rgb, bt601_to_bt709)
                prompt_image = Image.fromarray(rgb, mode="RGB")
            elif torch_mod.is_tensor(anchor_frame):
                prompt_image = Image.fromarray(
                    anchor_frame.permute(1, 2, 0).detach().cpu().numpy(), mode="RGB"
                )
            elif isinstance(anchor_frame, np.ndarray):
                prompt_image = Image.fromarray(anchor_frame, mode="RGB")
            else:
                prompt_image = anchor_frame

            prompt_image = self._resize_frame(prompt_image)

            prompt = f"<|im_start|>user\n<image>\n{self.prompt}<|im_end|>\n"
            max_sequence_length = self.settings.max_sequence_length or int(
                self.cfg.text_token_max_length
            )
            prompt_embeds, _ = self.pipeline.encode_prompt(
                prompt=[prompt],
                images=[prompt_image],
                device=self.device,
                num_videos_per_prompt=1,
                max_sequence_length=max_sequence_length,
                template_type="video",
            )
            self.streaming_cond_embeds = prompt_embeds

    sess_cls._graph_runner_for_chunk = _graph_runner_for_chunk
    sess_cls._pack_decoded_pixels = _pack_decoded_pixels
    sess_cls._resize_frame = _resize_frame
    sess_cls._frames_to_tensor = _frames_to_tensor
    sess_cls._chunk_last_frame_gray = staticmethod(_chunk_last_frame_gray)
    sess_cls._encode_streaming_prompt = _encode_streaming_prompt
    stream_mod._metamorph_patched = True


def _load_pth_dit_low_ram(
    cfg: Any,
    device_obj: Any,
    *,
    models_mod: Any,
    torch_mod: Any,
) -> Any:
    """Load a `.pth` DiT via `meta` + `assign=True` so mmap pages are never duplicated in RAM."""
    lowvram_mod: Any = importlib.import_module("xvideo.lowvram")
    pipe_mod: Any = importlib.import_module("xvideo.models.pipeline")
    low_vram = bool(lowvram_mod.low_vram_enabled()) and device_obj.type == "cuda"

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

    if low_vram:
        dit_mod: Any = importlib.import_module("xvideo.models.dit.dit")
        fp8_streams = [s for s in ("img", "txt") if dit_mod._fp8_stream_wanted(s)]
        for name, child in model.named_children():
            if name != "double_blocks":
                child.to(device=device_obj, dtype=dtype)
        for i, block in enumerate(model.double_blocks):
            block.to(device=device_obj, dtype=dtype)
            for stream in fp8_streams:
                dit_mod._maybe_install_fp8_stream(block, stream)
            if (i + 1) % 8 == 0:
                gc.collect()
        gc.collect()
        if hasattr(torch_mod, "cuda") and hasattr(torch_mod.cuda, "empty_cache"):
            torch_mod.cuda.empty_cache()
    else:
        model = model.to(device=device_obj, dtype=dtype)
        gc.collect()

    if hasattr(model, "requires_grad_"):
        model.requires_grad_(False)
    return model.eval()


def _patch_load_dit(torch_mod: Any) -> None:
    """Hook `xvideo.models.models.load_dit` for low-RAM `.pth` and direct FP8 `.safetensors`."""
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


def install_joyai_runtime_hooks(
    *,
    use_nvenc_pack: bool = True,
    upscaler: Any = None,
) -> None:
    """Install all zero-quality-loss JoyAI acceleration hooks idempotently."""
    with _HOOK_LOCK:
        try:
            torch_mod = importlib.import_module("torch")
        except Exception:
            return

        _patch_load_dit(torch_mod)
        _patch_streaming_session(
            torch_mod,
            use_nvenc_pack=use_nvenc_pack,
            upscaler=upscaler,
        )
