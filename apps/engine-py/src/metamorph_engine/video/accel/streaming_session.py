"""Streaming session hooks for zero-copy I420 ingress/egress and async decode."""

from __future__ import annotations

import contextlib
import importlib
import logging
import queue
import threading
import time
from typing import Any

import numpy as np

from metamorph_engine.video.accel.fused_ops import _CpuI420Chunk, _Yuv420Frame

logger = logging.getLogger("metamorph_engine.video.accel")


def _patch_streaming_session(
    torch_mod: Any,
) -> None:
    """Hook `JoyOmniV2VStreamingSession` for static CUDA graphs, GPU YUV, and zero-PIL ingress."""
    try:
        stream_mod: Any = importlib.import_module("xvideo.serving.joyomni_streaming")
    except Exception:
        return

    sess_cls = getattr(stream_mod, "JoyOmniV2VStreamingSession", None)
    if sess_cls is None:
        return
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

    def _is_stop_requested(self: Any) -> bool:
        stop_ev = getattr(self, "_stop_event", None)
        if stop_ev is not None and callable(getattr(stop_ev, "is_set", None)) and stop_ev.is_set():
            return True
        return bool(getattr(self, "_stop_requested", False))

    def _pack_h264_decoded(
        self: Any,
        decoded_pixels: Any,
    ) -> list[Any]:
        post_device = self.postprocess_device
        dev_type = getattr(torch_mod.device(post_device), "type", "cpu")
        x = decoded_pixels.to(device=post_device)
        # Always convert raw xVAE pixels to float32 before [-1, 1] -> [0, 255] -> BT.709 I420
        # packing (even on CUDA) to prevent BF16 skin-tone banding.
        if x.dtype != torch_mod.float32:
            x = x.float()

        rgb_calc = x[0].mul(127.5).add_(127.5).clamp_(0.0, 255.0).permute(1, 0, 2, 3)
        t_frames, _, height, width = rgb_calc.shape
        r, g, b = rgb_calc[:, 0], rgb_calc[:, 1], rgb_calc[:, 2]
        # ITU-R BT.709 limited-range (Studio Swing: Y in [16, 235], Cb/Cr in [16, 240])
        # matching ingress `_yuv_chunk_to_rgb` and GStreamer `colorimetry=bt709`.
        y_plane = (
            (0.182586 * r + 0.614231 * g + 0.062007 * b + 16.0)
            .round()
            .clamp(16, 235)
            .to(torch_mod.uint8)
        )
        rgb_half = f_mod.avg_pool2d(rgb_calc, kernel_size=2, stride=2)
        r2, g2, b2 = rgb_half[:, 0], rgb_half[:, 1], rgb_half[:, 2]
        u_plane = (
            (-0.100644 * r2 - 0.338572 * g2 + 0.439216 * b2 + 128.0)
            .round()
            .clamp(16, 240)
            .to(torch_mod.uint8)
        )
        v_plane = (
            (0.439216 * r2 - 0.398942 * g2 - 0.040274 * b2 + 128.0)
            .round()
            .clamp(16, 240)
            .to(torch_mod.uint8)
        )

        y_flat = y_plane.reshape(t_frames, height * width)
        u_flat = u_plane.reshape(t_frames, (height // 2) * (width // 2))
        v_flat = v_plane.reshape(t_frames, (height // 2) * (width // 2))
        i420_gpu = torch_mod.cat([y_flat, u_flat, v_flat], dim=1).reshape(
            t_frames, height + height // 2, width
        )
        i420_cpu: np.ndarray
        if dev_type == "cuda":
            pin_shape = tuple(i420_gpu.shape)
            pin_cache = getattr(self, "_metamorph_egress_pinned", None)
            if pin_cache is None:
                pin_cache = {}
                self._metamorph_egress_pinned = pin_cache
            pinned = pin_cache.get(pin_shape)
            if pinned is None:
                with contextlib.suppress(RuntimeError, TypeError):
                    pinned = torch_mod.empty(pin_shape, dtype=torch_mod.uint8, pin_memory=True)
                    pin_cache[pin_shape] = pinned
            if pinned is not None:
                pinned.copy_(i420_gpu)
                i420_cpu = pinned.numpy().copy()
            else:
                i420_cpu = i420_gpu.cpu().numpy()
        else:
            i420_cpu = i420_gpu.cpu().numpy()
        return [
            _CpuI420Chunk(planes=i420_cpu[t], width=width, height=height) for t in range(t_frames)
        ]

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
            if not self.runtime.lossless_output and self.settings.output_codec == "h264":
                return _pack_h264_decoded(self, decoded_pixels)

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

    def _get_critical_event(self: Any, job: Any) -> threading.Event:
        events = getattr(self, "_metamorph_critical_events", None)
        if events is None:
            events = {}
            self._metamorph_critical_events = events
        key = id(job)
        ev = events.get(key)
        if ev is None:
            ev = threading.Event()
            events[key] = ev
            while len(events) > 64:
                oldest_key = next(iter(events))
                if oldest_key == key:
                    break
                old_ev = events.pop(oldest_key, None)
                if old_ev is not None:
                    old_ev.set()
        return ev

    def _release_critical_event(self: Any, job: Any) -> None:
        events = getattr(self, "_metamorph_critical_events", None)
        if events is None:
            return
        ev = events.get(id(job))
        if ev is not None:
            ev.set()

    def _cleanup_critical_event(self: Any, job: Any) -> None:
        _release_critical_event(self, job)

    orig_denoise_chunk_graph = getattr(sess_cls, "_denoise_chunk_graph", None)
    orig_request_stop = getattr(sess_cls, "request_stop", None)

    def _denoise_chunk_graph_deferred(
        self: Any,
        runner: Any,
        ref_chunk_latent: Any,
        current_chunk_latents: Any,
        *,
        profile: dict[str, Any],
        history_chunk_ids: list[int],
        active_chunk_id: int,
    ) -> Any:
        denoise_g = getattr(runner, "denoise_graph", None)
        store_g = getattr(runner, "store_commit_graph", None)
        if not getattr(self, "_metamorph_defer_store_commit", False) or (
            denoise_g is None or store_g is None
        ):
            if orig_denoise_chunk_graph is not None:
                return orig_denoise_chunk_graph(
                    self,
                    runner,
                    ref_chunk_latent,
                    current_chunk_latents,
                    profile=profile,
                    history_chunk_ids=history_chunk_ids,
                    active_chunk_id=active_chunk_id,
                )
            raise RuntimeError("Missing upstream _denoise_chunk_graph implementation.")

        no_grad_ctx = (
            torch_mod.no_grad() if hasattr(torch_mod, "no_grad") else contextlib.nullcontext()
        )
        with no_grad_ctx:
            profile["graph_path"] = 1
            runner.in_ref_latent.copy_(ref_chunk_latent.to(self.target_dtype))
            started = self._timer_start(self.device)
            runner.in_noise.copy_(current_chunk_latents.to(self.target_dtype))
            denoise_g.replay()
            self._timer_record(profile, "dit_forward_cond_s", started)
            out_latents = runner.out_latents.clone()

            keep_before_store = {
                self.pipeline._kv_cache_memory_id("clean", cid) for cid in history_chunk_ids
            }
            if self.ref_image_kv_prefilled:
                keep_before_store.add(self.pipeline._kv_cache_memory_id("ref_image"))
            active_mem_id = self.pipeline._kv_cache_memory_id("clean", active_chunk_id)

            def _commit_store() -> None:
                with no_grad_ctx:
                    st = self._timer_start(self.device)
                    store_g.replay()
                    self.pipeline.transformer.evict_kv_cache_chunks(keep_before_store)
                    scope_store = self.pipeline.transformer._inference_kv_cache["cond"]
                    runner.publish_to_cache(scope_store, active_mem_id)
                    runner.last_graph_chunk = active_chunk_id
                    self._timer_record(profile, "kv_store_forward_s", st)

            self._metamorph_pending_store_commit = _commit_store
            return out_latents

    def _dit_worker_deferred(self: Any) -> None:
        assert self._dit_queue is not None
        assert self._decode_queue is not None
        while True:
            self._set_debug_state("dit-denoise", "wait_dit_queue")
            q_started = time.perf_counter()
            encoded = self._queue_get(self._dit_queue)
            if encoded is None:
                self._set_debug_state("dit-denoise", "stop")
                return
            self._record_queue_wait(encoded.job.profile, "q_wait_dit_s", q_started)
            critical_ev = _get_critical_event(self, encoded.job)
            try:
                with self.runtime.dit_lock:
                    self._set_debug_state("dit-denoise", "denoise", encoded.job.chunk_idx)
                    dit_stream_ctx = (
                        torch_mod.cuda.stream(self._dit_stream)
                        if self._dit_stream is not None
                        else contextlib.nullcontext()
                    )
                    self._metamorph_pending_store_commit = None
                    self._metamorph_defer_store_commit = True
                    try:
                        with dit_stream_ctx:
                            stream_mod._consume_on_current_stream(
                                encoded.ready_event, encoded.ref_chunk_latent
                            )
                            current_chunk_latents = self._denoise_chunk(
                                encoded.ref_chunk_latent,
                                profile=encoded.job.profile,
                                chunk_idx=encoded.job.chunk_idx,
                                frozen_anchor_id=encoded.job.frozen_anchor_id,
                            )
                            self.runtime._log_dit_precision()
                            pending_commit = self._metamorph_pending_store_commit
                            self._metamorph_pending_store_commit = None
                            if pending_commit is None:
                                self._evict_after_store(
                                    encoded.job.chunk_idx,
                                    frozen_anchor_id=encoded.job.frozen_anchor_id,
                                )
                            dit_ready = stream_mod._record_ready_event()
                    finally:
                        self._metamorph_defer_store_commit = False

                    self._set_debug_state("dit-denoise", "put_decode_queue", encoded.job.chunk_idx)
                    self._queue_put(
                        self._decode_queue,
                        stream_mod._DenoisedChunk(
                            job=encoded.job,
                            current_chunk_latents=current_chunk_latents,
                            ready_event=dit_ready,
                        ),
                    )
                    self._inc_debug_counter("denoised_chunks")

                    if pending_commit is not None:
                        # Yield GPU SMs to VAE decode + frame-0 SPAN when no next chunk is waiting
                        if self._dit_queue.empty() and not _is_stop_requested(self):
                            critical_ev.wait(timeout=0.08)
                        with dit_stream_ctx:
                            pending_commit()
                            self._evict_after_store(
                                encoded.job.chunk_idx,
                                frozen_anchor_id=encoded.job.frozen_anchor_id,
                            )
            except BaseException as exc:
                _release_critical_event(self, encoded.job)
                self._set_debug_state("dit-denoise", "error", encoded.job.chunk_idx)
                self._set_worker_error(exc)
                return

    def _decode_worker_prioritized(self: Any) -> None:
        assert self._decode_queue is not None
        assert self._pseudo_queue is not None
        assert self._postprocess_queue is not None
        while True:
            self._set_debug_state("vae-decode", "wait_decode_queue")
            q_started = time.perf_counter()
            denoised = self._queue_get(self._decode_queue)
            if denoised is None:
                self._set_debug_state("vae-decode", "stop")
                return
            self._record_queue_wait(denoised.job.profile, "q_wait_decode_s", q_started)
            try:
                self._set_debug_state("vae-decode", "decode_pixels", denoised.job.chunk_idx)
                dec_stream_ctx = (
                    torch_mod.cuda.stream(self._decode_stream)
                    if self._decode_stream is not None
                    else contextlib.nullcontext()
                )
                with dec_stream_ctx:
                    stream_mod._consume_on_current_stream(
                        denoised.ready_event, denoised.current_chunk_latents
                    )
                    decoded_pixels = self._decode_chunk_pixels(
                        denoised.current_chunk_latents,
                        profile=denoised.job.profile,
                        chunk_idx=denoised.job.chunk_idx,
                    )
                    dec_ready = stream_mod._record_ready_event()

                # Dispatch postprocess FIRST so frame 0 starts SPAN/I420 before pseudo-encode.
                self._set_debug_state("vae-decode", "put_postprocess_queue", denoised.job.chunk_idx)
                self._queue_put(
                    self._postprocess_queue,
                    stream_mod._DecodedPixelsChunk(
                        job=denoised.job,
                        decoded_pixels=decoded_pixels,
                        ready_event=dec_ready,
                    ),
                )
                self._set_debug_state("vae-decode", "put_pseudo_queue", denoised.job.chunk_idx)
                self._queue_put(
                    self._pseudo_queue,
                    stream_mod._DecodedPixelsChunk(
                        job=denoised.job,
                        decoded_pixels=decoded_pixels,
                        ready_event=dec_ready,
                    ),
                )
                self._inc_debug_counter("decoded_pixel_chunks")
            except BaseException as exc:
                _release_critical_event(self, denoised.job)
                self._set_debug_state("vae-decode", "error", denoised.job.chunk_idx)
                self._set_worker_error(exc)
                return

    def _pseudo_worker_deferred(self: Any) -> None:
        assert self._pseudo_queue is not None
        while True:
            self._set_debug_state("pseudo-encode", "wait_pseudo_queue")
            q_started = time.perf_counter()
            decoded = self._queue_get(self._pseudo_queue)
            if decoded is None:
                self._set_debug_state("pseudo-encode", "stop")
                return
            self._record_queue_wait(decoded.job.profile, "q_wait_pseudo_s", q_started)
            try:
                critical_ev = _get_critical_event(self, decoded.job)
                if self._pseudo_queue.empty() and not _is_stop_requested(self):
                    critical_ev.wait(timeout=0.06)
                self._set_debug_state("pseudo-encode", "pseudo_encode", decoded.job.chunk_idx)
                ps_stream_ctx = (
                    torch_mod.cuda.stream(self._pseudo_stream)
                    if self._pseudo_stream is not None
                    else contextlib.nullcontext()
                )
                with ps_stream_ctx:
                    stream_mod._consume_on_current_stream(
                        decoded.ready_event, decoded.decoded_pixels
                    )
                    self._encode_next_decode_pseudo_latent(
                        decoded.decoded_pixels,
                        profile=decoded.job.profile,
                        chunk_idx=decoded.job.chunk_idx,
                    )
                self._inc_debug_counter("pseudo_encoded_chunks")
            except BaseException as exc:
                self._set_debug_state("pseudo-encode", "error", decoded.job.chunk_idx)
                self._set_worker_error(exc)
                return

    def _postprocess_worker_streaming(self: Any) -> None:
        assert self._postprocess_queue is not None
        assert self._result_queue is not None
        no_grad_ctx = (
            torch_mod.no_grad() if hasattr(torch_mod, "no_grad") else contextlib.nullcontext()
        )
        while True:
            self._set_debug_state("postprocess", "wait_postprocess_queue")
            q_started = time.perf_counter()
            decoded = self._queue_get(self._postprocess_queue)
            if decoded is None:
                self._set_debug_state("postprocess", "stop")
                return
            self._record_queue_wait(decoded.job.profile, "q_wait_postprocess_s", q_started)
            try:
                self._set_debug_state("postprocess", "pack_frames", decoded.job.chunk_idx)
                pp_stream_ctx = (
                    torch_mod.cuda.stream(self._post_stream)
                    if self._post_stream is not None
                    else contextlib.nullcontext()
                )
                is_h264_split = (
                    self.settings.output_codec == "h264"
                    and not self.runtime.lossless_output
                    and hasattr(decoded.decoded_pixels, "shape")
                    and len(decoded.decoded_pixels.shape) == 5
                    and int(decoded.decoded_pixels.shape[2]) > 1
                )
                if is_h264_split:
                    t_total = int(decoded.decoded_pixels.shape[2])
                    valid_n = (
                        min(t_total, int(decoded.job.valid_count))
                        if decoded.job.valid_count is not None
                        else t_total
                    )
                    aligned_metas = self._align_source_metas(decoded.job.source_metas, t_total)
                    if valid_n <= 1:
                        with pp_stream_ctx, no_grad_ctx:
                            stream_mod._consume_on_current_stream(
                                decoded.ready_event, decoded.decoded_pixels
                            )
                            packed_one = _pack_h264_decoded(
                                self,
                                decoded.decoded_pixels[:, :, : max(1, valid_n)],
                            )
                        _release_critical_event(self, decoded.job)
                        self._finish_chunk_profile(decoded.job.profile, decoded.job.total_started)
                        self._log_chunk_profile(
                            decoded.job.profile, len(decoded.job.source_frames), len(packed_one)
                        )
                        self._set_debug_state(
                            "postprocess", "put_result_queue", decoded.job.chunk_idx
                        )
                        self._queue_put(
                            self._result_queue,
                            stream_mod.StreamingChunkResult(
                                jpegs=packed_one,
                                profile=decoded.job.profile,
                                source_metas=aligned_metas[: len(packed_one)],
                                elapsed=float(decoded.job.profile.get("total_server_chunk_s", 0.0)),
                                valid_count=len(packed_one),
                            ),
                        )
                        self._inc_debug_counter("postprocessed_chunks")
                    else:
                        # Frame-0-first streaming: pack and emit frame 0 immediately (~89% lower
                        # TTFF), release deferred DiT store/pseudo-encode, then pack frames 1..N-1.
                        with pp_stream_ctx, no_grad_ctx:
                            stream_mod._consume_on_current_stream(
                                decoded.ready_event, decoded.decoded_pixels
                            )
                            first_packed = _pack_h264_decoded(
                                self,
                                decoded.decoded_pixels[:, :, 0:1],
                            )
                        partial_res = stream_mod.StreamingChunkResult(
                            jpegs=first_packed,
                            profile=decoded.job.profile,
                            source_metas=aligned_metas[:1],
                            elapsed=0.0,
                            valid_count=len(first_packed),
                        )
                        partial_res._metamorph_partial = True
                        partial_res._metamorph_continuation = False
                        self._queue_put(self._result_queue, partial_res)
                        _release_critical_event(self, decoded.job)

                        with pp_stream_ctx, no_grad_ctx:
                            rest_packed = _pack_h264_decoded(
                                self,
                                decoded.decoded_pixels[:, :, 1:valid_n],
                            )
                        self._finish_chunk_profile(decoded.job.profile, decoded.job.total_started)
                        self._log_chunk_profile(
                            decoded.job.profile,
                            len(decoded.job.source_frames),
                            len(first_packed) + len(rest_packed),
                        )
                        final_res = stream_mod.StreamingChunkResult(
                            jpegs=rest_packed,
                            profile=decoded.job.profile,
                            source_metas=aligned_metas[1:valid_n],
                            elapsed=float(decoded.job.profile.get("total_server_chunk_s", 0.0)),
                            valid_count=len(rest_packed),
                        )
                        final_res._metamorph_partial = False
                        final_res._metamorph_continuation = True
                        self._set_debug_state(
                            "postprocess", "put_result_queue", decoded.job.chunk_idx
                        )
                        self._queue_put(self._result_queue, final_res)
                        self._inc_debug_counter("postprocessed_chunks")
                else:
                    with pp_stream_ctx:
                        stream_mod._consume_on_current_stream(
                            decoded.ready_event, decoded.decoded_pixels
                        )
                        packed = self._pack_decoded_pixels(
                            decoded.decoded_pixels,
                            profile=decoded.job.profile,
                            chunk_idx=decoded.job.chunk_idx,
                        )
                    _release_critical_event(self, decoded.job)
                    n_out = len(packed)
                    self._finish_chunk_profile(decoded.job.profile, decoded.job.total_started)
                    self._log_chunk_profile(
                        decoded.job.profile, len(decoded.job.source_frames), n_out
                    )
                    self._set_debug_state("postprocess", "put_result_queue", decoded.job.chunk_idx)
                    self._queue_put(
                        self._result_queue,
                        stream_mod.StreamingChunkResult(
                            jpegs=packed,
                            profile=decoded.job.profile,
                            source_metas=self._align_source_metas(decoded.job.source_metas, n_out),
                            elapsed=float(decoded.job.profile.get("total_server_chunk_s", 0.0)),
                            valid_count=decoded.job.valid_count,
                        ),
                    )
                    self._inc_debug_counter("postprocessed_chunks")
            except BaseException as exc:
                self._set_debug_state("postprocess", "error", decoded.job.chunk_idx)
                self._set_worker_error(exc)
                return
            finally:
                _cleanup_critical_event(self, decoded.job)

    def _drain_async_results_partial_aware(self: Any) -> list[Any]:
        if self._result_queue is None:
            return []
        results: list[Any] = []
        completed = 0
        while True:
            try:
                res = self._result_queue.get_nowait()
                results.append(res)
                if not getattr(res, "_metamorph_partial", False):
                    completed += 1
            except queue.Empty:
                break
        if completed:
            self._inc_debug_counter("returned_results", completed)
        return results

    def _wait_async_result_partial_aware(self: Any, timeout: float = 0.05) -> Any | None:
        self._raise_worker_error_if_needed()
        if self._result_queue is None:
            time.sleep(timeout)
            return None
        try:
            res = self._result_queue.get(timeout=timeout)
            if not getattr(res, "_metamorph_partial", False):
                self._inc_debug_counter("returned_results")
            return res
        except queue.Empty:
            self._raise_worker_error_if_needed()
            return None

    def _request_stop_wake(self: Any) -> None:
        events = getattr(self, "_metamorph_critical_events", None)
        if events is not None:
            for ev in list(events.values()):
                ev.set()
        if orig_request_stop is not None:
            orig_request_stop(self)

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
    if orig_denoise_chunk_graph is not None:
        sess_cls._denoise_chunk_graph = _denoise_chunk_graph_deferred
    if hasattr(sess_cls, "_dit_worker"):
        sess_cls._dit_worker = _dit_worker_deferred
    if hasattr(sess_cls, "_decode_worker"):
        sess_cls._decode_worker = _decode_worker_prioritized
    if hasattr(sess_cls, "_pseudo_worker"):
        sess_cls._pseudo_worker = _pseudo_worker_deferred
    if hasattr(sess_cls, "_postprocess_worker"):
        sess_cls._postprocess_worker = _postprocess_worker_streaming
    if hasattr(sess_cls, "_drain_async_results"):
        sess_cls._drain_async_results = _drain_async_results_partial_aware
    if hasattr(sess_cls, "wait_async_result"):
        sess_cls.wait_async_result = _wait_async_result_partial_aware
    if orig_request_stop is not None:
        sess_cls.request_stop = _request_stop_wake
    sess_cls._resize_frame = _resize_frame
    sess_cls._frames_to_tensor = _frames_to_tensor
    sess_cls._chunk_last_frame_gray = staticmethod(_chunk_last_frame_gray)
    sess_cls._encode_streaming_prompt = _encode_streaming_prompt
    stream_mod._metamorph_patched = True
