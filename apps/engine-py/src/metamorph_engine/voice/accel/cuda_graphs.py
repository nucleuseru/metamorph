"""CUDA graph capture/replay caches for XLSR, CFM, and HiFT vocoder stages."""

from __future__ import annotations

import contextlib
import functools
import logging
import sys
from collections import OrderedDict
from collections.abc import Callable, Generator
from typing import Any

from metamorph_engine.cuda_guard import (
    cuda_graph_capture_guard,
    cuda_rng_guard,
    no_inference_mode,
)
from metamorph_engine.voice.accel.dit_cfm import solve_euler_fast as _default_solve_euler_fast

logger = logging.getLogger("metamorph_engine.voice.accel")


def _solve_euler_fast(*args: Any, **kwargs: Any) -> Any:
    pkg = sys.modules.get("metamorph_engine.voice.accel")
    fn = (
        getattr(pkg, "solve_euler_fast", _default_solve_euler_fast)
        if pkg is not None
        else _default_solve_euler_fast
    )
    return fn(*args, **kwargs)


class _BaseCudaGraphCache:
    """Small LRU cache of captured CUDA graphs with graceful fallback to eager execution."""

    def __init__(self, torch_mod: Any, device: Any, *, enabled: bool, maxsize: int = 2) -> None:
        self._torch = torch_mod
        self._device = device
        self._enabled = bool(enabled)
        self._maxsize = max(1, int(maxsize))
        self._entries: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
        self._failed_keys: set[tuple[Any, ...]] = set()

    def _cuda_graph_supported(self) -> bool:
        if not self._enabled or getattr(self._device, "type", None) != "cuda":
            return False
        cuda_mod = getattr(self._torch, "cuda", None)
        return (
            cuda_mod is not None and hasattr(cuda_mod, "CUDAGraph") and hasattr(cuda_mod, "graph")
        )

    def clear(self) -> None:
        self._entries.clear()
        self._failed_keys.clear()

    def _store_entry(self, key: tuple[Any, ...], entry: Any) -> None:
        if key in self._entries:
            self._entries.move_to_end(key)
            self._entries[key] = entry
            return
        while len(self._entries) >= self._maxsize:
            self._entries.popitem(last=False)
        self._entries[key] = entry

    @contextlib.contextmanager
    def _replay_stream_ctx(self, stream: Any) -> Generator[None]:
        cuda_mod = getattr(self._torch, "cuda", None)
        if stream is None or cuda_mod is None or not hasattr(cuda_mod, "stream"):
            yield
            return
        caller_stream = (
            cuda_mod.current_stream(self._device) if hasattr(cuda_mod, "current_stream") else None
        )
        with cuda_mod.stream(stream):
            if (
                caller_stream is not None
                and stream is not caller_stream
                and hasattr(stream, "wait_stream")
            ):
                stream.wait_stream(caller_stream)
            yield

    def _capture_with_stream(
        self,
        key: tuple[Any, ...],
        stream: Any,
        fn: Callable[[], Any],
    ) -> tuple[Any, Any] | None:
        torch_mod = self._torch
        caller_stream = (
            torch_mod.cuda.current_stream(self._device)
            if hasattr(torch_mod.cuda, "current_stream")
            else None
        )
        capture_stream = stream
        if capture_stream is None and hasattr(torch_mod.cuda, "Stream"):
            capture_stream = torch_mod.cuda.Stream(device=self._device)
        stream_ctx = (
            torch_mod.cuda.stream(capture_stream)
            if capture_stream is not None
            else contextlib.nullcontext()
        )
        try:
            with cuda_graph_capture_guard(), no_inference_mode(torch_mod), stream_ctx:
                if (
                    capture_stream is not None
                    and caller_stream is not None
                    and capture_stream is not caller_stream
                    and hasattr(capture_stream, "wait_stream")
                ):
                    capture_stream.wait_stream(caller_stream)
                fn()
                fn()
                torch_mod.cuda.synchronize(self._device)
                graph = torch_mod.cuda.CUDAGraph()
                out: Any
                graph_kwargs: dict[str, Any] = {"capture_error_mode": "thread_local"}
                if capture_stream is not None:
                    graph_kwargs["stream"] = capture_stream
                try:
                    graph_ctx = torch_mod.cuda.graph(graph, **graph_kwargs)
                except TypeError:
                    graph_kwargs.pop("capture_error_mode", None)
                    graph_ctx = torch_mod.cuda.graph(graph, **graph_kwargs)
                with graph_ctx:
                    out = fn()
                # CUDA graph capture records kernels without executing them, so `out` holds
                # uninitialized allocator memory until the captured graph is replayed once.
                graph.replay()
                torch_mod.cuda.synchronize(self._device)
            return graph, out
        except Exception as exc:
            self._failed_keys.add(key)
            logger.warning("CUDA graph capture failed for key=%s, staying eager: %s", key, exc)
            return None


class XlsrGraphCache(_BaseCudaGraphCache):
    """CUDA graph cache for fixed-length streaming XLSR feature extraction."""

    def __init__(
        self,
        torch_mod: Any,
        device: Any,
        semantic_fn_eager: Callable[[Any], Any],
        *,
        enabled: bool,
        maxsize: int = 2,
    ) -> None:
        super().__init__(torch_mod, device, enabled=enabled, maxsize=maxsize)
        self._semantic_fn_eager = semantic_fn_eager

    def run(self, waves_16k: Any, *, stream: Any = None) -> Any:
        if not self._cuda_graph_supported():
            return self._semantic_fn_eager(waves_16k)
        key = (int(waves_16k.shape[0]), int(waves_16k.shape[1]), str(waves_16k.dtype))
        if key in self._failed_keys:
            return self._semantic_fn_eager(waves_16k)

        entry = self._entries.get(key)
        if entry is None:
            with no_inference_mode(self._torch), self._replay_stream_ctx(stream):
                in_wav = self._torch.empty_like(waves_16k)
                in_wav.copy_(waves_16k)
            captured = self._capture_with_stream(
                key,
                stream,
                lambda: self._semantic_fn_eager(in_wav),
            )
            if captured is None:
                return self._semantic_fn_eager(waves_16k)
            graph, out_hidden = captured
            entry = (graph, in_wav, out_hidden)
            self._store_entry(key, entry)
            with self._replay_stream_ctx(stream):
                return out_hidden.clone()

        self._entries.move_to_end(key)
        graph, in_wav, out_hidden = entry
        with self._replay_stream_ctx(stream):
            in_wav.copy_(waves_16k)
            graph.replay()
            return out_hidden.clone()


class CfmGraphCache(_BaseCudaGraphCache):
    """Pure CUDA graph cache capturing the full hoisted 20-step Seed-VC Euler ODE solve."""

    def __init__(
        self,
        torch_mod: Any,
        torch_f: Any,
        device: Any,
        dtype: Any,
        model: Any,
        *,
        enabled: bool,
        maxsize: int = 2,
    ) -> None:
        super().__init__(torch_mod, device, enabled=enabled, maxsize=maxsize)
        self._torch_f = torch_f
        self._dtype = dtype
        self._model = model

    def _eager_cfm(
        self,
        cat_cond: Any,
        mel2: Any,
        style2: Any,
        *,
        diffusion_steps: int,
        cfg_rate: float,
    ) -> Any:
        torch_mod = self._torch
        cfm = self._model.cfm
        with torch_mod.autocast(device_type=self._device.type, dtype=self._dtype):
            if getattr(cfm, "_metamorph_patched_cfm", False) and hasattr(cfm, "solve_euler"):
                bsz, total_t = cat_cond.size(0), cat_cond.size(1)
                with cuda_rng_guard():
                    z = torch_mod.randn([bsz, cfm.in_channels, total_t], device=cat_cond.device)
                t_span = torch_mod.linspace(0, 1, diffusion_steps + 1, device=cat_cond.device)
                vc_target = _solve_euler_fast(
                    cfm,
                    z,
                    mel2,
                    cat_cond,
                    style2,
                    t_span,
                    cfg_rate,
                    torch_mod=torch_mod,
                    torch_f=self._torch_f,
                )
            else:
                x_lens = torch_mod.LongTensor([cat_cond.size(1)]).to(mel2.device)
                with cuda_rng_guard():
                    vc_target = cfm.inference(
                        cat_cond,
                        x_lens,
                        mel2,
                        style2,
                        None,
                        n_timesteps=diffusion_steps,
                        inference_cfg_rate=cfg_rate,
                    )
            return vc_target[:, :, mel2.size(-1) :]

    def run(
        self,
        cat_cond: Any,
        mel2: Any,
        style2: Any,
        *,
        diffusion_steps: int,
        cfg_rate: float,
        stream: Any = None,
    ) -> Any:
        cfm = self._model.cfm
        est = getattr(cfm, "estimator", None)
        can_graph = (
            self._cuda_graph_supported()
            and bool(getattr(cfm, "_metamorph_patched_cfm", False))
            and not getattr(est, "is_causal", False)
            and getattr(est, "final_layer_type", None) == "mlp"
            and cat_cond.size(0) == 1
        )
        if not can_graph:
            return self._eager_cfm(
                cat_cond,
                mel2,
                style2,
                diffusion_steps=diffusion_steps,
                cfg_rate=cfg_rate,
            )

        cfg_q = round(float(cfg_rate), 4)
        key = (
            int(cat_cond.size(1)),
            int(mel2.size(-1)),
            int(diffusion_steps),
            cfg_q,
            str(self._dtype),
        )
        if key in self._failed_keys:
            return self._eager_cfm(
                cat_cond,
                mel2,
                style2,
                diffusion_steps=diffusion_steps,
                cfg_rate=cfg_rate,
            )

        entry = self._entries.get(key)
        if entry is None:
            torch_mod = self._torch
            prompt_len = int(mel2.size(-1))
            total_t = int(cat_cond.size(1))
            with no_inference_mode(torch_mod), self._replay_stream_ctx(stream):
                in_mu = torch_mod.empty_like(cat_cond)
                in_prompt = torch_mod.empty_like(mel2)
                in_style = torch_mod.empty_like(style2)
                in_noise = torch_mod.empty((1, cfm.in_channels, total_t), device=self._device)
                t_span = torch_mod.linspace(0, 1, diffusion_steps + 1, device=self._device)

                in_mu.copy_(cat_cond)
                in_prompt.copy_(mel2)
                in_style.copy_(style2)
                with cuda_rng_guard():
                    in_noise.normal_()

            def _run_step_graph() -> Any:
                with torch_mod.autocast(device_type="cuda", dtype=self._dtype):
                    return _solve_euler_fast(
                        cfm,
                        in_noise,
                        in_prompt,
                        in_mu,
                        in_style,
                        t_span,
                        cfg_q,
                        torch_mod=torch_mod,
                        torch_f=self._torch_f,
                    )

            captured = self._capture_with_stream(key, stream, _run_step_graph)
            if captured is None:
                return self._eager_cfm(
                    cat_cond,
                    mel2,
                    style2,
                    diffusion_steps=diffusion_steps,
                    cfg_rate=cfg_rate,
                )
            graph, out_full = captured
            entry = (graph, in_mu, in_prompt, in_style, in_noise, t_span, out_full, prompt_len)
            self._store_entry(key, entry)
            with self._replay_stream_ctx(stream):
                return out_full[:, :, prompt_len:].clone()

        self._entries.move_to_end(key)
        graph, in_mu, in_prompt, in_style, in_noise, _t_span, out_full, prompt_len = entry
        with self._replay_stream_ctx(stream):
            in_mu.copy_(cat_cond)
            in_prompt.copy_(mel2)
            in_style.copy_(style2)
            with cuda_rng_guard():
                in_noise.normal_()
            graph.replay()
            return out_full[:, :, prompt_len:].clone()


class HiftGraphCache(_BaseCudaGraphCache):
    """CUDA graph cache for fixed-shape sliced HiFT vocoder inference."""

    def __init__(
        self,
        torch_mod: Any,
        device: Any,
        vocoder_fn: Any,
        *,
        enabled: bool,
        maxsize: int = 2,
    ) -> None:
        super().__init__(torch_mod, device, enabled=enabled, maxsize=maxsize)
        self._vocoder_fn = vocoder_fn

    def run(self, mel_fp32: Any, *, stream: Any = None) -> Any:
        is_patched_hift = bool(getattr(self._vocoder_fn, "_metamorph_patched_hift", False))
        if not is_patched_hift or not self._cuda_graph_supported():
            with cuda_rng_guard():
                return self._vocoder_fn(mel_fp32).squeeze()

        key = (int(mel_fp32.shape[0]), int(mel_fp32.shape[1]), int(mel_fp32.shape[2]))
        if key in self._failed_keys:
            with cuda_rng_guard():
                return self._vocoder_fn(mel_fp32).squeeze()

        entry = self._entries.get(key)
        if entry is None:
            with no_inference_mode(self._torch), self._replay_stream_ctx(stream):
                in_mel = self._torch.empty_like(mel_fp32)
                in_mel.copy_(mel_fp32)
            captured = self._capture_with_stream(
                key,
                stream,
                functools.partial(self._vocoder_fn, in_mel),
            )
            if captured is None:
                with cuda_rng_guard():
                    return self._vocoder_fn(mel_fp32).squeeze()
            graph, out_wave = captured
            entry = (graph, in_mel, out_wave)
            self._store_entry(key, entry)
            with self._replay_stream_ctx(stream):
                return out_wave.clone().squeeze()

        self._entries.move_to_end(key)
        graph, in_mel, out_wave = entry
        with self._replay_stream_ctx(stream):
            in_mel.copy_(mel_fp32)
            with cuda_rng_guard():
                graph.replay()
            return out_wave.clone().squeeze()
