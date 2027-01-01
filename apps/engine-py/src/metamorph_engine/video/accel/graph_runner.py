"""CUDA graph runner, latent stats, and VAE RNG guard hooks for JoyAI."""

from __future__ import annotations

import functools
import importlib
import logging
from typing import Any

from metamorph_engine.cuda_guard import (
    cuda_graph_capture_guard,
    cuda_rng_guard,
    no_inference_mode,
)

logger = logging.getLogger("metamorph_engine.video.accel")


def _patch_graph_runner(torch_mod: Any) -> None:
    """Hoist per-chunk text projection in CUDA graph & add `seed_prev1_only` helper."""
    try:
        gr_mod: Any = importlib.import_module("xvideo.serving.graph_runner")
    except Exception:
        return

    runner_cls = getattr(gr_mod, "StreamingGraphRunner", None)
    if runner_cls is None or getattr(gr_mod, "_metamorph_patched", False):
        return

    orig_bind = runner_cls.bind_session
    orig_seed = runner_cls.seed_from_cache

    def _bind_session(self: Any, token: int, prompt_embeds: Any) -> None:
        orig_bind(self, token, prompt_embeds)
        self._metamorph_last_prev1_id = None

    def _detach_pub_alias(
        runner: Any,
        scope_store: dict[Any, Any],
        mem_id: Any,
    ) -> dict[Any, Any] | None:
        store = scope_store.get(mem_id)
        if store is None:
            return None
        # Detach frozen anchor entries if they alias the 2-slot pub_k/pub_v ring buffer.
        sample_k = store[0]["key"] if 0 in store and isinstance(store[0], dict) else None
        pub_k = getattr(runner, "pub_k", None)
        if (
            sample_k is not None
            and pub_k is not None
            and hasattr(sample_k, "untyped_storage")
            and hasattr(pub_k, "untyped_storage")
            and sample_k.untyped_storage().data_ptr() == pub_k.untyped_storage().data_ptr()
        ):
            detached = {
                li: {
                    "key": entry["key"].clone(),
                    "value": entry["value"].clone(),
                    "pre_rope": entry.get("pre_rope", True),
                }
                for li, entry in store.items()
            }
            scope_store[mem_id] = detached
            return detached
        return store

    def _seed_from_cache(
        self: Any,
        scope_store: dict[Any, Any],
        *,
        sink_mem_id: int,
        prev1_mem_id: int,
        prev1_pos: int,
        ref_mem_id: int | None,
    ) -> None:
        _detach_pub_alias(self, scope_store, sink_mem_id)
        _detach_pub_alias(self, scope_store, prev1_mem_id)
        orig_seed(
            self,
            scope_store,
            sink_mem_id=sink_mem_id,
            prev1_mem_id=prev1_mem_id,
            prev1_pos=prev1_pos,
            ref_mem_id=ref_mem_id,
        )
        self._metamorph_last_prev1_id = prev1_mem_id

    def _seed_prev1_only(
        self: Any,
        scope_store: dict[Any, Any],
        *,
        prev1_mem_id: int,
        prev1_pos: int,
    ) -> None:
        store = _detach_pub_alias(self, scope_store, prev1_mem_id)
        if store is None:
            raise RuntimeError(f"graph seed_prev1_only: python cache missing mem_id={prev1_mem_id}")
        self._seed_segment(store, self.prev1_off, self.chunk_tokens, self._pos_freqs(prev1_pos))
        self.pool_dirty = False
        self._metamorph_last_prev1_id = prev1_mem_id

    def _capture_hoisted_txt(self: Any, *, timesteps: Any, sigmas: Any) -> None:
        tf = self.transformer
        mem_pool = torch_mod.cuda.graph_pool_handle()
        torch_mod.cuda.synchronize(self.device)

        def run_denoise() -> Any:
            with self.autocast_ctx(), tf.cache_context("cond"):
                return tf(
                    hidden_states=self.in_latent,
                    timestep=self.in_timestep,
                    encoder_hidden_states=self.in_prompt,
                    ref_video_latent=self.in_ref_latent,
                    current_temporal_ids=self.in_current_ids,
                    cached_temporal_ids=None,
                    kv_cache_mode="reuse",
                    kv_cache_scope="cond",
                    kv_cache_chunk_id=None,
                    kv_cache_selected_chunk_ids=[],
                    kv_cache_pre_rope=True,
                )[0]

        def run_store() -> None:
            with self.autocast_ctx(), tf.cache_context("cond"):
                tf(
                    hidden_states=self.in_store_latent,
                    timestep=self.in_store_timestep,
                    encoder_hidden_states=self.in_prompt,
                    current_temporal_ids=self.in_current_ids,
                    cached_temporal_ids=None,
                    kv_cache_mode="store",
                    kv_cache_scope="cond",
                    kv_cache_chunk_id=None,
                    kv_cache_selected_chunk_ids=[],
                    kv_cache_pre_rope=True,
                    skip_text_stream=True,
                )

        def run_commit() -> None:
            seg = slice(self.prev1_off, self.prev1_off + self.chunk_tokens)
            for li in range(self.num_layers):
                roped = gr_mod.apply_rotary_emb(
                    self.stage_k[li], (self.commit_cos, self.commit_sin)
                )
                self.pool_k[li, :, seg].copy_(roped)
                self.pool_v[li, :, seg].copy_(self.stage_v[li])

        ts_vals = [float(t) for t in timesteps]
        dt_vals = [float(sigmas[i + 1] - sigmas[i]) for i in range(len(ts_vals))]

        class _CompositeCudaGraph:
            """Backwards-compatible `full_graph` proxy replaying denoise then KV store/commit."""

            __slots__ = ("_denoise", "_store_commit")

            def __init__(self, denoise_graph: Any, store_commit_graph: Any) -> None:
                self._denoise = denoise_graph
                self._store_commit = store_commit_graph

            def replay(self) -> None:
                self._denoise.replay()
                self._store_commit.replay()

        def run_denoise_phase() -> Any:
            lat32 = self.in_noise.to(torch_mod.float32)
            tf._graph_kv_assembler = self._pool_assembler
            tf._graph_kv_writer = None
            has_text_embedder = hasattr(getattr(tf, "condition_embedder", None), "text_embedder")
            if has_text_embedder:
                with self.autocast_ctx():
                    tf._metamorph_precomputed_txt = tf.condition_embedder.text_embedder(
                        self.in_prompt
                    )
            try:
                for t_val, dt in zip(ts_vals, dt_vals, strict=True):
                    self.in_latent.copy_(lat32.to(self.dtype))
                    self.in_timestep.fill_(t_val)
                    pred = run_denoise()
                    lat32 = lat32 + pred.to(torch_mod.float32) * dt
            finally:
                tf._metamorph_precomputed_txt = None
                tf._graph_kv_assembler = None
            self.in_store_latent.copy_(lat32.to(self.dtype))
            return lat32

        def run_store_commit_phase() -> None:
            tf._graph_kv_assembler = None
            tf._graph_kv_writer = self._stage_writer
            try:
                run_store()
            finally:
                tf._graph_kv_writer = None
            run_commit()

        try:
            with cuda_graph_capture_guard(), no_inference_mode(torch_mod):
                run_denoise_phase()
                run_store_commit_phase()
                torch_mod.cuda.synchronize(self.device)

                g_denoise = torch_mod.cuda.CUDAGraph()
                with torch_mod.cuda.graph(
                    g_denoise, pool=mem_pool, capture_error_mode="thread_local"
                ):
                    self.out_latents = run_denoise_phase()

                g_store = torch_mod.cuda.CUDAGraph()
                with torch_mod.cuda.graph(
                    g_store, pool=mem_pool, capture_error_mode="thread_local"
                ):
                    run_store_commit_phase()

                self.denoise_graph = g_denoise
                self.store_commit_graph = g_store
                self.full_graph = _CompositeCudaGraph(g_denoise, g_store)
                torch_mod.cuda.synchronize(self.device)
        finally:
            tf._graph_kv_assembler = None
            tf._graph_kv_writer = None
            tf._metamorph_precomputed_txt = None

        self.ready = True

    runner_cls.bind_session = _bind_session
    runner_cls.seed_from_cache = _seed_from_cache
    runner_cls.seed_prev1_only = _seed_prev1_only
    runner_cls.capture = _capture_hoisted_txt
    gr_mod._metamorph_patched = True


def _patch_pipeline_latent_stats(torch_mod: Any) -> None:
    """Cache `latents_mean` / `latents_std` GPU tensors per `(device, dtype)` on `Pipeline`."""
    try:
        pipe_mod: Any = importlib.import_module("xvideo.models.pipeline")
    except Exception:
        return

    pipe_cls = getattr(pipe_mod, "Pipeline", None)
    if pipe_cls is None or getattr(pipe_mod, "_metamorph_patched", False):
        return

    def _get_stats(self: Any, device: Any, dtype: Any) -> tuple[Any, Any]:
        cache = getattr(self, "_metamorph_latent_stats_cache", None)
        if cache is None:
            cache = {}
            self._metamorph_latent_stats_cache = cache
        key = (str(device), str(dtype))
        pair = cache.get(key)
        if pair is None:
            mean = torch_mod.tensor(self.vae.config.latents_mean, device=device, dtype=dtype).view(
                1, -1, 1, 1, 1
            )
            std = torch_mod.tensor(self.vae.config.latents_std, device=device, dtype=dtype).view(
                1, -1, 1, 1, 1
            )
            pair = (mean, std)
            cache[key] = pair
        return pair

    def _normalize_latents(self: Any, latent: Any) -> Any:
        mean, std = _get_stats(self, latent.device, latent.dtype)
        return (latent - mean) / std

    def _denormalize_latents(self: Any, latent: Any) -> Any:
        mean, std = _get_stats(self, latent.device, latent.dtype)
        return latent * std + mean

    pipe_cls.normalize_latents = _normalize_latents
    pipe_cls.denormalize_latents = _denormalize_latents
    pipe_mod._metamorph_patched = True


def _patch_vae_rng_guard(torch_mod: Any) -> None:
    """Guard default-generator `DiagonalGaussianDistribution.sample` against graph capture."""
    del torch_mod
    try:
        vae_mod: Any = importlib.import_module("xvideo.models.vae.vae")
    except Exception:
        return

    dist_cls = getattr(vae_mod, "DiagonalGaussianDistribution", None)
    if (
        dist_cls is None
        or getattr(dist_cls, "_metamorph_rng_guard_patched", False)
        or not hasattr(dist_cls, "sample")
    ):
        return

    orig_sample = dist_cls.sample

    @functools.wraps(orig_sample)
    def _guarded_sample(self: Any, generator: Any = None) -> Any:
        if generator is None:
            with cuda_rng_guard():
                return orig_sample(self, generator=generator)
        return orig_sample(self, generator=generator)

    dist_cls.sample = _guarded_sample
    dist_cls._metamorph_rng_guard_patched = True
