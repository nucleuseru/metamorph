"""DiT hot-loop acceleration hooks (condition caching, RoPE/norm fusion)."""

from __future__ import annotations

import importlib
import logging
from typing import Any

logger = logging.getLogger("metamorph_engine.video.accel")


def _embed_time_only(condition_embedder: Any, timestep: Any, target_dtype: Any) -> Any:
    """Compute timestep modulation embeddings while skipping text_embedder projection."""
    t_shape = timestep.shape
    is_seq = timestep.ndim > 1
    if is_seq:
        timestep = timestep.flatten()
    t_proj = condition_embedder.timesteps_proj(timestep)
    te_dtype = next(iter(condition_embedder.time_embedder.parameters())).dtype
    if (
        t_proj.dtype != te_dtype
        and te_dtype != getattr(condition_embedder.time_embedder, "_int8_sentinel", None)
        and str(te_dtype) != "torch.int8"
    ):
        t_proj = t_proj.to(te_dtype)
    temb = condition_embedder.time_embedder(t_proj).to(dtype=target_dtype)
    timestep_proj = condition_embedder.time_proj(condition_embedder.act_fn(temb))
    if is_seq:
        timestep_proj = timestep_proj.reshape(*t_shape, timestep_proj.shape[-1])
    return timestep_proj


def _block_uses_gelu_tanh(mlp: Any) -> bool:
    net = getattr(mlp, "net", None)
    if net is None or len(net) == 0:
        return False
    return getattr(net[0], "approximate", None) == "tanh"


def _patch_dit_hot_loops(torch_mod: Any) -> None:
    """Optimize `MMDoubleStreamBlock` & `Transformer3DModel` without changing numerics."""
    try:
        dit_mod: Any = importlib.import_module("xvideo.models.dit.dit")
    except Exception:
        return

    block_cls = getattr(dit_mod, "MMDoubleStreamBlock", None)
    tf_cls = getattr(dit_mod, "Transformer3DModel", None)
    if block_cls is None or tf_cls is None or getattr(dit_mod, "_metamorph_patched", False):
        return

    sgl = dit_mod._sgl_fused

    def _fast_block_forward(
        self: Any,
        img: Any,
        txt: Any,
        vec: Any,
        vis_freqs_cis: Any = None,
        kv_cache_reader: Any = None,
        kv_cache_writer: Any = None,
        kv_cache_assembler: Any = None,
        layer_idx: int | None = None,
        skip_text_stream: bool = False,
        kv_cache_pre_rope: bool = False,
        cached_freqs_cis: Any = None,
        stop_after_kv_write: bool = False,
    ) -> tuple[Any, Any]:
        dit_mod._maybe_install_fp8_stream(self, "img")
        fp8_on = dit_mod._fp8_stream_enabled(self, "img")
        if not skip_text_stream:
            dit_mod._maybe_install_fp8_stream(self, "txt")
        fp8_txt_on = (not skip_text_stream) and dit_mod._fp8_stream_enabled(self, "txt")

        (
            img_mod1_shift,
            img_mod1_scale,
            img_mod1_gate,
            img_mod2_shift,
            img_mod2_scale,
            img_mod2_gate,
        ) = self.img_mod(vec)

        if not skip_text_stream:
            (
                txt_mod1_shift,
                txt_mod1_scale,
                txt_mod1_gate,
                txt_mod2_shift,
                txt_mod2_scale,
                txt_mod2_gate,
            ) = self.txt_mod(vec)

        img_modulated = sgl.fused_layernorm_modulate(
            img,
            shift=img_mod1_shift,
            scale=img_mod1_scale,
            weight=self.img_norm1.weight if self.img_norm1.elementwise_affine else None,
            bias=self.img_norm1.bias if self.img_norm1.elementwise_affine else None,
            eps=self.img_norm1.eps,
        )
        img_qkv = (
            self._fp8_img_attn_qkv(img_modulated) if fp8_on else self.img_attn_qkv(img_modulated)
        )
        iv = img_qkv.view(img_qkv.shape[0], img_qkv.shape[1], 3, self.heads_num, -1)
        img_q, img_k, img_v = iv[:, :, 0], iv[:, :, 1], iv[:, :, 2]

        img_k_for_cache = None
        if kv_cache_writer is not None and kv_cache_pre_rope:
            img_k_for_cache = sgl.rmsnorm_qk_bf16(
                img_k, self.img_attn_k_norm.weight, eps=self.img_attn_k_norm.eps
            )

        if stop_after_kv_write and kv_cache_writer is not None and kv_cache_pre_rope:
            kv_cache_writer(layer_idx, img_k_for_cache, img_v)
            return img, txt

        img_q, img_k = sgl.fused_qk_norm_rope_3d(
            img_q,
            img_k,
            q_norm_weight=self.img_attn_q_norm.weight,
            k_norm_weight=self.img_attn_k_norm.weight,
            freqs_cis=vis_freqs_cis,
            eps=self.img_attn_q_norm.eps,
        )
        if kv_cache_writer is not None and not kv_cache_pre_rope:
            img_k_for_cache = img_k

        if kv_cache_writer is not None:
            kv_cache_writer(layer_idx, img_k_for_cache, img_v)
            if stop_after_kv_write:
                return img, txt

        if skip_text_stream:
            q, k, v = img_q, img_k, img_v
        else:
            txt_modulated = sgl.fused_layernorm_modulate(
                txt,
                shift=txt_mod1_shift,
                scale=txt_mod1_scale,
                weight=self.txt_norm1.weight if self.txt_norm1.elementwise_affine else None,
                bias=self.txt_norm1.bias if self.txt_norm1.elementwise_affine else None,
                eps=self.txt_norm1.eps,
            )
            txt_qkv = (
                self._fp8_txt_attn_qkv(txt_modulated)
                if fp8_txt_on
                else self.txt_attn_qkv(txt_modulated)
            )
            tv = txt_qkv.view(txt_qkv.shape[0], txt_qkv.shape[1], 3, self.heads_num, -1)
            txt_q, txt_k, txt_v = tv[:, :, 0], tv[:, :, 1], tv[:, :, 2]
            if txt_q.dtype == torch_mod.bfloat16 and sgl.available():
                txt_q = sgl.rmsnorm_qk_bf16(
                    txt_q, self.txt_attn_q_norm.weight, eps=self.txt_attn_q_norm.eps
                )
                txt_k = sgl.rmsnorm_qk_bf16(
                    txt_k, self.txt_attn_k_norm.weight, eps=self.txt_attn_k_norm.eps
                )
            else:
                txt_q = self.txt_attn_q_norm(txt_q).to(txt_v.dtype)
                txt_k = self.txt_attn_k_norm(txt_k).to(txt_v.dtype)
            q = torch_mod.cat((img_q, txt_q), dim=1)
            k = torch_mod.cat((img_k, txt_k), dim=1)
            v = torch_mod.cat((img_v, txt_v), dim=1)

        if kv_cache_assembler is not None:
            cached_key, cached_value = kv_cache_assembler(
                layer_idx,
                device=q.device,
                dtype=q.dtype,
                cached_freqs_cis=cached_freqs_cis if kv_cache_pre_rope else None,
            )
        elif kv_cache_reader is not None:
            cached_key, cached_value = dit_mod._concat_kv_entries(
                kv_cache_reader(layer_idx),
                device=q.device,
                dtype=q.dtype,
                cached_freqs_cis=cached_freqs_cis if kv_cache_pre_rope else None,
            )
        else:
            cached_key = cached_value = None

        if cached_key is not None:
            k = torch_mod.cat([cached_key, k], dim=1)
            v = torch_mod.cat([cached_value, v], dim=1)

        attn = dit_mod._flash_attention4(q, k, v).flatten(2, 3)
        if skip_text_stream:
            img_attn = attn
        else:
            img_attn, txt_attn = attn[:, : img.shape[1]], attn[:, img.shape[1] :]

        img_proj_out = self._fp8_img_attn_proj(img_attn) if fp8_on else self.img_attn_proj(img_attn)
        img = sgl.fused_add_gate(img, img_proj_out, img_mod1_gate)
        img_mod2 = sgl.fused_layernorm_modulate(
            img,
            shift=img_mod2_shift,
            scale=img_mod2_scale,
            weight=self.img_norm2.weight if self.img_norm2.elementwise_affine else None,
            bias=self.img_norm2.bias if self.img_norm2.elementwise_affine else None,
            eps=self.img_norm2.eps,
        )
        if fp8_on:
            h_img = self._fp8_img_mlp_up(img_mod2)
            if hasattr(self._fp8_img_mlp_down, "forward_gelu") and _block_uses_gelu_tanh(
                self.img_mlp
            ):
                img_mlp_out = self._fp8_img_mlp_down.forward_gelu(h_img)
            else:
                img_mlp_out = self._fp8_img_mlp_down(self._img_mlp_act(h_img))
        else:
            img_mlp_out = self.img_mlp(img_mod2)
        img = sgl.fused_add_gate(img, img_mlp_out, img_mod2_gate)

        if not skip_text_stream:
            txt_proj_out = (
                self._fp8_txt_attn_proj(txt_attn) if fp8_txt_on else self.txt_attn_proj(txt_attn)
            )
            txt = sgl.fused_add_gate(txt, txt_proj_out, txt_mod1_gate)
            txt_mod2 = sgl.fused_layernorm_modulate(
                txt,
                shift=txt_mod2_shift,
                scale=txt_mod2_scale,
                weight=self.txt_norm2.weight if self.txt_norm2.elementwise_affine else None,
                bias=self.txt_norm2.bias if self.txt_norm2.elementwise_affine else None,
                eps=self.txt_norm2.eps,
            )
            if fp8_txt_on:
                h_txt = self._fp8_txt_mlp_up(txt_mod2)
                if hasattr(self._fp8_txt_mlp_down, "forward_gelu") and _block_uses_gelu_tanh(
                    self.txt_mlp
                ):
                    txt_mlp_out = self._fp8_txt_mlp_down.forward_gelu(h_txt)
                else:
                    txt_mlp_out = self._fp8_txt_mlp_down(self._txt_mlp_act(h_txt))
            else:
                txt_mlp_out = self.txt_mlp(txt_mod2)
            txt = sgl.fused_add_gate(txt, txt_mlp_out, txt_mod2_gate)

        return img, txt

    def _fast_transformer_forward(
        self: Any,
        hidden_states: Any,
        timestep: Any,
        encoder_hidden_states: Any,
        ref_video_latent: Any = None,
        current_temporal_ids: Any = None,
        cached_temporal_ids: Any = None,
        kv_cache_mode: str | None = None,
        kv_cache_scope: str | None = None,
        kv_cache_chunk_id: int | None = None,
        kv_cache_selected_chunk_ids: list[int] | None = None,
        kv_cache_pre_rope: bool = False,
        self_attn_input_mode: str | None = None,
        skip_text_stream: bool = False,
    ) -> tuple[Any, Any]:
        import math

        self._ensure_kv_cache_state()
        self.configure_inference_kv_cache(
            scope=kv_cache_scope,
            mode=kv_cache_mode,
            chunk_id=kv_cache_chunk_id,
            selected_chunk_ids=kv_cache_selected_chunk_ids,
            pre_rope=kv_cache_pre_rope,
        )

        batch_size = hidden_states.shape[0]
        patch_size = tuple(self.patch_size)
        current_patch_shape = self._get_patch_shape(hidden_states, patch_size)
        current_seq_len = math.prod(current_patch_shape)
        device = hidden_states.device

        hidden_tokens = self.img_in(hidden_states).flatten(2).transpose(1, 2)
        temporal_ids = None
        if current_temporal_ids is not None:
            current_temporal_ids = torch_mod.as_tensor(
                current_temporal_ids, device=device, dtype=torch_mod.long
            )
            assert current_temporal_ids.shape == (batch_size, current_patch_shape[0]), (
                f"`current_temporal_ids` must have shape {(batch_size, current_patch_shape[0])}, "
                f"got {tuple(current_temporal_ids.shape)}."
            )
            temporal_ids = current_temporal_ids[0]

        src_val = (
            dit_mod.SOURCE_ID_EXTRA_REF_IMAGE
            if self_attn_input_mode == dit_mod.SELF_ATTN_MODE_REF_IMAGE_CACHE
            else dit_mod.SOURCE_ID_TARGET
        )
        current_source_id = torch_mod.full(
            (current_seq_len,), src_val, device=device, dtype=torch_mod.float32
        )
        current_frame_ids = self._get_token_frame_ids(
            current_patch_shape, device, temporal_ids=temporal_ids
        )
        current_rotary = self.get_rotary_pos_embed_from_ids(
            frame_ids=current_frame_ids,
            spatial_shape=(current_patch_shape[1], current_patch_shape[2]),
        )

        latent_segments = [hidden_tokens]
        rotary_segments = [current_rotary]
        source_id_segments = [current_source_id]

        if ref_video_latent is not None:
            if ref_video_latent.shape[0] != batch_size:
                raise ValueError(
                    f"Ref video latent batch size {ref_video_latent.shape[0]} "
                    f"does not match hidden states batch size {batch_size}."
                )
            ref_video_patch_shape = self._get_patch_shape(ref_video_latent, patch_size)
            if ref_video_patch_shape[1:] != current_patch_shape[1:]:
                raise ValueError(
                    "Ref video latent spatial patch shape must match noisy latent "
                    f"spatial patch shape: {ref_video_patch_shape[1:]} != "
                    f"{current_patch_shape[1:]}."
                )
            ref_video_tokens = self.img_in(ref_video_latent).flatten(2).transpose(1, 2)
            video_frame_ids = self._get_token_frame_ids(
                ref_video_patch_shape, device, temporal_ids=temporal_ids
            )
            latent_segments.append(ref_video_tokens)
            rotary_segments.append(
                self.get_rotary_pos_embed_from_ids(
                    frame_ids=video_frame_ids,
                    spatial_shape=(ref_video_patch_shape[1], ref_video_patch_shape[2]),
                )
            )
            source_id_segments.append(
                torch_mod.full(
                    (ref_video_tokens.shape[1],),
                    dit_mod.SOURCE_ID_EDIT_CONDITION,
                    device=device,
                    dtype=torch_mod.float32,
                )
            )

        img = (
            torch_mod.cat(latent_segments, dim=1)
            if len(latent_segments) > 1
            else hidden_tokens.contiguous()
        )
        visual_source_id = torch_mod.cat(source_id_segments, dim=0).unsqueeze(0)
        cos_3d = (
            torch_mod.cat([rot[0] for rot in rotary_segments], dim=0).unsqueeze(0)
            if len(rotary_segments) > 1
            else current_rotary[0].unsqueeze(0)
        )
        sin_3d = (
            torch_mod.cat([rot[1] for rot in rotary_segments], dim=0).unsqueeze(0)
            if len(rotary_segments) > 1
            else current_rotary[1].unsqueeze(0)
        )

        head_dim = self.hidden_size // self.heads_num
        cos_role, sin_role = self.generate_source_id_rope(
            source_id=visual_source_id,
            head_dim=head_dim,
            device=cos_3d.device,
            dtype=cos_3d.dtype,
        )
        new_cos = cos_3d * cos_role - sin_3d * sin_role
        new_sin = sin_3d * cos_role + cos_3d * sin_role
        # Pre-halve and cast vis_freqs_cis once per forward instead of slicing per block.
        if img.dtype == torch_mod.bfloat16 and new_cos.shape[0] == 1:
            vis_freqs_cis = (
                new_cos.squeeze(0)[..., ::2].to(torch_mod.bfloat16).contiguous(),
                new_sin.squeeze(0)[..., ::2].to(torch_mod.bfloat16).contiguous(),
            )
        else:
            vis_freqs_cis = (new_cos, new_sin)

        precomputed_txt = getattr(self, "_metamorph_precomputed_txt", None)
        target_dtype = (
            encoder_hidden_states.dtype if encoder_hidden_states is not None else img.dtype
        )
        if skip_text_stream:
            vec = _embed_time_only(self.condition_embedder, timestep, target_dtype)
            txt = None
        elif precomputed_txt is not None:
            vec = _embed_time_only(self.condition_embedder, timestep, target_dtype)
            txt = precomputed_txt
        else:
            vec, txt = self.condition_embedder(timestep, encoder_hidden_states)
        vec = vec.unflatten(-1, (dit_mod.NUM_MODULATION_CHUNKS, -1))

        use_memo = bool(
            kv_cache_pre_rope
            and cached_temporal_ids is not None
            and kv_cache_mode in {"reuse", "reuse_store"}
        )
        assembly_stamp = None
        if use_memo:
            cached_ids_src = torch_mod.as_tensor(cached_temporal_ids, dtype=torch_mod.long)
            temporal_sig = (
                tuple(cached_ids_src.shape),
                tuple(cached_ids_src.reshape(-1).tolist()),
            )
            assembly_stamp = (
                self._kv_cache_scope,
                tuple(self._kv_cache_selected_chunk_ids or ()),
                bool(self._kv_cache_pre_rope),
                temporal_sig,
                self._kv_cache_generation,
            )

        cached_freqs_cis = None
        if use_memo and assembly_stamp == self._kv_assembly_version:
            cached_freqs_cis = self._kv_assembly_freqs
        elif kv_cache_pre_rope and cached_temporal_ids is not None:
            cached_ids_tensor = torch_mod.as_tensor(
                cached_temporal_ids, device=device, dtype=torch_mod.long
            )
            cached_frame_ids = self._get_token_frame_ids(
                (cached_ids_tensor.shape[1], current_patch_shape[1], current_patch_shape[2]),
                device,
                temporal_ids=cached_ids_tensor[0],
            )
            cached_vis_freqs = self.get_rotary_pos_embed_from_ids(
                frame_ids=cached_frame_ids,
                spatial_shape=(current_patch_shape[1], current_patch_shape[2]),
            )
            cached_freqs_cis = (
                cached_vis_freqs[0].unsqueeze(0),
                cached_vis_freqs[1].unsqueeze(0),
            )
            if use_memo:
                self._kv_assembly_version = assembly_stamp
                self._kv_assembly_freqs = cached_freqs_cis
                self._kv_assembly_cache = {}

        graph_assembler = getattr(self, "_graph_kv_assembler", None)
        graph_writer = getattr(self, "_graph_kv_writer", None)
        kv_reader_fn = (
            self._read_layer_kv_cache if kv_cache_mode in {"reuse", "reuse_store"} else None
        )
        kv_writer_fn = (
            graph_writer
            if graph_writer is not None
            else (self._write_layer_kv_cache if kv_cache_mode in {"store", "reuse_store"} else None)
        )
        kv_assembler_fn = (
            graph_assembler
            if graph_assembler is not None
            else (self._assemble_layer_kv_cache_cached if use_memo else None)
        )

        store_only_no_out = bool(
            skip_text_stream and kv_cache_mode == "store" and kv_writer_fn is not None
        )
        last_layer = len(self.double_blocks) - 1
        for layer_idx, block in enumerate(self.double_blocks):
            img, txt = block(
                img,
                txt,
                vec,
                vis_freqs_cis,
                layer_idx=layer_idx,
                kv_cache_reader=None if graph_assembler is not None else kv_reader_fn,
                kv_cache_writer=kv_writer_fn,
                kv_cache_assembler=kv_assembler_fn,
                skip_text_stream=skip_text_stream,
                kv_cache_pre_rope=kv_cache_pre_rope,
                cached_freqs_cis=cached_freqs_cis,
                stop_after_kv_write=(store_only_no_out and layer_idx == last_layer),
            )

        if store_only_no_out:
            return hidden_states, txt

        img = img[:, :current_seq_len]
        img = self.proj_out(self.norm_out(img))
        img = self.unpatchify(
            img, current_patch_shape[0], current_patch_shape[1], current_patch_shape[2]
        )
        return (img, txt)

    block_cls.forward = _fast_block_forward
    tf_cls.forward = _fast_transformer_forward
    dit_mod._metamorph_patched = True
