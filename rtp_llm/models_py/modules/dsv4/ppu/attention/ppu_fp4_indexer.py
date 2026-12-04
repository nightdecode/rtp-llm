"""PPU FP4 Indexer, retaining RTP's instance and pool lifecycle."""

import os

import torch
import torch.nn.functional as F

_DECODE_INDEXER_BF16_TOPK = os.environ.get(
    "DSV4_PPU_DECODE_INDEXER_BF16_TOPK", "1"
).strip().lower() not in ("0", "false", "off")
from rtp_llm.models_py.distributed.collective_torch import Group, all_gather
from rtp_llm.models_py.kernels.ppu.attention.ppu_fp4_indexer_cache import (
    build_decode_plan,
    build_plans,
    gather_k,
    gather_k_cp_padded,
    write_states,
)
from rtp_llm.models_py.kernels.ppu.attention.ppu_inverse_rope import (
    inverse_rope_inplace,
)
from rtp_llm.models_py.kernels.ppu.jit.ppu_fp4_indexer import (
    compress4,
    compress4_decode,
    norm_rope_store,
    paged_score,
    paged_score_schedule,
    quantize_q,
    topk_bf16,
    topk_bf16_translate,
    topk_decode,
)
from rtp_llm.models_py.modules.dsv4._profiler import record_function_range
from rtp_llm.models_py.modules.dsv4.ppu.attention.decode_query import (
    slice_compressor_query,
)
from rtp_llm.models_py.modules.dsv4.ppu.attention.fp8.attention import AttentionFP8
from rtp_llm.models_py.modules.dsv4.ppu.attention.fp8.compressor import (
    CompressorFP8,
    _build_cp_full_state_read_cache,
    _cp_sliced_state_read_needed,
    _linear_bf16_bf16_fp32,
)
from rtp_llm.models_py.modules.dsv4.ppu.attention.fp8.indexer import IndexerFP8
from rtp_llm.utils.model_weight import W


class PpuFP4Compressor(CompressorFP8):
    def try_forward_decode_queries(self, x, meta):
        """Use one warp per request for chronological MTP C4 state updates."""
        if not getattr(self, "_fuse_decode_queries", False):
            return False
        if self._state_pool_3d is None or self._kv_pool_view is None:
            return False
        from rtp_llm.models_py.kernels.ppu.jit.ppu_fp4_indexer import (
            project_compress4_decode_queries_store,
        )

        return project_compress4_decode_queries_store(
            self._state_pool_3d,
            x,
            self._wkv_wgate_fused,
            self.ape,
            self.norm.weight,
            self.norm_eps,
            torch.view_as_real(self.freqs_cis).flatten(-2),
            meta,
            self._state_block_table,
            self._state_eb,
            self._state_tokens_per_block,
            self._kv_pool_view,
            self._kv_eb,
            fold_projection=getattr(self, "_fold_decode_projection", False),
        )

    def __init__(self, *args, compressor_weights, **kwargs):
        super().__init__(*args, compressor_weights=compressor_weights, **kwargs)
        if (self.head_dim, self.rope_head_dim, self.compress_ratio) != (128, 64, 4):
            raise ValueError("FP4 Indexer compressor requires head128/rope64/C4")
        self._pool_entry_bytes = 68
        self.norm.weight = torch.nn.Parameter(
            compressor_weights["norm"].float().contiguous(), requires_grad=False
        )
        # SG reorders overlap/current APE rows once after loading, privately.
        self.ape = torch.nn.Parameter(
            torch.cat(self.ape.chunk(2, dim=-1), dim=0).contiguous(),
            requires_grad=False,
        )

    def _get_dummy_c4_state(self, device):
        cached = getattr(self, "_dummy_c4_state", None)
        if cached is None or cached.device != device:
            cached = torch.zeros((1, 4, 512), dtype=torch.float32, device=device)
            self._dummy_c4_state = cached
        return cached

    def _launch(self, kv_flat, score_flat, meta, seq_start=None):
        if self._state_pool_3d is None or self._kv_pool_view is None:
            return
        cp_sharded = (
            self._cp_ctx is not None
            and self._cp_ctx.cp_size > 1
            and getattr(self._cp_ctx, "kv_cache_sharded", False)
        )
        n = kv_flat.shape[0]
        if not n:
            return
        # Parent projection supplies two views of one contiguous FP32 [N,512].
        if (
            kv_flat.stride() != (512, 1)
            or score_flat.stride() != (512, 1)
            or score_flat.data_ptr() != kv_flat.data_ptr() + 256 * 4
        ):
            raise ValueError("FP4 compressor requires the fused KV/score projection")
        fused = kv_flat.as_strided((n, 512), (512, 1))
        if cp_sharded:
            cp_size = int(self._cp_ctx.cp_size)
            full_state_eb = self._state_eb * cp_size
            use_varlen_raw = (
                meta.is_batched
                and meta.seq_start_per_req is not None
                and meta.cu_seq_per_req is not None
            )
            raw_disabled = (seq_start is None) and not use_varlen_raw
            if _cp_sliced_state_read_needed(meta, self._cp_ctx, raw_disabled):
                with record_function_range("dsv4.ppu.fp4.indexer.cp_gather_state"):
                    read_state, read_bt = _build_cp_full_state_read_cache(
                        self._state_pool_3d,
                        self._state_block_table,
                        cp_size,
                        seq_start_per_req=(
                            meta.seq_start_per_req if use_varlen_raw else None
                        ),
                        token_count=(1 + int(self.overlap)) * self.compress_ratio,
                        state_tokens_per_block=self._state_tokens_per_block,
                        selection_cache_key=meta,
                    )
            else:
                # No prefix history to read (buffer_len == 0 for every token):
                # satisfy compress4's [*, 4, 512] matcher without gathering.
                read_state = self._get_dummy_c4_state(fused.device)
                read_bt = self._state_block_table
            c, _, slots = build_plans(
                meta,
                read_bt,
                full_state_eb,
                self._state_tokens_per_block,
                seq_start,
            )
            empty_w = torch.empty((0, 8), dtype=torch.uint8, device=fused.device)
            # Compress (read prefix history) before writing new local states so
            # ring wrap-around cannot overwrite unread prefix history.
            with record_function_range("dsv4.ppu.fp4.indexer.compress"):
                compressed = compress4(read_state, fused, self.ape, c, empty_w)
            if meta.state_slots is not None:
                with record_function_range("dsv4.ppu.fp4.indexer.write_states"):
                    write_states(fused, self._state_pool_3d, meta.state_slots)
        else:
            c, w, slots = build_plans(
                meta,
                self._state_block_table,
                self._state_eb,
                self._state_tokens_per_block,
                seq_start,
            )
            with record_function_range("dsv4.ppu.fp4.indexer.compress"):
                compressed = compress4(self._state_pool_3d, fused, self.ape, c, w)
        freqs = torch.view_as_real(self.freqs_cis).flatten(-2)
        with record_function_range("dsv4.ppu.fp4.indexer.norm_rope_store"):
            norm_rope_store(
                compressed,
                c,
                self.norm.weight,
                self.norm_eps,
                freqs,
                slots,
                self._kv_pool_view,
                self._kv_eb,
            )

    def forward_decode_vectorized(self, x, start_pos, meta=None, position_ids=None):
        if x.ndim != 3 or x.shape[1] != 1:
            raise ValueError("FP4 Decode compressor requires one token per request")
        if meta is None or meta.positions.numel() != x.shape[0]:
            raise ValueError("FP4 Decode compressor requires step-level metadata")
        if self._state_pool_3d is None or self._kv_pool_view is None:
            raise RuntimeError("FP4 Decode compressor pools were not bound")
        if not x.shape[0]:
            return
        fused = _linear_bf16_bf16_fp32(
            x, self._wkv_wgate_fused, linear_op=self._bf16_fp32_linear
        ).reshape(x.shape[0], 512)
        plan, slots = build_decode_plan(
            meta, self._state_block_table, self._state_eb, self._state_tokens_per_block
        )
        if getattr(self, "_fuse_decode_store", False):
            from rtp_llm.models_py.kernels.ppu.jit.ppu_fp4_indexer import (
                compress4_decode_store,
            )

            if compress4_decode_store(
                self._state_pool_3d,
                fused,
                self.ape,
                plan,
                self.norm.weight,
                self.norm_eps,
                torch.view_as_real(self.freqs_cis).flatten(-2),
                slots,
                self._kv_pool_view,
                self._kv_eb,
            ):
                return
        compressed = compress4_decode(self._state_pool_3d, fused, self.ape, plan)
        norm_rope_store(
            compressed,
            plan,
            self.norm.weight,
            self.norm_eps,
            torch.view_as_real(self.freqs_cis).flatten(-2),
            slots,
            self._kv_pool_view,
            self._kv_eb,
            is_decode=True,
        )


class PpuFP4Indexer(IndexerFP8):
    CACHE_ENTRY_BYTES = 68
    _request_local_scoring = True
    _batch_mtp_queries = False

    def __init__(self, *args, layer_weights, **kwargs):
        super().__init__(
            *args,
            layer_weights=layer_weights,
            compressor_factory=PpuFP4Compressor,
            **kwargs,
        )
        import deep_gemm

        if not callable(getattr(deep_gemm, "fp8_fp4_mqa_logits", None)):
            raise RuntimeError("PPU DeepGEMM FP4 MQA is required")
        self._score = deep_gemm.fp8_fp4_mqa_logits
        self._score_precompiled = getattr(deep_gemm, "_C", None) is not None
        self._dg_bf16_gemm_nt = (
            getattr(deep_gemm, "bf16_gemm_nt", None)
            if os.environ.get("DSV4_PPU_DG_BF16_SMALL_M", "1").strip().lower()
            not in ("0", "false", "off")
            else None
        )
        self.weights_proj = (
            layer_weights[W.v4_indexer_weights_proj_w].to(torch.bfloat16).contiguous()
        )
        self.weight_scale = self.softmax_scale * self.n_heads**-0.5
        if self._score_precompiled:
            from rtp_llm.models_py.kernels.ppu.jit.ppu_fp4_indexer import (
                _get_fused_q_bf16w_runtime,
                _get_fused_topk_translate_runtime,
            )

            try:
                _get_fused_q_bf16w_runtime(torch.int32, int(self.n_heads))
                _get_fused_q_bf16w_runtime(torch.int64, int(self.n_heads))
                _get_fused_topk_translate_runtime(True)
            except Exception:
                pass

    def _project_weights(self, x_2d: torch.Tensor) -> torch.Tensor:
        if (
            callable(self._dg_bf16_gemm_nt)
            and x_2d.is_cuda
            and x_2d.ndim == 2
            and x_2d.dtype == torch.bfloat16
            and self.weights_proj.dtype == torch.bfloat16
            and 0 < x_2d.shape[0] <= 128
            and self.weights_proj.shape[0] % 8 == 0
            and x_2d.shape[1] % 64 == 0
        ):
            x_c = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
            out = torch.empty(
                (x_c.shape[0], self.weights_proj.shape[0]),
                device=x_2d.device,
                dtype=torch.bfloat16,
            )
            self._dg_bf16_gemm_nt(x_c, self.weights_proj, out)
            return out
        return F.linear(x_2d, self.weights_proj)

    def _gather_k_cp_sharded(self, meta):
        plan = getattr(meta, "indexer_cp_plan", None)
        if plan is None:
            raise RuntimeError(
                "FP4 Indexer CP-sharded gather requires prebuilt indexer_cp_plan"
            )
        local_packed = gather_k_cp_padded(
            self._kv_pool_view,
            meta.block_table_i32,
            plan.per_req_local_kv_lens,
            plan.per_req_actual_local_kv_lens,
            plan.total_local_T,
            self._kv_eb,
        )
        with record_function_range("dsv4.cp.all_gather.fp4_indexer_k.launch"):
            gathered = all_gather(local_packed, group=Group.TP)
        with record_function_range("dsv4.cp.all_gather.fp4_indexer_k.restore"):
            restored = gathered.index_select(0, plan.restore_indices)
            k = restored[:, :64].contiguous().view(torch.int8)
            ks = restored[:, 64:].contiguous().view(torch.int32)
        return k, ks

    def _forward_prefill_impl(
        self,
        x,
        qr,
        attention_inputs,
        *,
        workspace=None,
        nested_pending=None,
        use_pending_nested=False,
        before_gather_k=None,
    ):
        meta = attention_inputs
        cp_sharded = (
            self._cp_ctx is not None
            and self._cp_ctx.cp_size > 1
            and getattr(self._cp_ctx, "kv_cache_sharded", False)
        )
        if cp_sharded and meta.T > 0 and getattr(meta, "indexer_cp_plan", None) is None:
            raise RuntimeError(
                "PpuFP4Indexer CP-sharded prefill requires attention_inputs.indexer_cp_plan"
            )
        if (
            self._kv_pool_view is None
            or self._kv_block_table is None
            or self._kv_eb <= 0
        ):
            if use_pending_nested:
                self.compressor.finish_prefill(nested_pending)
            return torch.empty((*x.shape[:-1], 0), device=x.device, dtype=torch.int32)
        self.compressor.freqs_cis = self.freqs_cis
        self._propagate_pool_to_nested()
        try:
            with record_function_range("dsv4.ppu.fp4.indexer.q_projection"):
                q = (
                    self._compute_indexer_q(qr, meta.freqs_cis_slice, apply_rope=False)
                    .reshape(meta.M, self.n_heads, 128)
                    .contiguous()
                )
            if use_pending_nested:
                with record_function_range("dsv4.ppu.fp4.indexer.nested_compressor"):
                    self.compressor.finish_prefill(nested_pending)
            else:
                self.compressor(
                    x, meta.sp_int, meta=meta.compressor_meta, workspace=workspace
                )
            if meta.T == 0:
                return torch.empty(
                    (*x.shape[:-1], 0), device=x.device, dtype=torch.int32
                )
            q_positions = getattr(meta, "positions_d", None)
            if q_positions is None:
                q_positions = meta.compressor_meta.positions
            with record_function_range("dsv4.ppu.fp4.indexer.weights_quant_q"):
                weights = F.linear(x.reshape(meta.M, -1), self.weights_proj)
                q, qs, weights = quantize_q(
                    q,
                    weights,
                    self.weight_scale,
                    torch.view_as_real(self.freqs_cis).flatten(-2),
                    q_positions,
                )
            if before_gather_k is not None:
                with record_function_range("dsv4.ppu.fp4.indexer.before_gather_k"):
                    before_gather_k()
            with record_function_range("dsv4.ppu.fp4.indexer.gather_k"):
                if cp_sharded:
                    k, ks = self._gather_k_cp_sharded(meta)
                else:
                    k, ks = gather_k(
                        self._kv_pool_view,
                        meta.block_table_i32,
                        meta.cu_kv_seqlens,
                        meta.T,
                        self._kv_eb,
                    )
            out = torch.empty(
                (meta.M, self.index_topk), device=x.device, dtype=torch.int32
            )
            chunk = self._prefill_score_chunk_rows or meta.M
            # Varlen K is gathered once in request-concatenated order, but score
            # each request against only its own K slice. Besides matching the
            # per-request index contract, this avoids a B-times-wider logits
            # tensor for B long contexts (SGLang uses the same request-bounded
            # sparse-indexer chunking strategy). Graph capture keeps the legacy
            # fixed-shape global path through request_score_slices=None.
            request_slices = meta.request_score_slices or ((0, meta.M, 0, meta.T),)
            for q_begin, q_end, k_begin, k_end in request_slices:
                request_k = k[k_begin:k_end]
                request_k_scale = ks[k_begin:k_end]
                for start in range(q_begin, q_end, chunk):
                    end = min(q_end, start + chunk)
                    local_ks = meta.ks[start:end] - k_begin
                    local_ke = meta.ke[start:end] - k_begin
                    with record_function_range("dsv4.ppu.fp4.indexer.score"):
                        if getattr(self, "_score_precompiled", False):
                            logits = self._score(
                                (q[start:end], qs[start:end].squeeze(-1)),
                                (request_k, request_k_scale.squeeze(-1)),
                                weights[start:end].to(torch.bfloat16),
                                local_ks,
                                local_ke,
                                int(k_end - k_begin),
                            )
                        else:
                            logits = self._score(
                                (q[start:end], qs[start:end]),
                                (request_k, request_k_scale),
                                weights[start:end],
                                local_ks,
                                local_ke,
                                clean_logits=False,
                                logits_dtype=torch.bfloat16,
                            )
                    with record_function_range("dsv4.ppu.fp4.indexer.topk"):
                        topk_bf16(logits, local_ks, local_ke, out[start:end])
                    del logits
            return out.view(*x.shape[:-1], self.index_topk)
        finally:
            self._clear_nested_pool()

    def forward(
        self,
        x,
        qr,
        attention_inputs,
        *,
        workspace,
        cp_gather_stream=None,
        post_gather_stream=None,
    ):
        return self._forward_prefill_impl(
            x,
            qr,
            attention_inputs,
            workspace=workspace,
            use_pending_nested=False,
        )

    def forward_with_pending_nested(
        self,
        x,
        qr,
        attention_inputs,
        nested_pending,
        before_gather_k=None,
        cp_gather_stream=None,
        post_gather_stream=None,
    ):
        return self._forward_prefill_impl(
            x,
            qr,
            attention_inputs,
            nested_pending=nested_pending,
            use_pending_nested=True,
            before_gather_k=before_gather_k,
        )

    def forward_decode_vectorized(
        self,
        x,
        qr,
        start_pos,
        out_topk_buffer,
        position_ids=None,
        compressor_meta=None,
        *,
        q_producer_stream=None,
        decode_streams=None,
        prefetched_weights=None,
        step_cache=None,
        qr_quantized=None,
        translate_info=None,
        translate_status=None,
    ):
        if x.ndim != 3 or x.shape[1] not in (1, 2, 3, 4, 5, 6):
            raise ValueError("FP4 Indexer requires Decode or a 1..6 row verify block")
        if x.shape[1] == 1:
            return self._forward_decode_step(
                x,
                qr,
                start_pos,
                out_topk_buffer,
                position_ids,
                compressor_meta,
                q_producer_stream=q_producer_stream,
                decode_streams=decode_streams,
            )
        if q_producer_stream is not None or decode_streams is not None:
            raise ValueError(
                "Multi-token Indexer requires the sequential attention path"
            )
        if compressor_meta is None:
            raise ValueError("FP4 Indexer verify requires compressor metadata")
        batch, query_length = x.shape[:2]
        if not batch:
            return out_topk_buffer
        if self._batch_mtp_queries:
            return self._forward_decode_queries_batched(
                x,
                qr,
                start_pos,
                out_topk_buffer,
                compressor_meta,
                prefetched_weights=prefetched_weights,
                step_cache=step_cache,
                qr_quantized=qr_quantized,
                translate_info=translate_info,
                translate_status=translate_status,
            )
        if prefetched_weights is not None:
            raise ValueError("Prefetched Indexer work requires batched verify queries")
        queries = qr.reshape(batch, query_length, -1)
        output = out_topk_buffer.reshape(batch, query_length, self.index_topk)
        # Reuse contiguous scratch across query positions. Output slices have
        # a request stride of query_length * index_topk and cannot be passed
        # directly to kernels that require contiguous per-request rows.
        step_output = torch.empty(
            (batch, 1, self.index_topk),
            device=x.device,
            dtype=out_topk_buffer.dtype,
        )
        # Tokens from one request mutate the same state ring. Process query
        # positions in order, batching independent requests at each position.
        # This also preserves the pre-rollback state in the speculative ring.
        for index in range(query_length):
            prepared = None
            # For B=1 the original slices are already contiguous views.
            if batch > 1 and getattr(self, "_fuse_query_slices", False):
                from rtp_llm.models_py.kernels.ppu.attention.ppu_query_slice import (
                    prepare_indexer_query,
                )

                prepared = prepare_indexer_query(
                    x, queries, start_pos, compressor_meta, index
                )
            if prepared is None:
                meta = slice_compressor_query(
                    compressor_meta, batch, query_length, index
                )
                step_x = x[:, index : index + 1].contiguous()
                step_q = queries[:, index : index + 1].contiguous()
                step_start = start_pos + index
            else:
                step_x, step_q, step_start, meta = prepared
            self._forward_decode_step(
                step_x,
                step_q,
                step_start,
                step_output,
                meta.positions.reshape(batch, 1),
                meta,
            )
            output[:, index : index + 1].copy_(step_output)
        return out_topk_buffer

    def _check_decode_queries(self, x, meta):
        if self._cp_ctx is not None and self._cp_ctx.cp_size > 1:
            raise ValueError("FP4 Indexer CP is not qualified")
        if self._kv_pool_view is None or self._kv_block_table is None:
            raise RuntimeError("FP4 Indexer Decode pools were not bound")
        if meta.positions.numel() != x.shape[0] * x.shape[1]:
            raise ValueError("Batched Indexer requires request-major metadata")

    def _update_decode_queries_compressor(self, x, start_pos, meta):
        """Chronological C4 state/KV updates for every query of the block."""
        batch, width = x.shape[:2]
        fused_compressor = self.compressor.try_forward_decode_queries(x, meta)
        for index in range(0 if fused_compressor else width):
            prepared = None
            if batch > 1 and getattr(self, "_fuse_query_slices", False):
                from rtp_llm.models_py.kernels.ppu.attention.ppu_query_slice import (
                    prepare_indexer_query,
                )

                prepared = prepare_indexer_query(x, None, start_pos, meta, index)
            if prepared is None:
                step = slice_compressor_query(meta, batch, width, index)
                step_x = x[:, index : index + 1].contiguous()
                step_start = start_pos + index
            else:
                step_x, _, step_start, step = prepared
            self.compressor.forward_decode_vectorized(
                step_x,
                step_start,
                meta=step,
                position_ids=step.positions.reshape(batch, 1),
            )

    def prefetch_decode_queries(self, x, start_pos, meta):
        """Issue the verify-block work that reads only ``x``.

        The head-weight projection and the C4 compressor update do not read
        QR, so the attention issues them on the Indexer stream before its QKV
        projection; ``_forward_decode_queries_batched`` then computes only Q,
        scores and TopK. Returns the raw head weights for that call.
        """
        batch, width = x.shape[:2]
        x = x.contiguous()
        self._check_decode_queries(x, meta)
        self.compressor.freqs_cis = self.freqs_cis
        self._propagate_pool_to_nested()
        try:
            weights = self._project_weights(x.reshape(batch * width, -1))
            self._update_decode_queries_compressor(x, start_pos, meta)
        finally:
            self._clear_nested_pool()
        return weights

    def _decode_score_inputs(self, meta, batch, width, step_cache):
        """Per-token lengths, request-expanded table and score schedule.

        These depend only on step metadata and the shared Indexer block
        table, so CSA layers of one step reuse them through ``step_cache``.
        Entries never cross the eager/capture boundary: the capture must
        record its own producers.
        """
        tokens = batch * width
        lengths = meta.compressed_lens_per_token
        if lengths is None:
            lengths = (meta.positions + 1) // self.compress_ratio
        capacity = self._kv_block_table.shape[1] * self._kv_eb
        score_width = max(32, min(capacity, self._kv_cache_t or capacity))
        key = None
        if step_cache is not None and torch.cuda.is_current_stream_capturing():
            key = (
                "fp4_indexer_score",
                True,
                batch,
                width,
                score_width,
                self.n_heads,
                self._kv_pool_view.shape[1],
                self._kv_block_table.data_ptr(),
                tuple(self._kv_block_table.shape),
                lengths.data_ptr(),
            )
            cached = step_cache.get(key)
            if cached is not None:
                return cached
        # Each verify request has monotonically non-decreasing compressed
        # lengths across its ``width`` queries (or all zeros when padded), so
        # DeepGEMM's scheduler reads ``lengths[r, width - 1]`` once and scores
        # all ``width`` queries in a single K-cache pass; ``topk_decode`` then
        # strictly masks each row to its own causal ``lengths[r, j]``.
        lengths = lengths.reshape(batch, width).to(torch.int32).contiguous()
        table = self._kv_block_table[:batch].to(torch.int32).contiguous()
        schedule = paged_score_schedule(lengths, self._kv_pool_view.shape[1], self.n_heads)
        bt_flat = (
            table
            if width == 1
            else table.repeat_interleave(width, dim=0).contiguous()
        )
        starts_zeros = torch.zeros((tokens,), dtype=torch.int32, device=lengths.device)
        inputs = (lengths, table, schedule, score_width, bt_flat, starts_zeros)
        if key is not None:
            step_cache[key] = inputs
        return inputs

    def _forward_decode_queries_batched(
        self,
        x,
        qr,
        start_pos,
        out_topk_buffer,
        meta,
        prefetched_weights=None,
        step_cache=None,
        qr_quantized=None,
        translate_info=None,
        translate_status=None,
    ):
        """Batch stateless work; retain chronological C4 state transitions."""
        batch, width = x.shape[:2]
        tokens = batch * width
        x = x.contiguous()
        self._check_decode_queries(x, meta)
        if not out_topk_buffer.is_contiguous():
            raise ValueError("Batched Indexer requires contiguous output")
        self.compressor.freqs_cis = self.freqs_cis
        self._propagate_pool_to_nested()
        try:
            q = None
            if (
                qr_quantized is not None
                and os.environ.get("DSV4_PPU_INDEXER_REUSE_Q_QUANT", "1").strip().lower()
                not in ("0", "false", "off")
            ):
                from rtp_llm.models_py.modules.factory.linear.ppu_impl.fp8_linear import (
                    PpuFp8Linear,
                )

                if (
                    type(self.wq_b) is PpuFp8Linear
                    and self.wq_b.quantization == "v2_column"
                    and qr_quantized[0].shape == (tokens, self.q_lora_rank)
                ):
                    q = self.wq_b.forward_quantized(*qr_quantized).view(
                        tokens, self.n_heads, 128
                    )
            if q is None:
                qr = qr.contiguous()
                q = self._compute_indexer_q(qr, None, apply_rope=False)
                q = q.reshape(tokens, self.n_heads, 128).contiguous()
            weights = prefetched_weights
            if weights is None:
                weights = self._project_weights(x.reshape(tokens, -1))
            q, qs, weights = quantize_q(
                q,
                weights,
                self.weight_scale,
                torch.view_as_real(self.freqs_cis).flatten(-2),
                meta.positions,
                weights_dtype=(
                    torch.bfloat16
                    if getattr(self, "_score_precompiled", False)
                    else torch.float32
                ),
            )
            if prefetched_weights is None:
                self._update_decode_queries_compressor(x, start_pos, meta)
            lengths, table, schedule, score_width, bt_flat, starts_zeros = (
                self._decode_score_inputs(meta, batch, width, step_cache)
            )
            logits = paged_score(
                q.reshape(batch, width, self.n_heads, 64),
                qs.reshape(batch, width, self.n_heads),
                weights,
                self._kv_pool_view,
                table,
                lengths,
                score_width,
                schedule=schedule,
                bt_flat=bt_flat,
                return_bf16=_DECODE_INDEXER_BF16_TOPK,
            )
            if logits.dtype == torch.bfloat16:
                translated = False
                if translate_info is not None:
                    req_id, cmp_bt, epb, tpb = translate_info
                    translated = topk_bf16_translate(
                        logits.reshape(tokens, score_width),
                        starts_zeros,
                        lengths.reshape(tokens),
                        out_topk_buffer.reshape(tokens, self.index_topk),
                        req_id,
                        cmp_bt,
                        epb,
                        tpb,
                    )
                if translated:
                    if translate_status is not None:
                        translate_status[0] = True
                else:
                    topk_bf16(
                        logits.reshape(tokens, score_width),
                        starts_zeros,
                        lengths.reshape(tokens),
                        out_topk_buffer.reshape(tokens, self.index_topk),
                    )
            else:
                topk_decode(
                    logits.reshape(tokens, score_width),
                    lengths.reshape(tokens),
                    out_topk_buffer.reshape(tokens, self.index_topk),
                    canonical_in_kernel=getattr(self, "_fuse_topk_order", False),
                )
            return out_topk_buffer
        finally:
            self._clear_nested_pool()

    def _forward_decode_step(
        self,
        x,
        qr,
        start_pos,
        out_topk_buffer,
        position_ids=None,
        compressor_meta=None,
        *,
        q_producer_stream=None,
        decode_streams=None,
    ):
        if (q_producer_stream is None) != (decode_streams is None):
            raise ValueError("Indexer overlap requires producer and auxiliary streams")
        if x.ndim != 3 or x.shape[1] != 1:
            raise ValueError("FP4 Indexer Decode requires one token per request")
        if compressor_meta is None:
            raise ValueError(
                "FP4 Indexer Decode requires step-level compressor metadata"
            )
        if self._cp_ctx is not None and self._cp_ctx.cp_size > 1:
            raise ValueError("FP4 Indexer CP is not qualified")
        if self._kv_pool_view is None or self._kv_block_table is None:
            raise RuntimeError("FP4 Indexer Decode pools were not bound")
        bsz = x.shape[0]
        if compressor_meta.positions.numel() != bsz:
            raise ValueError("FP4 Indexer Decode metadata row counts differ")
        if not bsz:
            return out_topk_buffer
        self.compressor.freqs_cis = self.freqs_cis
        self._propagate_pool_to_nested()
        try:
            if decode_streams is not None:
                from rtp_llm.models_py.modules.dsv4.ppu.attention.ppu_decode_indexer import (
                    prepare_decode_indexer_overlap,
                )

                q, qs, weights = prepare_decode_indexer_overlap(
                    self,
                    x,
                    qr,
                    start_pos,
                    position_ids,
                    compressor_meta,
                    q_producer_stream,
                    decode_streams,
                )
            else:
                self.compressor.forward_decode_vectorized(
                    x, start_pos, meta=compressor_meta, position_ids=position_ids
                )
                q = (
                    self._compute_indexer_q(qr, None, apply_rope=False)
                    .reshape(bsz, self.n_heads, 128)
                    .contiguous()
                )
                weights = self._project_weights(x.reshape(bsz, -1))
                q, qs, weights = quantize_q(
                    q,
                    weights,
                    self.weight_scale,
                    torch.view_as_real(self.freqs_cis).flatten(-2),
                    compressor_meta.positions,
                )
            lengths = compressor_meta.compressed_lens_per_token
            if lengths is None:
                lengths = (compressor_meta.positions + 1) // self.compress_ratio
            lengths = lengths.reshape(bsz, 1).to(torch.int32).contiguous()
            table = self._kv_block_table[:bsz].to(torch.int32).contiguous()
            capacity = table.shape[1] * self._kv_eb
            width = max(32, min(capacity, self._kv_cache_t or capacity))
            logits = paged_score(
                q.reshape(bsz, 1, self.n_heads, 64),
                qs.reshape(bsz, 1, self.n_heads),
                weights,
                self._kv_pool_view,
                table,
                lengths,
                width,
            )
            topk_decode(
                logits.reshape(bsz, width),
                lengths.reshape(bsz),
                out_topk_buffer.reshape(bsz, self.index_topk),
                canonical_in_kernel=getattr(self, "_fuse_topk_order", False),
            )
            return out_topk_buffer
        finally:
            self._clear_nested_pool()


class PpuFP4Attention(AttentionFP8):
    _decode_supports_q_quantized_indexer = True
    _decode_supports_fused_topk_translate = True
    def _wo_a_from_bf16(self, o, freqs_cis, B, S):
        if self.wo_a is None:
            raise RuntimeError("PPU grouped output projection was not bound")
        output = o.view(B, S, self.n_heads, self.head_dim)
        # Opt-in FP8 wo_a (DSV4_PPU_DECODE_WO_A_FP8): quantizes the attention
        # output, which the default BF16 path deliberately avoids (case 1199).
        if getattr(self.wo_a, "fuse_inverse_rope_quant", False):
            from rtp_llm.models_py.kernels.ppu.attention.ppu_decode_fused_quant import (
                inverse_rope_fp8_permute,
                supports_inverse_rope_fp8_permute,
            )
            from rtp_llm.models_py.modules.dsv4.ppu.attention.ppu_wo_a import (
                PpuWoAFp8Linear,
            )

            if (
                type(self.wo_a) is PpuWoAFp8Linear
                and self.wo_a.sglang_layout
                and self.wo_a.quantization == "v2_row"
                and supports_inverse_rope_fp8_permute(
                    output, freqs_cis, self.rope_head_dim, self.n_groups
                )
            ):
                payload, scale = inverse_rope_fp8_permute(
                    output,
                    freqs_cis,
                    self.rope_head_dim,
                    self.n_groups,
                    column_major_scales=True,
                )
                projected = self.wo_a.forward_permuted(payload, scale)
                return projected.view(B, S, self.n_groups, self.wo_a.rank)
        inverse_rope_inplace(output, freqs_cis, self.rope_head_dim)
        return self.wo_a(output.reshape(B, S, self.n_groups, -1))

    def __init__(
        self,
        *args,
        decode_stream_pool=None,
        decode_qkv_mode="separate",
        decode_indexer_mode="sequential",
        decode_mtp_overlap=False,
        decode_mtp_batch_indexer=False,
        **kwargs,
    ):
        if decode_qkv_mode not in ("separate", "merged"):
            raise ValueError("PPU Decode QKV must be separate or merged")
        self._decode_mtp_overlap = decode_mtp_overlap
        if decode_qkv_mode == "merged" and decode_stream_pool is None:
            raise ValueError("Merged PPU Decode QKV requires model-owned streams")
        if decode_indexer_mode not in ("sequential", "overlap"):
            raise ValueError("PPU Decode Indexer must be sequential or overlap")
        if decode_indexer_mode == "overlap" and decode_stream_pool is None:
            raise ValueError("PPU Indexer overlap requires model-owned streams")
        super().__init__(*args, indexer_factory=PpuFP4Indexer, **kwargs)
        if self.indexer is not None:
            self.indexer._batch_mtp_queries = bool(decode_mtp_batch_indexer)
        self._decode_streams = None
        self._decode_indexer_streams = None
        self._decode_qkv_projection = None
        if decode_qkv_mode == "merged":
            from rtp_llm.models_py.modules.factory.linear.ppu_impl.fp8_linear import (
                concatenate_ppu_fp8_linears,
            )

            if (self.q_lora_rank, self.head_dim, self.rope_head_dim) != (1024, 512, 64):
                raise ValueError(
                    "Merged PPU Decode QKV requires Flash 1024/512/64 geometry"
                )
            self._decode_qkv_projection = concatenate_ppu_fp8_linears(
                (self.wq_a, self.wkv)
            )
        if decode_stream_pool is not None:
            self._decode_streams = {
                role: decode_stream_pool.get(
                    "attention_" + role, self.wq_a.weight.device
                )
                for role in ("kv", "compressor", "indexer")
            }
            if decode_indexer_mode == "overlap" and self.indexer is not None:
                self._decode_indexer_streams = {
                    role: decode_stream_pool.get(
                        "attention_indexer_" + role, self.wq_a.weight.device
                    )
                    for role in ("q", "weights")
                }

    def _indexer_decode_meta(self, attn_metadata, bsz, q_len):
        from rtp_llm.models_py.modules.dsv4.kv_cache_utils import (
            INDEXER_KV,
            INDEXER_STATE,
        )

        return self._decode_compressor_meta_from_metadata(
            attn_metadata,
            state_attn_type=INDEXER_STATE,
            kv_attn_type=INDEXER_KV,
            bsz=bsz,
            q_len=q_len,
        )

    def _batches_indexer_queries(self, q_len):
        return (
            self.indexer is not None
            and q_len > 1
            and self.indexer._batch_mtp_queries
        )

    def _decode_prefetch_indexer(self, x, bsz, q_len, start_pos, attn_metadata):
        """Issue the batched verify Indexer work that reads only ``x``.

        Called on the Indexer stream before the QKV projection; the result is
        passed back to ``_decode_update_indexer`` once QR exists.
        """
        if not self._batches_indexer_queries(q_len):
            return None
        meta = self._indexer_decode_meta(attn_metadata, bsz, q_len)
        return meta, self.indexer.prefetch_decode_queries(x, start_pos, meta)

    def _decode_update_indexer(
        self,
        x,
        qr,
        bsz,
        q_len,
        start_pos,
        position_ids,
        attn_metadata,
        *,
        q_producer_stream=None,
        prefetched=None,
        q_quantized=None,
        translate_status=None,
    ):
        if q_producer_stream is None:
            if not self._batches_indexer_queries(q_len):
                return super()._decode_update_indexer(
                    x, qr, bsz, q_len, start_pos, position_ids, attn_metadata
                )
            meta, weights = (
                prefetched
                if prefetched is not None
                else (self._indexer_decode_meta(attn_metadata, bsz, q_len), None)
            )
            # Score lengths, the request-expanded table and the score plan
            # are identical for every CSA layer of a step.
            step_cache = attn_metadata.__dict__.setdefault("_ppu_indexer_step_cache", {})
            translate_info = None
            if translate_status is not None and self.compress_ratio == 4:
                from rtp_llm.models_py.modules.dsv4.kv_cache_utils import CSA_KV

                cmp_bt = attn_metadata.pool_block_tables.get(CSA_KV)
                req_id = getattr(attn_metadata, "req_id_per_token", None)
                if cmp_bt is not None and cmp_bt.numel() > 0 and req_id is not None:
                    cmp_tpb = int(
                        attn_metadata.paged_pool_tokens_per_block[CSA_KV]
                    ) // int(self.compress_ratio)
                    translate_info = (
                        req_id[: bsz * q_len],
                        cmp_bt[:bsz],
                        self._pool_entries_per_block(CSA_KV),
                        cmp_tpb,
                    )
            return self.indexer.forward_decode_vectorized(
                x,
                qr,
                start_pos,
                attn_metadata.topk_buffer_compressed[:bsz],
                position_ids=position_ids,
                compressor_meta=meta,
                prefetched_weights=weights,
                step_cache=step_cache,
                qr_quantized=q_quantized,
                translate_info=translate_info,
                translate_status=translate_status,
            )
        if prefetched is not None:
            raise ValueError("Prefetched Indexer work requires batched verify queries")
        if self.indexer is None or self._decode_indexer_streams is None:
            raise ValueError("Indexer overlap was not prepared for this layer")
        meta = self._indexer_decode_meta(attn_metadata, bsz, q_len)
        return self.indexer.forward_decode_vectorized(
            x,
            qr,
            start_pos,
            attn_metadata.topk_buffer_compressed[:bsz],
            position_ids=position_ids,
            compressor_meta=meta,
            q_producer_stream=q_producer_stream,
            decode_streams=self._decode_indexer_streams,
        )

    def _forward_decode_body(self, x, attn_metadata):
        if self._decode_streams is None or (
            x.shape[1] != 1 and not self._decode_mtp_overlap
        ):
            return super()._forward_decode_body(x, attn_metadata)
        from rtp_llm.models_py.modules.dsv4.ppu.attention.ppu_decode_attention import (
            decode_attention_overlap,
        )

        return decode_attention_overlap(self, x, attn_metadata, self._decode_streams)

    def forward_decode_with_hc_pre(self, x, metadata, hc, norm, *, kv_cache=None):
        from rtp_llm.models_py.modules.factory.linear.ppu_impl.fp8_linear import (
            PpuFp8Linear,
        )

        if (
            not getattr(self, "_fuse_qkv_quant", False)
            or x.ndim != 4
            or self._decode_streams is None
            or (x.shape[1] != 1 and not self._decode_mtp_overlap)
            or type(self._decode_qkv_projection) is not PpuFp8Linear
            or self._decode_qkv_projection.quantization != "v2_column"
            or not callable(getattr(hc, "can_fuse_pre_quant", None))
            or not hc.can_fuse_pre_quant(x, norm)
        ):
            return None
        from rtp_llm.models_py.modules.dsv4.fp8.attention import bind_attn_cache
        from rtp_llm.models_py.modules.dsv4.ppu.attention.ppu_decode_attention import (
            decode_attention_overlap,
        )

        y, post, comb, quantized = hc.pre_norm_quantized(x, norm, scale_ue8m0=True)
        with bind_attn_cache(self, kv_cache, metadata.pool_block_tables):
            self._set_compressor_pool_context()
            try:
                output = decode_attention_overlap(
                    self,
                    y,
                    metadata,
                    self._decode_streams,
                    input_quantized=quantized,
                )
            finally:
                self._clear_compressor_pool_context()
        return output, post, comb
