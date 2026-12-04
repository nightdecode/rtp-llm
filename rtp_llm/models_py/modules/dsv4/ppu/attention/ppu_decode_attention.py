"""Decode preparation on model-owned streams with unchanged math and pools."""

import os

import torch
from rtp_llm.models_py.modules.dsv4.kv_cache_utils import CSA_KV, HCA_KV, SWA_KV
from rtp_llm.models_py.modules.dsv4.ppu.attention.fp8.decode.compute_qkv import (
    decode_compute_kv,
    decode_compute_q_a,
    decode_compute_q_b,
    decode_select_freqs,
)
from rtp_llm.models_py.modules.dsv4.ppu.attention.fp8.decode.output_proj import (
    decode_output_proj,
)


def decode_attention_overlap(attn, x, metadata, streams, *, input_quantized=None):
    """Fork independent preparation, joining before any attention pool read.

    The caller retains the native cache binding and its try/finally lifecycle.
    Streams are prepared at construction and shared across this model's layers.
    """
    bsz, q_len, _ = x.shape
    # 5/6 are the DSpARK proposal block and its gamma+1 target verify span.
    if q_len not in (1, 2, 3, 4, 5, 6):
        raise ValueError("PPU Decode overlap requires 1..6 tokens per request")
    start_pos = metadata.start_pos[:bsz]
    position_ids = metadata.position_ids[: bsz * q_len]
    attn._ensure_freqs_cis_bound()
    shared_freqs = getattr(metadata, "rope_freqs_by_source", {})
    if shared_freqs:
        try:
            freqs = shared_freqs[id(attn.freqs_cis)][: bsz * q_len]
        except KeyError as error:
            raise RuntimeError(
                "Decode RoPE source changed; rebuild the metadata Graph"
            ) from error
    else:
        freqs = decode_select_freqs(attn, position_ids)
    current = torch.cuda.current_stream(x.device)
    capturing = torch.cuda.is_current_stream_capturing()
    from rtp_llm.models_py.modules.factory.linear.ppu_impl.fp8_linear import (
        PpuFp8Linear,
    )

    use_merged_qkv_quant = (
        attn._decode_qkv_projection is not None
        and getattr(attn, "_fuse_qkv_quant", False)
        and type(attn.wq_b) is PpuFp8Linear
        and attn.wq_b.quantization == "v2_column"
    )
    swa_cache = attn._pool_view_3d_fp8(SWA_KV) if use_merged_qkv_quant else None
    swa_slots = (
        metadata.pool_write_slot_mappings.get(SWA_KV)
        if use_merged_qkv_quant
        else None
    )
    will_write_swa_inline = (
        use_merged_qkv_quant
        and swa_cache is not None
        and swa_slots is not None
        and swa_slots.numel() > 0
    )
    defer_csa_compressor = (
        attn.compress_ratio == 4
        and attn.indexer is not None
        and os.environ.get("DSV4_PPU_DECODE_CSA_DEFER_COMP", "1") != "0"
    )
    active = []
    if not will_write_swa_inline:
        active.append(streams["kv"])
    if attn.compress_ratio and not defer_csa_compressor:
        active.append(streams["compressor"])
    if attn.indexer is not None:
        active.append(streams["indexer"])
    for stream in active:
        stream.wait_stream(current)
        if not capturing:
            for tensor in (x, freqs, start_pos, position_ids):
                tensor.record_stream(stream)
    cmp_already_global = [False]
    try:
        qr, kv, q_quantized = None, None, None
        swa_written = False
        # Batched verify: the Indexer's head weights and C4 compressor read
        # only X, so they start before the QKV projection below.
        indexer_prefetched = None
        prefetch = getattr(attn, "_decode_prefetch_indexer", None)
        if attn.indexer is not None and prefetch is not None:
            with torch.cuda.stream(streams["indexer"]):
                indexer_prefetched = prefetch(x, bsz, q_len, start_pos, metadata)
        # The fused norm indexes every B*Q row and uses its own rotary phase.
        if attn._decode_qkv_projection is not None:
            from rtp_llm.models_py.kernels.ppu.attention.ppu_qkv_norm import (
                normalize_decode_qkv,
            )

            raw = (
                attn._decode_qkv_projection(x)
                if input_quantized is None
                else attn._decode_qkv_projection.forward_quantized(
                    *input_quantized
                ).view(bsz, q_len, 1536)
            )
            if use_merged_qkv_quant:
                swa_written = will_write_swa_inline
                qr, kv, q_quantized = normalize_decode_qkv(
                    raw,
                    attn.q_norm,
                    attn.kv_norm,
                    freqs,
                    attn.eps,
                    quantize_q=True,
                    scale_ue8m0=True,
                    swa_cache=swa_cache,
                    slot_mapping=swa_slots,
                )
            else:
                qr, kv = normalize_decode_qkv(
                    raw, attn.q_norm, attn.kv_norm, freqs, attn.eps
                )
            if not swa_written:
                streams["kv"].wait_stream(current)
                if not capturing:
                    kv.record_stream(streams["kv"])
        if not swa_written:
            with torch.cuda.stream(streams["kv"]):
                if kv is None:
                    kv = decode_compute_kv(attn, x, freqs)
                attn._decode_write_swa_fp8(kv, bsz, q_len, metadata)
        if attn.compress_ratio and not defer_csa_compressor:
            with torch.cuda.stream(streams["compressor"]):
                attn._decode_update_compressor(
                    x, bsz, q_len, start_pos, position_ids, metadata
                )
        if qr is None:
            qr = decode_compute_q_a(attn, x)
        if attn.indexer is not None:
            indexer_options = {}
            # Multi-query indexer owns chronological ring updates on its
            # outer stream; only single-query decode uses its inner fork.
            if attn._decode_indexer_streams is None or q_len > 1:
                streams["indexer"].wait_stream(current)
            else:
                indexer_options["q_producer_stream"] = current
            if indexer_prefetched is not None:
                indexer_options["prefetched"] = indexer_prefetched
            if q_quantized is not None and getattr(
                attn, "_decode_supports_q_quantized_indexer", False
            ):
                indexer_options["q_quantized"] = q_quantized
                if not capturing:
                    for t in q_quantized:
                        t.record_stream(streams["indexer"])
            if attn.compress_ratio == 4 and getattr(
                attn, "_decode_supports_fused_topk_translate", False
            ):
                indexer_options["translate_status"] = cmp_already_global
            if not capturing:
                qr.record_stream(streams["indexer"])
            with torch.cuda.stream(streams["indexer"]):
                attn._decode_update_indexer(
                    x,
                    qr,
                    bsz,
                    q_len,
                    start_pos,
                    position_ids,
                    metadata,
                    **indexer_options,
                )
        if q_quantized is None:
            q = decode_compute_q_b(attn, qr, freqs)
        else:
            from rtp_llm.models_py.kernels.ppu.attention.ppu_q_norm_rope import (
                q_norm_rope,
            )

            q = attn.wq_b.forward_quantized(*q_quantized).view(
                bsz, q_len, attn.n_heads, attn.head_dim
            )
            q = q_norm_rope(q, freqs, attn.rope_head_dim, eps=attn.eps)
        if defer_csa_compressor:
            # Keep 245 KiB TSM kv_comp off w_qkv/wq_b/indexer_prefetch; hides
            # completely inside the ~150 us FP4 Indexer tail before FlashMLA.
            comp_stream = streams["compressor"]
            comp_stream.wait_stream(current)
            active.append(comp_stream)
            if not capturing:
                for tensor in (x, freqs, start_pos, position_ids):
                    tensor.record_stream(comp_stream)
            with torch.cuda.stream(comp_stream):
                attn._decode_update_compressor(
                    x, bsz, q_len, start_pos, position_ids, metadata
                )
    finally:
        # Also join partially submitted work before the caller unbinds pools
        # or releases intermediates after an exception.
        for stream in active:
            current.wait_stream(stream)

    if attn.compress_ratio == 0:
        output = attn._forward_decode_swa_only(q, bsz, q_len, metadata)
    else:
        if attn.compress_ratio == 4:
            indices = metadata.topk_buffer_compressed[:bsz]
            tag = CSA_KV
        elif attn.compress_ratio == 128:
            indices = metadata.topk_total_by_ratio[128][:bsz, :, attn.window_size :]
            tag = HCA_KV
        else:
            raise ValueError("Unsupported PPU Decode compression ratio")
        if cmp_already_global[0]:
            output = attn._forward_decode_compressed(
                q,
                indices,
                bsz,
                q_len,
                metadata,
                cmp_attn_type=tag,
                cmp_already_global=True,
            )
        else:
            output = attn._forward_decode_compressed(
                q, indices, bsz, q_len, metadata, cmp_attn_type=tag
            )
    return decode_output_proj(attn, output, freqs, bsz, q_len)
