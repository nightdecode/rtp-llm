"""SGLang's FP4 Indexer kernels with RTP-owned launch and cache adapters."""

import os
from functools import lru_cache
from pathlib import Path

import torch

from rtp_llm.models_py.kernels.ppu.jit.sglang_jit import load_sglang_kernel


@lru_cache(maxsize=None)
def _module(kind, arch, parameter=0, canonical_topk=False):
    pdl = "true" if arch[0] >= 9 else "false"
    choices = {
        "q": (
            "main_norm_rope.cuh",
            f"FusedQIndexerRopeHadamardFp4QuantKernel<bf16_t,{pdl}>::forward",
        ),
        "compress": (
            "c4_v2.cuh",
            f"FlashCompress4Kernel<128,fp32_t,fp32_t,{pdl}>::run_prefill",
        ),
        "compress_decode": (
            "c4_decode_v2.cuh",
            f"FlashCompress4Kernel<128,fp32_t,fp32_t,{pdl}>::run_decode",
        ),
        "compress_decode_store": (
            "c4_decode_store.cuh",
            f"FusedC4DecodeStore<{pdl}>::forward",
        ),
        "compress_decode_queries_store": (
            "c4_decode_queries_store.cuh",
            f"FusedC4DecodeQueriesStore<false,{parameter >> 5},{parameter & 31}>::forward",
        ),
        "store": (
            "fused_norm_rope_v2.cuh",
            f"FusedNormRopeKernel<fp32_t,128,64,{parameter},{pdl}>::forward_fp4",
        ),
        "topk": ("topk_prefill_bf16.cuh", "TopKPrefillBF16Kernel::transform"),
        "topk_bf16_512": ("topk_decode_bf16_512.cuh", "FastTopKDecodeBF16Kernel::transform"),
        "topk_checked": (
            "topk_prefill_bf16_checked.cuh",
            "TopKPrefillBF16CheckedKernel::transform",
        ),
        "topk_decode": ("topk_decode_v1.cuh", f"TopKKernel<{pdl}>::transform"),
    }
    filename, symbol = choices[kind]
    source = f"csrc/deepseek_v4/{filename}"
    if kind in (
        "store",
        "topk",
        "topk_bf16_512",
        "topk_checked",
        "compress_decode",
        "compress_decode_store",
        "compress_decode_queries_store",
        "topk_decode",
    ):
        source = f"compat/{filename}"
    flags = []
    if kind in ("compress", "compress_decode"):
        flags += ["-use_fast_math"]
    if kind in ("topk", "topk_checked", "topk_decode"):
        flags += [f"-DSGL_TOPK={parameter}"]
    if canonical_topk:
        if kind != "topk_decode":
            raise ValueError("In-kernel index ordering is only available for decode")
        flags += ["-DRTP_CANONICAL_TOPK=1"]
    return load_sglang_kernel(
        f"fp4_{kind}_{parameter}", source, symbol, arch, tuple(flags)
    )


_FUSED_INDEXER_CUH = ('"' + str(Path(__file__).with_name("ppu_fp4_indexer_fused.cuh")) + '"',)
_FUSED_Q_BF16W_CACHE = {}
_FUSED_TOPK_TRANSLATE_CACHE = {}

_FUSED_Q_BF16W_TEMPLATE = """
const uint32_t total_works = static_cast<uint32_t>(batch_size) * static_cast<uint32_t>(num_heads);
const uint32_t raw_blocks = (total_works + 7u) >> 3;
const uint32_t grid = (raw_blocks <= 39u) ? raw_blocks
    : ((raw_blocks < 78u) ? 39u : ((raw_blocks < 156u) ? 78u : 156u));
if (grid > 0u) {
  ppu_fp4_indexer_fused::fused_q_indexer_rope_hadamard_fp4_quant_bf16w_kernel<{POS_T}, {FIXED_HEADS}><<<grid, 256, 0, stream>>>(
      q_input, q_fp4, q_sf, weight, weights_out, weight_scale, freqs_cis, positions, batch_size, num_heads
  );
}
"""

_FUSED_TOPK_TRANSLATE_TEMPLATE = """
if (rows > 0) {
  ppu_fp4_indexer_fused::fused_topk512_bf16_universal_translate_kernel<{TRANSLATE}><<<rows, 512, 0, stream>>>(
      scores, row_starts, row_ends, out_indices, req_ids, block_table,
      score_stride, score_cols, bt_stride0, max_num_blocks, epb_shift, tpb_shift
  );
}
"""


def _pow2_shift(value: int) -> int:
    if value <= 0 or (value & (value - 1)) != 0:
        return -1
    return value.bit_length() - 1


def _get_fused_q_bf16w_runtime(pos_dtype: torch.dtype, num_heads: int):
    fixed_heads = 64 if num_heads == 64 else 0
    key = (pos_dtype, fixed_heads)
    rt = _FUSED_Q_BF16W_CACHE.get(key)
    if rt is not None:
        return rt
    if torch.cuda.is_current_stream_capturing():
        return None
    from rtp_llm.models_py.kernels.ppu.jit.ppu_jit_compiler import compile_and_load

    pos_c_type = "int32_t" if pos_dtype == torch.int32 else "int64_t"
    rt = compile_and_load(
        name=f"rtp_dsv4_fp4_idx_q_bf16w_{pos_c_type}_h{fixed_heads}_v1",
        keys={"POS_T": pos_c_type, "FIXED_HEADS": str(fixed_heads)},
        includes=_FUSED_INDEXER_CUH,
        arg_defs=(
            ("q_input", torch.bfloat16),
            ("q_fp4", torch.int8),
            ("q_sf", torch.int32),
            ("weight", torch.bfloat16),
            ("weights_out", torch.bfloat16),
            ("weight_scale", float),
            ("freqs_cis", torch.float32),
            ("positions", pos_dtype),
            ("batch_size", int),
            ("num_heads", int),
            ("stream", torch.cuda.Stream),
        ),
        template=_FUSED_Q_BF16W_TEMPLATE,
        compiler="hgcc",
    )
    _FUSED_Q_BF16W_CACHE[key] = rt
    return rt


def _get_fused_topk_translate_runtime(translate: bool = True):
    key = bool(translate)
    rt = _FUSED_TOPK_TRANSLATE_CACHE.get(key)
    if rt is not None:
        return rt
    if torch.cuda.is_current_stream_capturing():
        return None
    from rtp_llm.models_py.kernels.ppu.jit.ppu_jit_compiler import compile_and_load

    tr_str = "true" if key else "false"
    rt = compile_and_load(
        name=f"rtp_dsv4_fp4_idx_topk512_univ_tr{1 if key else 0}_v3",
        keys={"TRANSLATE": tr_str},
        includes=_FUSED_INDEXER_CUH,
        arg_defs=(
            ("scores", torch.bfloat16),
            ("row_starts", torch.int32),
            ("row_ends", torch.int32),
            ("out_indices", torch.int32),
            ("req_ids", torch.int32),
            ("block_table", torch.int32),
            ("rows", int),
            ("score_stride", int),
            ("score_cols", int),
            ("bt_stride0", int),
            ("max_num_blocks", int),
            ("epb_shift", int),
            ("tpb_shift", int),
            ("stream", torch.cuda.Stream),
        ),
        template=_FUSED_TOPK_TRANSLATE_TEMPLATE,
        compiler="hgcc",
    )
    _FUSED_TOPK_TRANSLATE_CACHE[key] = rt
    return rt


def quantize_q(q, weights, weight_scale, freqs, positions, *, weights_dtype=torch.float32):
    """BF16 Q/projection -> packed E2M1, four UE8M0 bytes, FP32 or BF16 weights."""
    m, h, d = q.shape
    if d != 128 or q.dtype != torch.bfloat16 or not q.is_contiguous():
        raise ValueError("FP4 Indexer Q requires contiguous BF16 [M,H,128]")
    packed = torch.empty((m, h, 64), dtype=torch.int8, device=q.device)
    scales = torch.empty((m, h), dtype=torch.int32, device=q.device)
    if (
        weights_dtype == torch.bfloat16
        and os.environ.get("DSV4_PPU_INDEXER_FUSED_BF16W", "1").strip().lower()
        not in ("0", "false", "off")
        and q.is_cuda
        and weights.dtype == torch.bfloat16
        and weights.is_contiguous()
        and freqs.dtype == torch.float32
        and freqs.is_contiguous()
        and positions.dtype in (torch.int32, torch.int64)
        and positions.is_contiguous()
    ):
        rt = _get_fused_q_bf16w_runtime(positions.dtype, int(h))
        if rt is not None:
            scaled_weights = torch.empty((m, h), dtype=torch.bfloat16, device=q.device)
            if m > 0:
                stream = torch.cuda.current_stream(q.device)
                rt(
                    q,
                    packed,
                    scales,
                    weights,
                    scaled_weights,
                    float(weight_scale),
                    freqs,
                    positions,
                    int(m),
                    int(h),
                    stream,
                )
            return packed, scales.unsqueeze(-1), scaled_weights
    scaled_weights = torch.empty((m, h, 1), dtype=torch.float32, device=q.device)
    _module("q", torch.cuda.get_device_capability(q.device)).forward(
        q, packed, scales, weights, scaled_weights, weight_scale, freqs, positions
    )
    return packed, scales.unsqueeze(-1), scaled_weights.squeeze(-1)


def compress4(state, kv_score, ape, plan_c, plan_w):
    output = torch.empty(
        (plan_c.shape[0], 128), dtype=torch.float32, device=kv_score.device
    )
    _module("compress", torch.cuda.get_device_capability(kv_score.device)).forward(
        state.view(-1, 4, 512), kv_score, output, ape, plan_c, plan_w
    )
    return output


def compress4_decode(state, kv_score, ape, plan):
    output = torch.empty(
        (plan.shape[0], 128), dtype=torch.float32, device=kv_score.device
    )
    if plan.shape[0]:
        _module(
            "compress_decode", torch.cuda.get_device_capability(kv_score.device)
        ).forward(state.view(-1, 4, 512), kv_score, output, ape, plan)
    return output


def compress4_decode_store(
    state, kv_score, ape, plan, weight, eps, freqs, slots, cache, page_size
):
    """Return False before launch when the original two-kernel path is needed."""
    tensors = (state, kv_score, ape, plan, weight, freqs, slots, cache)
    if not (
        kv_score.is_cuda
        and kv_score.ndim == 2
        and kv_score.shape[1] == 512
        and page_size == 64
        and state.numel() % 2048 == 0
        and cache.numel() % 4352 == 0
        and all(t.is_contiguous() and t.device == kv_score.device for t in tensors)
        and all(t.dtype == torch.float32 for t in (state, kv_score, ape, weight, freqs))
        and plan.dtype == cache.dtype == torch.uint8
        and slots.dtype == torch.int32
        and plan.shape == (kv_score.shape[0], 16)
        and slots.shape == (kv_score.shape[0],)
        and ape.shape == (8, 128)
        and weight.shape == (128,)
        and freqs.ndim == 2
        and freqs.shape[1] == 64
    ):
        return False
    if kv_score.shape[0]:
        _module(
            "compress_decode_store", torch.cuda.get_device_capability(kv_score.device)
        ).forward(
            state.view(-1, 4, 512),
            kv_score,
            ape,
            plan,
            weight,
            float(eps),
            freqs,
            slots,
            cache.view(-1, 4352),
        )
    return True


_REPORTED_FALLBACKS = set()


def _report_decode_queries_fallback(failed, detail):
    """Log each distinct reason once: a silent fallback hides a per-step loop."""
    if failed in _REPORTED_FALLBACKS:
        return
    _REPORTED_FALLBACKS.add(failed)
    import logging

    logging.warning(
        "[ppu-fp4-indexer] fused MTP C4 decode store falls back to the "
        "per-query loop: failed=%s detail=%s",
        ",".join(failed),
        detail,
    )


def project_compress4_decode_queries_store(
    state,
    x,
    projection_weight,
    ape,
    weight,
    eps,
    freqs,
    meta,
    block_table,
    state_entries,
    state_tokens,
    cache,
    page_size,
    fold_projection=False,
):
    """Project MTP queries and fuse ordered C4 transitions for each request.

    Keep the original B-by-512 FP32 GEMMs by default: folding B and Q
    changes the PPU reduction's rounding. ``fold_projection`` opts into one
    (Q*B)-by-512 GEMM, which differs only at FP32 rounding level. Return
    False before any mutation for layouts outside the qualified decode contract.
    """
    # Each request's queries run in order inside one warp, so the width only
    # bounds the unrolled loop; DSpARK with five drafts uses width six.
    if x.ndim != 3 or not 2 <= x.shape[1] <= 8:
        _report_decode_queries_fallback(("width",), x.shape)
        return False
    batch, width, hidden = x.shape
    metadata = (meta.positions, meta.b_idx, meta.state_slots, meta.kv_slots)
    tensors = (state, x, projection_weight, ape, weight, freqs, cache, *metadata)
    checks = (
        ("cuda", x.is_cuda),
        # One warp per request: batch only sizes the grid (decode graphs go to 64).
        ("batch", 1 <= batch <= 128),
        ("hidden", hidden == 4096),
        ("page_size", page_size == 64),
        # Ring pages are four entries; DSpARK width six sizes the ring at 16.
        ("state_entries", state_entries >= 8 and state_entries % 4 == 0),
        ("state_tokens", state_tokens > 0 and state_tokens % 4 == 0),
        ("state_numel", state.numel() % 2048 == 0),
        ("cache_numel", cache.numel() % 4352 == 0),
        (
            "contiguous_device",
            all(t.is_contiguous() and t.device == x.device for t in tensors),
        ),
        ("x_dtype", x.dtype == projection_weight.dtype == torch.bfloat16),
        ("projection_shape", projection_weight.shape == (512, hidden)),
        (
            "fp32_dtype",
            all(t.dtype == torch.float32 for t in (state, ape, weight, freqs)),
        ),
        (
            "metadata",
            all(
                t.shape == (batch * width,) and t.dtype in (torch.int32, torch.int64)
                for t in metadata
            ),
        ),
        (
            "block_table",
            block_table.ndim == 2
            and block_table.shape[1] > 0
            and block_table.stride(1) == 1
            and block_table.device == x.device
            and block_table.dtype in (torch.int32, torch.int64),
        ),
        ("cache_dtype", cache.dtype == torch.uint8),
        ("ape_weight_shape", ape.shape == (8, 128) and weight.shape == (128,)),
        ("freqs", freqs.ndim == 2 and freqs.shape[1] == 64),
    )
    failed = tuple(name for name, ok in checks if not ok)
    if failed:
        _report_decode_queries_fallback(
            failed,
            dict(
                batch=batch,
                width=width,
                page_size=page_size,
                state_entries=state_entries,
                state_tokens=state_tokens,
            ),
        )
        return False
    import os

    dg_bf16_nt = None
    if os.environ.get("DSV4_PPU_DG_BF16_SMALL_M", "1").strip().lower() not in (
        "0",
        "false",
        "off",
    ):
        try:
            import deep_gemm

            fn = getattr(deep_gemm, "bf16_gemm_nt", None)
            if callable(fn):
                dg_bf16_nt = fn
        except ImportError:
            pass
    if fold_projection:
        m_total = batch * width
        projected_bw = torch.empty(
            (batch, width, 512), dtype=torch.float32, device=x.device
        )
        x_flat = x.reshape(m_total, hidden)
        if not x_flat.is_contiguous():
            x_flat = x_flat.contiguous()
        if (
            dg_bf16_nt is not None
            and 0 < m_total <= 128
            and x_flat.dtype == torch.bfloat16
            and projection_weight.dtype == torch.bfloat16
            and hidden % 64 == 0
        ):
            w_c = (
                projection_weight
                if projection_weight.is_contiguous()
                else projection_weight.contiguous()
            )
            dg_bf16_nt(x_flat, w_c, projected_bw.view(m_total, 512))
        else:
            torch.mm(
                x_flat,
                projection_weight.t(),
                out_dtype=torch.float32,
                out=projected_bw.view(m_total, 512),
            )
        projected = projected_bw.transpose(0, 1)
    else:
        projected = torch.empty(
            (width, batch, 512), dtype=torch.float32, device=x.device
        )
        for index in range(width):
            torch.mm(
                x[:, index],
                projection_weight.t(),
                out_dtype=torch.float32,
                out=projected[index],
            )
    dtype_mask = sum(
        (t.dtype == torch.int64) << i for i, t in enumerate((*metadata, block_table))
    )
    from rtp_llm.models_py.kernels.ppu.jit.ppu_c4_decode_fused import (
        try_ppu_c4_decode_queries_store,
    )

    if try_ppu_c4_decode_queries_store(
        state.view(-1, 4, 512),
        projected,
        ape,
        weight,
        float(eps),
        freqs,
        *metadata,
        block_table,
        state_entries,
        state_tokens,
        cache.view(-1, 4352),
        dtype_mask,
    ):
        return True
    _module(
        "compress_decode_queries_store",
        torch.cuda.get_device_capability(x.device),
        (width << 5) | dtype_mask,
    ).forward(
        state.view(-1, 4, 512),
        projected,
        ape,
        weight,
        float(eps),
        freqs,
        *metadata,
        block_table,
        state_entries,
        state_tokens,
        cache.view(-1, 4352),
    )
    return True


def norm_rope_store(
    compressed,
    plan_c,
    norm_weight,
    eps,
    freqs,
    slots,
    cache,
    page_size,
    *,
    is_decode=False,
):
    if not compressed.shape[0]:
        return
    _module("store", torch.cuda.get_device_capability(cache.device), page_size).forward(
        compressed,
        plan_c,
        norm_weight,
        eps,
        freqs,
        slots,
        cache.view(-1, page_size * 68),
        is_decode,
        4,
    )


_QUERY_INDICES_CACHE = {}
_REQUEST_INDICES_CACHE = {}


def _query_indices(tokens: int, device: torch.device) -> torch.Tensor:
    key = (tokens, device)
    cached = _QUERY_INDICES_CACHE.get(key)
    if cached is not None:
        return cached
    indices = torch.arange(tokens, dtype=torch.int32, device=device)
    if not torch.cuda.is_current_stream_capturing():
        _QUERY_INDICES_CACHE[key] = indices
    return indices


def _request_indices(batch: int, next_n: int, device: torch.device) -> torch.Tensor:
    if (
        next_n <= 1
        or os.environ.get("DSV4_PPU_INDEXER_GROUP_REUSE", "0").strip().lower()
        in ("0", "false", "off")
    ):
        return _query_indices(batch * next_n, device)
    key = (batch, next_n, device)
    cached = _REQUEST_INDICES_CACHE.get(key)
    if cached is not None:
        return cached
    indices = torch.arange(batch, dtype=torch.int32, device=device).repeat_interleave(
        next_n
    )
    if not torch.cuda.is_current_stream_capturing():
        _REQUEST_INDICES_CACHE[key] = indices
    return indices


def paged_score_schedule(lengths, page_size, heads):
    """DeepGEMM split plan for ``paged_score`` over int32 ``[batch, next_n]`` lengths.

    Precompiled PPU DeepGEMM 1.1.0+ requires ``next_n == 1`` with explicit
    request-grouped indices (consecutive equal request IDs activate
    PPUGroupedPagedMqaLogitsFP4 kReuseRequest=true for 1x KV streaming) and
    logical ``head_dim=128`` MXFP4 metadata; legacy 1.0.0 uses packed
    ``(next_n, heads, 64, 1)`` metadata.
    """
    import deep_gemm

    if lengths.ndim != 2 or not 1 <= lengths.shape[1] <= 6:
        raise ValueError("FP4 paged Decode schedule requires int32 [B, 1..6] lengths")
    if getattr(deep_gemm, "_C", None) is not None:
        batch, next_n = int(lengths.shape[0]), int(lengths.shape[1])
        lengths_flat = lengths.reshape(-1, 1).contiguous()
        indices = _request_indices(batch, next_n, lengths.device)
        return deep_gemm.get_paged_mqa_logits_metadata(
            lengths_flat,
            page_size,
            deep_gemm.get_num_sms(),
            indices=indices,
            metadata_extra=(1, heads, 128, torch.int8),
        )
    next_n = int(lengths.shape[1])
    return deep_gemm.get_paged_mqa_logits_metadata(
        lengths,
        page_size,
        deep_gemm.get_num_sms(),
        metadata_extra=(next_n, heads, 64, 1),
    )


def paged_score(
    q,
    q_scales,
    weights,
    cache,
    block_table,
    lengths,
    max_context,
    schedule=None,
    *,
    bt_flat=None,
    return_bf16=False,
):
    """Read native FP4 pages directly and retain FP32 (or optional BF16) Decode logits.

    ``schedule`` is an optional ``paged_score_schedule`` result for the same
    ``lengths`` and page size, shared by the CSA layers of one step.
    ``bt_flat`` optionally supplies a pre-expanded ``[B*next_n, *]`` int32 block
    table so multi-layer callers avoid repeated ``repeat_interleave`` copies.
    """
    import deep_gemm

    if q.ndim != 4 or not 1 <= q.shape[1] <= 6 or q.shape[-1] != 64:
        raise ValueError("FP4 paged Decode requires [B,1..6,H,64] packed Q")
    if cache.dtype != torch.uint8 or cache.ndim != 3 or cache.shape[-1] != 68:
        raise ValueError("FP4 paged Decode requires native 68-byte cache entries")
    if (
        lengths.dtype != torch.int32
        or block_table.dtype != torch.int32
        or lengths.shape != (q.shape[0], q.shape[1])
        or block_table.shape[0] != q.shape[0]
    ):
        raise ValueError(
            "FP4 paged Decode requires int32 [B,next_n] lengths and [B,*] block tables"
        )
    page_size = cache.shape[1]
    if schedule is None:
        schedule = paged_score_schedule(lengths, page_size, q.shape[2])
    if getattr(deep_gemm, "_C", None) is not None:
        batch, next_n, heads, _ = q.shape
        tokens = batch * next_n
        q_flat = q.reshape(tokens, 1, heads, 64).contiguous()
        qs_flat = q_scales.reshape(tokens, 1, heads).contiguous()
        lens_flat = lengths.reshape(tokens, 1).contiguous()
        if bt_flat is None:
            bt_flat = (
                block_table.contiguous()
                if next_n == 1
                else block_table.repeat_interleave(next_n, dim=0).contiguous()
            )
        w_2d = weights.reshape(tokens, heads)
        w_bf16 = (
            w_2d
            if w_2d.dtype == torch.bfloat16 and w_2d.is_contiguous()
            else w_2d.to(torch.bfloat16).contiguous()
        )
        indices = _request_indices(int(batch), int(next_n), q.device)
        logits = deep_gemm.fp8_fp4_paged_mqa_logits(
            (q_flat, qs_flat),
            cache.view(cache.shape[0], page_size, 1, 68),
            w_bf16,
            lens_flat,
            bt_flat,
            schedule,
            max_context,
            indices=indices,
        )
        if return_bf16 and logits.dtype == torch.bfloat16:
            return logits
        return logits.float() if logits.dtype != torch.float32 else logits
    return deep_gemm.fp8_fp4_paged_mqa_logits(
        (q.contiguous(), q_scales.contiguous()),
        cache.view(cache.shape[0], page_size, 1, 68),
        weights.contiguous(),
        lengths,
        block_table,
        schedule,
        max_context,
        clean_logits=False,
        logits_dtype=torch.float32,
    )


@lru_cache(maxsize=None)
def _identity_page(device):
    return torch.zeros((1, 1), dtype=torch.int32, device=device)


def topk_decode(scores, lengths, out, *, canonical_in_kernel=False):
    """SG FP32 Decode selection, returning logical compressed-token indices."""
    from rtp_llm.models_py.kernels.ppu.attention.ppu_bf16_radix_topk import (
        canonicalize_topk_indices,
    )

    if scores.dtype != torch.float32 or lengths.dtype != torch.int32:
        raise ValueError("Decode TopK requires FP32 scores and int32 lengths")
    if out.shape[1] not in (512, 1024) or scores.shape[1] >= 2**31:
        raise ValueError("Decode TopK requires K=512/1024 and int32 score indices")
    if not scores.shape[0]:
        return out
    pages = _identity_page(scores.device).expand(scores.shape[0], 1)
    _module(
        "topk_decode",
        torch.cuda.get_device_capability(scores.device),
        out.shape[1],
        canonical_in_kernel,
    ).forward(scores, lengths, pages, out, 2**31, None)
    return out if canonical_in_kernel else canonicalize_topk_indices(out)


def topk_bf16_translate(
    scores,
    starts,
    ends,
    out,
    req_ids,
    block_table,
    entries_per_block: int,
    tokens_per_block: int,
) -> bool:
    """Fused BF16 Radix TopK-512 + block-table physical slot translation.

    Returns True if executed in-place into ``out`` (global slot IDs), or False
    when unsupported (caller falls back to ``topk_bf16`` + separate translator).
    """
    if (
        os.environ.get("DSV4_PPU_FAST_TOPK_BF16_512", "1").strip().lower()
        in ("0", "false", "off")
        or os.environ.get("DSV4_PPU_INDEXER_FUSE_TOPK_TRANSLATE", "1").strip().lower()
        in ("0", "false", "off")
    ):
        return False
    if (
        scores.dtype != torch.bfloat16
        or scores.ndim != 2
        or scores.stride(1) != 1
        or out.dtype != torch.int32
        or out.ndim != 2
        or out.shape[1] != 512
        or not out.is_contiguous()
        or starts.dtype != torch.int32
        or not starts.is_contiguous()
        or ends.dtype != torch.int32
        or not ends.is_contiguous()
        or req_ids.dtype != torch.int32
        or not req_ids.is_contiguous()
        or block_table.dtype != torch.int32
        or block_table.ndim != 2
        or block_table.stride(1) != 1
    ):
        return False
    rows, score_cols = int(scores.shape[0]), int(scores.shape[1])
    if score_cols >= 2**31:
        return False
    epb_shift = _pow2_shift(int(entries_per_block))
    tpb_shift = _pow2_shift(int(tokens_per_block))
    if epb_shift < 0 or tpb_shift < 0:
        return False
    if not rows:
        return True
    rt = _get_fused_topk_translate_runtime(True)
    if rt is None:
        return False
    stream = torch.cuda.current_stream(scores.device)
    rt(
        scores,
        starts,
        ends,
        out,
        req_ids,
        block_table,
        rows,
        int(scores.stride(0)),
        score_cols,
        int(block_table.stride(0)),
        int(block_table.shape[1]),
        epb_shift,
        tpb_shift,
        stream,
    )
    return True


def topk_bf16(scores, starts, ends, out):
    from rtp_llm.models_py.kernels.ppu.attention.ppu_bf16_radix_topk import (
        canonicalize_topk_indices,
    )

    if scores.dtype != torch.bfloat16 or scores.shape[1] >= 2**31:
        raise ValueError("BF16 TopK requires BF16 scores with fewer than 2**31 columns")
    if not scores.shape[0]:
        return out
    import os

    if (
        out.shape[1] == 512
        and os.environ.get("DSV4_PPU_FAST_TOPK_BF16_512", "1").strip().lower()
        not in ("0", "false", "off")
    ):
        if scores.shape[1] <= 32768:
            _module(
                "topk_bf16_512", torch.cuda.get_device_capability(scores.device), 512
            ).forward(scores, starts, ends, out)
            return out
        if (
            scores.shape[0] <= 512
            and scores.stride(1) == 1
            and out.is_contiguous()
            and starts.dtype == torch.int32
            and starts.is_contiguous()
            and ends.dtype == torch.int32
            and ends.is_contiguous()
        ):
            rt = _get_fused_topk_translate_runtime(False)
            if rt is not None:
                dummy = _identity_page(scores.device)
                stream = torch.cuda.current_stream(scores.device)
                rt(
                    scores,
                    starts,
                    ends,
                    out,
                    dummy,
                    dummy,
                    int(scores.shape[0]),
                    int(scores.stride(0)),
                    int(scores.shape[1]),
                    1,
                    1,
                    0,
                    0,
                    stream,
                )
                return out
    # A 1M prompt has 250K compressed candidates. The vendor two-pass
    # implementation is not safe for these widths; use checked selection.
    # The vendor launcher also selects its streaming kernel by row stride.
    if scores.shape[1] > 16384 or scores.stride(0) > 32768:
        _checked_bf16_topk(scores, starts, ends, out)
        return canonicalize_topk_indices(out)
    pages = _identity_page(scores.device).expand(scores.shape[0], 1)
    _module(
        "topk", torch.cuda.get_device_capability(scores.device), out.shape[1]
    ).forward(scores, starts, ends, pages, out, 2**31, None)
    # K=512 is sorted in shared memory before the final store. Keep the
    # standalone canonicalizer for K=1024, whose register kernel has fewer
    # threads than output indices.
    return out if out.shape[1] == 512 else canonicalize_topk_indices(out)


def _checked_bf16_topk(scores, starts, ends, out):
    """Native stream selection with exact per-row radix retries."""
    from rtp_llm.models_py.kernels.ppu.attention.ppu_bf16_radix_topk import bf16_radix_topk

    if scores.shape[1] > 262144 or out.shape[1] not in (512, 1024):
        raise ValueError(
            "Wide BF16 TopK supports at most 262144 columns and K=512/1024"
        )
    if out.stride(0) != out.shape[1] or not scores.shape[0]:
        return bf16_radix_topk(scores, starts, ends, out)
    fallback = torch.empty(scores.shape[0], dtype=torch.int32, device=scores.device)
    pages = _identity_page(scores.device).expand(scores.shape[0], 1)
    _module(
        "topk_checked", torch.cuda.get_device_capability(scores.device), out.shape[1]
    ).forward(scores, starts, ends, pages, out, fallback)
    return bf16_radix_topk(scores, starts, ends, out, rows_to_compute=fallback)
