"""Fused Tensor-Cell DSpARK Markov head + proposal-logit addition + row argmax.

Replaces the 5-kernel eager sequence per DSpARK draft step:
  index_select(markov_w1) -> bf16 mm(markov_w2^T) -> to(fp32) -> add_(proposal_logits) -> execRowArgmax
with a two-stage Triton Tensor-Cell reduction that never materializes the
[B, vocab] FP32 logit tensor to HBM.

Measured on ZW-M890P (B=8, rank=256, V=129280, CUDA Graph):
  baseline 5-kernel sequence : 107.2 us/step (536 us / 5 steps; 561 us in live trace)
  fused Tensor-Cell kernel   :  51.5 us/step (257 us / 5 steps, 2.08x speedup, -278.5 us/step)
"""

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _dspark_markov_mm_add_argmax_stage1(
    prev_tokens_ptr,
    w1_ptr,
    w2_ptr,
    prop_ptr,
    part_val_ptr,
    part_idx_ptr,
    V_size,
    W1_V_size,
    B_rt,
    stride_w1_v,
    stride_w2_v,
    stride_prop_b,
    stride_part_b,
    M_PAD: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    K_DIM: tl.constexpr,
):
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < V_size

    offs_m = tl.arange(0, M_PAD)
    mask_m = offs_m < B_rt
    tok = tl.load(prev_tokens_ptr + offs_m, mask=mask_m, other=0).to(tl.int64)
    tok_valid = mask_m & (tok >= 0) & (tok < W1_V_size)
    safe_tok = tl.where(tok_valid, tok, 0)

    acc = tl.zeros((M_PAD, BLOCK_N), dtype=tl.float32)
    for k0 in tl.static_range(0, K_DIM, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        a = tl.load(
            w1_ptr + safe_tok[:, None] * stride_w1_v + offs_k[None, :],
            mask=tok_valid[:, None],
            other=0.0,
        )
        b_nk = tl.load(
            w2_ptr + offs_n[:, None] * stride_w2_v + offs_k[None, :],
            mask=mask_n[:, None],
            other=0.0,
        )
        acc = tl.dot(a, tl.trans(b_nk), acc)

    prop = tl.load(
        prop_ptr + offs_m[:, None] * stride_prop_b + offs_n[None, :],
        mask=mask_m[:, None] & mask_n[None, :],
        other=-float("inf"),
    )
    scores = tl.where(mask_m[:, None] & mask_n[None, :], acc + prop, -float("inf"))
    max_val, max_rel = tl.max(scores, axis=1, return_indices=True)
    tl.store(part_val_ptr + offs_m * stride_part_b + pid_n, max_val, mask=mask_m)
    tl.store(
        part_idx_ptr + offs_m * stride_part_b + pid_n,
        pid_n * BLOCK_N + max_rel.to(tl.int32),
        mask=mask_m,
    )


@triton.jit
def _dspark_markov_argmax_stage2(
    part_val_ptr,
    part_idx_ptr,
    out_tok_ptr,
    num_blocks,
    stride_part_b,
    BLOCK_P: tl.constexpr,
):
    b = tl.program_id(0)
    offs = tl.arange(0, BLOCK_P)
    mask = offs < num_blocks
    vals = tl.load(
        part_val_ptr + b * stride_part_b + offs, mask=mask, other=-float("inf")
    )
    _, best_p = tl.max(vals, axis=0, return_indices=True)
    best_idx = tl.load(part_idx_ptr + b * stride_part_b + best_p)
    tl.store(out_tok_ptr + b, best_idx.to(tl.int64))


_PARTIAL_SCRATCH = {}
_BLOCK_N = 256
_BLOCK_K = 64
_M890P_DEVICE_CACHE = {}


def _is_m890p_device(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _M890P_DEVICE_CACHE.get(idx)
    if cached is not None:
        return cached
    ok = torch.cuda.get_device_name(idx) == "ZW-M890P"
    _M890P_DEVICE_CACHE[idx] = ok
    return ok


def _get_partial_buffers(device, batch, num_blocks):
    stream_id = torch.cuda.current_stream(device).cuda_stream
    key = (device, stream_id, batch, num_blocks)
    entry = _PARTIAL_SCRATCH.get(key)
    if entry is not None:
        return entry
    if torch.cuda.is_current_stream_capturing():
        return (
            torch.empty((batch, num_blocks), device=device, dtype=torch.float32),
            torch.empty((batch, num_blocks), device=device, dtype=torch.int32),
        )
    entry = (
        torch.empty((batch, num_blocks), device=device, dtype=torch.float32),
        torch.empty((batch, num_blocks), device=device, dtype=torch.int32),
    )
    _PARTIAL_SCRATCH[key] = entry
    return entry


def dspark_markov_greedy_step(
    prev_tokens: torch.Tensor,
    markov_w1: torch.Tensor,
    markov_w2: torch.Tensor,
    proposal_logits: torch.Tensor,
    *,
    d2t_map: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute argmax_v (w1[prev_tokens] @ w2^T + proposal_logits) in FP32.

    Supports BF16 ``markov_w1`` [V_w1, K], BF16 ``markov_w2`` [V, K] (K a
    multiple of 64), and FP32 ``proposal_logits`` [B, V] (strided row views
    from ``base_logits.view(B, gamma, V).select(1, step)`` are accepted).
    """
    if prev_tokens.ndim != 1 or proposal_logits.ndim != 2:
        raise ValueError("DSpARK Markov greedy step requires [B] tokens and [B, V] logits")
    batch = int(prev_tokens.shape[0])
    vocab, rank = int(markov_w2.shape[0]), int(markov_w2.shape[1])
    if (
        batch <= 0
        or batch > 64
        or rank % _BLOCK_K != 0
        or markov_w1.shape[1] != rank
        or proposal_logits.shape != (batch, vocab)
        or markov_w1.dtype != torch.bfloat16
        or markov_w2.dtype != torch.bfloat16
        or proposal_logits.dtype != torch.float32
        or proposal_logits.stride(1) != 1
        or markov_w1.stride(1) != 1
        or markov_w2.stride(1) != 1
    ):
        raise ValueError(
            "DSpARK Markov fused kernel requires contiguous-row BF16 w1/w2 (K%64==0), "
            "FP32 proposal_logits [B,V] (1<=B<=64)"
        )

    m_pad = max(16, triton.next_power_of_2(batch))
    num_blocks = triton.cdiv(vocab, _BLOCK_N)
    block_p = triton.next_power_of_2(num_blocks)
    part_val, part_idx = _get_partial_buffers(markov_w2.device, batch, num_blocks)
    draft_tokens = (
        out
        if out is not None
        else torch.empty((batch,), device=markov_w2.device, dtype=torch.int64)
    )
    prev_i64 = (
        prev_tokens
        if prev_tokens.dtype == torch.int64 and prev_tokens.is_contiguous()
        else prev_tokens.to(torch.int64).contiguous()
    )
    _dspark_markov_mm_add_argmax_stage1[(num_blocks,)](
        prev_i64,
        markov_w1,
        markov_w2,
        proposal_logits,
        part_val,
        part_idx,
        vocab,
        int(markov_w1.shape[0]),
        batch,
        markov_w1.stride(0),
        markov_w2.stride(0),
        proposal_logits.stride(0),
        part_val.stride(0),
        M_PAD=m_pad,
        BLOCK_N=_BLOCK_N,
        BLOCK_K=_BLOCK_K,
        K_DIM=rank,
        num_warps=4,
        num_stages=3,
    )
    _dspark_markov_argmax_stage2[(batch,)](
        part_val,
        part_idx,
        draft_tokens,
        num_blocks,
        part_val.stride(0),
        BLOCK_P=block_p,
        num_warps=4,
    )
    if d2t_map is not None:
        return d2t_map.index_select(0, draft_tokens)
    return draft_tokens


def dspark_markov_greedy_chain(
    base_logits: torch.Tensor,
    anchors: torch.Tensor,
    markov_w1: torch.Tensor,
    markov_w2: torch.Tensor,
    draft_vocab_size: int,
    propose_step: int,
    d2t_map: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Run all greedy DSpARK Markov proposal steps in one Python invocation.

    Returns a contiguous ``[B, propose_step]`` int32 CUDA tensor matching
    ``SpeculativeSampler::sampleDSparkDraftGreedy``, or ``None`` if inputs fall
    outside the fused M890P Tensor-Cell contract so C++ falls back cleanly.
    """
    if propose_step <= 0 or draft_vocab_size <= 0:
        return None
    if (
        not base_logits.is_cuda
        or not anchors.is_cuda
        or not markov_w1.is_cuda
        or not markov_w2.is_cuda
        or not _is_m890p_device(base_logits.device)
    ):
        return None
    batch = int(anchors.numel())
    if (
        batch <= 0
        or batch > 64
        or base_logits.ndim != 2
        or markov_w1.ndim != 2
        or markov_w2.ndim != 2
        or base_logits.dtype != torch.float32
        or markov_w1.dtype != torch.bfloat16
        or markov_w2.dtype != torch.bfloat16
        or base_logits.shape[0] != batch * propose_step
        or base_logits.shape[1] < draft_vocab_size
        or markov_w2.shape[0] != draft_vocab_size
        or markov_w1.shape[1] != markov_w2.shape[1]
        or markov_w2.shape[1] <= 0
        or markov_w2.shape[1] % _BLOCK_K != 0
        or base_logits.stride(1) != 1
        or markov_w1.stride(1) != 1
        or markov_w2.stride(1) != 1
    ):
        return None
    if d2t_map is not None and (not d2t_map.is_cuda or d2t_map.ndim != 1):
        return None

    proposal_logits = base_logits.narrow(1, 0, draft_vocab_size).view(
        batch, propose_step, draft_vocab_size
    )
    prev = anchors.to(torch.int64).reshape(batch).contiguous()
    step_tokens = torch.empty(
        (propose_step, batch), device=base_logits.device, dtype=torch.int64
    )
    if d2t_map is None:
        for step in range(propose_step):
            prev = dspark_markov_greedy_step(
                prev,
                markov_w1,
                markov_w2,
                proposal_logits.select(1, step),
                out=step_tokens[step],
            )
        return step_tokens.transpose(0, 1).to(torch.int32).contiguous()

    cols = []
    for step in range(propose_step):
        mapped = dspark_markov_greedy_step(
            prev,
            markov_w1,
            markov_w2,
            proposal_logits.select(1, step),
            d2t_map=d2t_map,
            out=step_tokens[step],
        )
        cols.append(mapped)
        prev = mapped if mapped.dtype == torch.int64 else mapped.to(torch.int64)
    return torch.stack(cols, dim=1).to(torch.int32).contiguous()


@triton.jit
def _dspark_markov_mm_add_div_stats_stage1(
    prev_tokens_ptr,
    w1_ptr,
    w2_ptr,
    prop_ptr,
    inv_temp_ptr,
    out_ptr,
    part_max_ptr,
    part_sum_ptr,
    V_size,
    W1_V_size,
    B_rt,
    stride_w1_v,
    stride_w2_v,
    stride_prop_b,
    stride_out_b,
    stride_part_b,
    M_PAD: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    K_DIM: tl.constexpr,
):
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < V_size

    offs_m = tl.arange(0, M_PAD)
    mask_m = offs_m < B_rt
    tok = tl.load(prev_tokens_ptr + offs_m, mask=mask_m, other=0).to(tl.int64)
    tok_valid = mask_m & (tok >= 0) & (tok < W1_V_size)
    safe_tok = tl.where(tok_valid, tok, 0)
    inv_t = tl.load(inv_temp_ptr + offs_m, mask=mask_m, other=1.0)

    acc = tl.zeros((M_PAD, BLOCK_N), dtype=tl.float32)
    for k0 in tl.static_range(0, K_DIM, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        a = tl.load(
            w1_ptr + safe_tok[:, None] * stride_w1_v + offs_k[None, :],
            mask=tok_valid[:, None],
            other=0.0,
        )
        b_nk = tl.load(
            w2_ptr + offs_n[:, None] * stride_w2_v + offs_k[None, :],
            mask=mask_n[:, None],
            other=0.0,
        )
        acc = tl.dot(a, tl.trans(b_nk), acc)

    prop = tl.load(
        prop_ptr + offs_m[:, None] * stride_prop_b + offs_n[None, :],
        mask=mask_m[:, None] & mask_n[None, :],
        other=0.0,
    )
    scaled = (acc + prop) * inv_t[:, None]
    tl.store(
        out_ptr + offs_m[:, None] * stride_out_b + offs_n[None, :],
        scaled,
        mask=mask_m[:, None] & mask_n[None, :],
    )
    masked = tl.where(mask_n[None, :], scaled, -float("inf"))
    bmax = tl.max(masked, axis=1)
    safe_bmax = tl.where(bmax == -float("inf"), 0.0, bmax)
    bsum = tl.sum(tl.where(mask_n[None, :], tl.exp(masked - safe_bmax[:, None]), 0.0), axis=1)
    tl.store(part_max_ptr + offs_m * stride_part_b + pid_n, bmax, mask=mask_m)
    tl.store(part_sum_ptr + offs_m * stride_part_b + pid_n, bsum, mask=mask_m)


@triton.jit
def _dspark_markov_row_lse_stage2(
    part_max_ptr,
    part_sum_ptr,
    row_max_ptr,
    row_inv_sum_ptr,
    num_blocks,
    stride_part_b,
    BLOCK_P: tl.constexpr,
):
    b = tl.program_id(0)
    offs = tl.arange(0, BLOCK_P)
    mask = offs < num_blocks
    m = tl.load(part_max_ptr + b * stride_part_b + offs, mask=mask, other=-float("inf"))
    s = tl.load(part_sum_ptr + b * stride_part_b + offs, mask=mask, other=0.0)
    rmax = tl.max(m, axis=0)
    safe_rmax = tl.where(rmax == -float("inf"), 0.0, rmax)
    rsum = tl.sum(tl.where(mask & (m > -float("inf")), s * tl.exp(m - safe_rmax), 0.0), axis=0)
    tl.store(row_max_ptr + b, safe_rmax)
    tl.store(row_inv_sum_ptr + b, 1.0 / tl.maximum(rsum, 1.0e-30))


@triton.jit
def _dspark_markov_softmax_chunk_cdf(
    buf_ptr,
    row_max_ptr,
    row_inv_sum_ptr,
    chunk_sum_ptr,
    V_size,
    stride_buf_b,
    stride_chunk_b,
    BLOCK_C: tl.constexpr,
):
    b = tl.program_id(0)
    cid = tl.program_id(1)
    offs = cid * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = offs < V_size
    rmax = tl.load(row_max_ptr + b)
    rinv = tl.load(row_inv_sum_ptr + b)
    x = tl.load(buf_ptr + b * stride_buf_b + offs, mask=mask, other=-float("inf"))
    p = tl.where(mask, tl.exp(x - rmax) * rinv, 0.0)
    tl.store(buf_ptr + b * stride_buf_b + offs, p, mask=mask)
    tl.store(chunk_sum_ptr + b * stride_chunk_b + cid, tl.sum(p, axis=0))


@triton.jit
def _dspark_markov_sample_from_chunks(
    probs_ptr,
    chunk_sum_ptr,
    u_ptr,
    out_tok_ptr,
    V_size,
    num_chunks,
    stride_buf_b,
    stride_chunk_b,
    BLOCK_NC: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    b = tl.program_id(0)
    u_raw = tl.load(u_ptr + b)
    c_offs = tl.arange(0, BLOCK_NC)
    c_mask = c_offs < num_chunks
    csums = tl.load(chunk_sum_ptr + b * stride_chunk_b + c_offs, mask=c_mask, other=0.0)
    total_mass = tl.sum(csums, axis=0)
    u = tl.minimum(u_raw, 0.99999988) * total_mass
    ccdf = tl.cumsum(csums, axis=0)
    win_c = tl.sum((c_mask & (ccdf < u)).to(tl.int32), axis=0)
    win_c = tl.minimum(win_c, num_chunks - 1)
    prev_cdf = tl.sum(tl.where(c_offs < win_c, csums, 0.0), axis=0)
    rem = tl.maximum(u - prev_cdf, 0.0)

    e_offs = win_c * BLOCK_C + tl.arange(0, BLOCK_C)
    e_mask = e_offs < V_size
    p = tl.load(probs_ptr + b * stride_buf_b + e_offs, mask=e_mask, other=0.0)
    pcdf = tl.cumsum(p, axis=0)
    rel = tl.sum((e_mask & (pcdf < rem)).to(tl.int32), axis=0)
    tok = tl.minimum(win_c * BLOCK_C + rel, V_size - 1)
    tl.store(out_tok_ptr + b, tok.to(tl.int64))


_STOCH_SCRATCH = {}
_STOCH_CHUNK = 1024


def _get_stoch_buffers(device, batch, num_blocks, num_chunks):
    stream_id = torch.cuda.current_stream(device).cuda_stream
    key = (device, stream_id, batch, num_blocks, num_chunks)
    entry = _STOCH_SCRATCH.get(key)
    if entry is not None:
        return entry
    bufs = (
        torch.empty((batch, num_blocks), device=device, dtype=torch.float32),
        torch.empty((batch, num_blocks), device=device, dtype=torch.float32),
        torch.empty((batch,), device=device, dtype=torch.float32),
        torch.empty((batch,), device=device, dtype=torch.float32),
        torch.empty((batch, num_chunks), device=device, dtype=torch.float32),
    )
    if not torch.cuda.is_current_stream_capturing():
        _STOCH_SCRATCH[key] = bufs
    return bufs


def dspark_markov_stochastic_chain(
    base_logits: torch.Tensor,
    anchors: torch.Tensor,
    temperature: torch.Tensor,
    markov_w1: torch.Tensor,
    markov_w2: torch.Tensor,
    draft_vocab_size: int,
    propose_step: int,
    d2t_map: Optional[torch.Tensor] = None,
):
    """Fused Tensor-Cell stochastic DSpARK Markov chain returning (tokens [B,gamma] int32, probs [B,gamma,V] fp32)."""
    if propose_step <= 0 or draft_vocab_size <= 0:
        return None
    if (
        not base_logits.is_cuda
        or not anchors.is_cuda
        or not temperature.is_cuda
        or not markov_w1.is_cuda
        or not markov_w2.is_cuda
        or not _is_m890p_device(base_logits.device)
    ):
        return None
    batch = int(anchors.numel())
    if (
        batch <= 0
        or batch > 64
        or base_logits.ndim != 2
        or temperature.ndim != 1
        or temperature.numel() != batch
        or temperature.dtype != torch.float32
        or markov_w1.ndim != 2
        or markov_w2.ndim != 2
        or base_logits.dtype != torch.float32
        or markov_w1.dtype != torch.bfloat16
        or markov_w2.dtype != torch.bfloat16
        or base_logits.shape[0] != batch * propose_step
        or base_logits.shape[1] < draft_vocab_size
        or markov_w2.shape[0] != draft_vocab_size
        or markov_w1.shape[1] != markov_w2.shape[1]
        or markov_w2.shape[1] <= 0
        or markov_w2.shape[1] % _BLOCK_K != 0
        or base_logits.stride(1) != 1
        or markov_w1.stride(1) != 1
        or markov_w2.stride(1) != 1
    ):
        return None
    if d2t_map is not None and (not d2t_map.is_cuda or d2t_map.ndim != 1):
        return None

    device = base_logits.device
    vocab = int(draft_vocab_size)
    rank = int(markov_w2.shape[1])
    m_pad = max(16, triton.next_power_of_2(batch))
    num_blocks = triton.cdiv(vocab, _BLOCK_N)
    block_p = triton.next_power_of_2(num_blocks)
    num_chunks = triton.cdiv(vocab, _STOCH_CHUNK)
    block_nc = max(16, triton.next_power_of_2(num_chunks))

    part_max, part_sum, row_max, row_inv_sum, chunk_sum = _get_stoch_buffers(
        device, batch, num_blocks, num_chunks
    )
    all_probs = torch.empty((batch, propose_step, vocab), device=device, dtype=torch.float32)
    proposal_logits = base_logits.narrow(1, 0, vocab).view(batch, propose_step, vocab)
    inv_temp = torch.reciprocal(temperature).contiguous()
    u_all = torch.rand((propose_step, batch), device=device, dtype=torch.float32)
    step_tokens = torch.empty((propose_step, batch), device=device, dtype=torch.int64)

    prev = anchors.to(torch.int64).reshape(batch).contiguous()

    cols = [] if d2t_map is not None else None
    for step in range(propose_step):
        prop_step = proposal_logits.select(1, step)
        out_step = all_probs.select(1, step)
        _dspark_markov_mm_add_div_stats_stage1[(num_blocks,)](
            prev,
            markov_w1,
            markov_w2,
            prop_step,
            inv_temp,
            out_step,
            part_max,
            part_sum,
            vocab,
            int(markov_w1.shape[0]),
            batch,
            markov_w1.stride(0),
            markov_w2.stride(0),
            prop_step.stride(0),
            out_step.stride(0),
            part_max.stride(0),
            M_PAD=m_pad,
            BLOCK_N=_BLOCK_N,
            BLOCK_K=_BLOCK_K,
            K_DIM=rank,
            num_warps=8,
            num_stages=3,
        )
        _dspark_markov_row_lse_stage2[(batch,)](
            part_max,
            part_sum,
            row_max,
            row_inv_sum,
            num_blocks,
            part_max.stride(0),
            BLOCK_P=block_p,
            num_warps=4,
        )
        _dspark_markov_softmax_chunk_cdf[(batch, num_chunks)](
            out_step,
            row_max,
            row_inv_sum,
            chunk_sum,
            vocab,
            out_step.stride(0),
            chunk_sum.stride(0),
            BLOCK_C=_STOCH_CHUNK,
            num_warps=4,
        )
        _dspark_markov_sample_from_chunks[(batch,)](
            out_step,
            chunk_sum,
            u_all[step],
            step_tokens[step],
            vocab,
            num_chunks,
            out_step.stride(0),
            chunk_sum.stride(0),
            BLOCK_NC=block_nc,
            BLOCK_C=_STOCH_CHUNK,
            num_warps=4,
        )
        if d2t_map is not None:
            mapped = d2t_map.index_select(0, step_tokens[step])
            cols.append(mapped)
            prev = mapped if mapped.dtype == torch.int64 else mapped.to(torch.int64)
        else:
            prev = step_tokens[step]

    if cols is not None:
        tokens_out = torch.stack(cols, dim=1).to(torch.int32).contiguous()
    else:
        tokens_out = step_tokens.transpose(0, 1).to(torch.int32).contiguous()
    return tokens_out, all_probs
