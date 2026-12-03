"""Sparse route gather for the Prefill EP nopad MoE flow.

The stock ``gather_local_loop_compatible`` is fail-closed on a dense contract
(down rows == tokens * topk), which forces the EP flow to carry DeepEP's
padding slots and the non-local slots through both GEMMs and the SwiGLU/quant
in between — at topk=6 with ~30% of slots valid per received token, that is
3x the elementwise work.  This Triton gather has no dense contract: it sums
each token's valid compact rows directly, so the whole pipeline can run on the
valid-prefix layout (rows == sum(expert counts)).
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _route_gather_sum_kernel(
    down,
    output_index,
    out,
    stride_down,
    stride_oidx,
    stride_out,
    TOPK: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    for k0 in range(0, K, BLOCK):
        cols = k0 + col
        mask = cols < K
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for s in tl.static_range(TOPK):
            row = tl.load(output_index + token * stride_oidx + s).to(tl.int64)
            if row >= 0:
                acc += tl.load(down + row * stride_down + cols, mask, 0.0).to(tl.float32)
        tl.store(out + token * stride_out + cols, acc, mask)


def route_gather_sum(down, output_index, out_dtype=torch.bfloat16):
    """Sum each token's valid expert rows: down [R, K] BF16, output_index
    [M, TOPK] (int32/int64, -1 = skip) -> out [M, K].

    FP32 accumulation over the (≤TOPK) BF16 rows, one BF16 store — the same
    rounding the dense gather + cast performs.
    """
    if down.ndim != 2 or down.dtype != torch.bfloat16 or not down.is_contiguous():
        raise ValueError("route gather requires contiguous BF16 [R, K] rows")
    if output_index.ndim != 2 or not output_index.is_contiguous():
        raise ValueError("route gather requires [M, TOPK] output_index")
    m, topk = output_index.shape
    k = down.shape[1]
    out = torch.empty((m, k), dtype=out_dtype, device=down.device)
    if m == 0:
        return out
    _route_gather_sum_kernel[(m,)](
        down,
        output_index,
        out,
        down.stride(0),
        output_index.stride(0),
        out.stride(0),
        TOPK=topk,
        K=k,
        BLOCK=1024,
        num_warps=4,
    )
    return out
