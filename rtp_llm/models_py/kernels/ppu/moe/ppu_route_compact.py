"""One-pass route compaction for the Prefill EP nopad MoE flow.

The stock ``_compact_fp8_routes_nopad`` builds the expert-grouped layout with a
global argsort plus a chain of index_selects/scatter_adds — the gathers alone
move the full activation payload twice.  This fused variant is a counting
scatter: per-expert write cursors start at the exclusive counts prefix, one
program per received token copies each valid route row to its slot and records
the inverse map.  Row order inside an expert is atomic-arrival order; every
downstream consumer (grouped GEMM rows, the route gather) is row-order
invariant, so final outputs are bitwise identical to the argsort version.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _compact_routes_fused_kernel(
    payload,
    scale,
    weights,
    ids,
    cursor,
    out_payload,
    out_scale,
    out_weights,
    out_expert,
    output_index,
    stride_p,
    stride_ps,
    stride_w,
    stride_ids,
    stride_cp,
    stride_cs,
    stride_oi,
    E: tl.constexpr,
    TOPK: tl.constexpr,
    K: tl.constexpr,
    S: tl.constexpr,
    BLK: tl.constexpr,
    BLS: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    for s in tl.static_range(TOPK):
        e = tl.load(ids + t * stride_ids + s)
        oi_ptr = output_index + t * stride_oi + s
        if (e >= 0) and (e < E):
            dest = tl.atomic_add(cursor + e, 1).to(tl.int64)
            tl.store(oi_ptr, dest)
            for k0 in range(0, K, BLK):
                col = k0 + tl.arange(0, BLK)
                mask = col < K
                v = tl.load(payload + t * stride_p + col, mask, 0)
                tl.store(out_payload + dest * stride_cp + col, v, mask)
            for k0 in range(0, S, BLS):
                col = k0 + tl.arange(0, BLS)
                mask = col < S
                v = tl.load(scale + t * stride_ps + col, mask, 0.0)
                tl.store(out_scale + dest * stride_cs + col, v, mask)
            tl.store(out_weights + dest, tl.load(weights + t * stride_w + s))
            tl.store(out_expert + dest, e)
        else:
            tl.store(oi_ptr, -1)


def compact_routes_fused(payload, scale, ids, weights, num_experts, counts_device, total_valid):
    """Compact (payload, scale) rows by local expert id; valid routes only.

    ``counts_device`` is the int32 [E] per-expert receive counts and
    ``total_valid`` their host-side sum (both already known to the dispatch's
    caller, so no device sync).  Returns (compact_payload, compact_scale,
    expert_ids, output_index, counts_device, compact_weights) in the exact
    layout the nopad grouped GEMM consumes.
    """
    orig_dtype = payload.dtype
    m, k = payload.shape
    s = scale.shape[1]
    topk = ids.shape[1]
    device = payload.device
    dense_rows = int(total_valid)
    payload = payload.view(torch.uint8) if payload.dtype != torch.uint8 else payload
    out_payload_u8 = torch.empty((dense_rows, k), dtype=torch.uint8, device=device)
    out_scale = torch.empty((dense_rows, s), dtype=scale.dtype, device=device)
    out_weights = torch.empty((dense_rows,), dtype=torch.float32, device=device)
    out_expert = torch.empty((dense_rows,), dtype=torch.int32, device=device)
    output_index = torch.empty((m, topk), dtype=torch.int32, device=device)
    offsets = torch.cumsum(counts_device, 0, dtype=torch.int32) - counts_device
    cursor = offsets.clone()
    _compact_routes_fused_kernel[(m,)](
        payload,
        scale,
        weights,
        ids,
        cursor,
        out_payload_u8,
        out_scale,
        out_weights,
        out_expert,
        output_index,
        payload.stride(0),
        scale.stride(0),
        weights.stride(0),
        ids.stride(0),
        out_payload_u8.stride(0),
        out_scale.stride(0),
        output_index.stride(0),
        E=num_experts,
        TOPK=topk,
        K=k,
        S=s,
        BLK=1024,
        BLS=triton.next_power_of_2(s),
        num_warps=4,
    )
    return out_payload_u8.view(orig_dtype), out_scale, out_expert, output_index, counts_device, out_weights
