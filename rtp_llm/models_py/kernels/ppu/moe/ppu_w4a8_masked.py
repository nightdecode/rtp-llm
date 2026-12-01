"""Masked W4A8 routed experts for DeepEP low-latency decode on PPU.

DeepEP delivers E4M3 rows with one FP32 scale per token. Both projections use
DeepGEMM's FP8 x MXFP4 masked grouped GEMM (W4A8_MXFP4_MMA weights), and the
SwiGLU between them requantizes each valid row to E4M3 with one FP32 scale.
"""

import os

import triton
import triton.language as tl
import torch


@triton.jit
def _swiglu_masked_token_fp8(
    gate_up,
    payload,
    scales,
    counts,
    in_e,
    in_m,
    out_e,
    out_m,
    sc_e,
    H: tl.constexpr,
    LIMIT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    expert = tl.program_id(1)
    rows = tl.load(counts + expert)
    col = tl.arange(0, BLOCK)
    for row in tl.range(tl.program_id(0), rows, tl.num_programs(0)):
        base = gate_up + expert.to(tl.int64) * in_e + row.to(tl.int64) * in_m
        gate = tl.load(base + col, col < H, 0).to(tl.float32)
        up = tl.load(base + H + col, col < H, 0).to(tl.float32)
        if LIMIT > 0:
            gate = tl.minimum(gate, LIMIT)
            up = tl.minimum(tl.maximum(up, -LIMIT), LIMIT)
        # Round the activation once at the BF16 boundary, as the other
        # producers do, before the per-token E4M3 quantization.
        value = ((gate * tl.sigmoid(gate)) * up).to(tl.bfloat16).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(value), 0), 1.0e-4)
        quant = tl.minimum(tl.maximum(value * tl.div_rn(448.0, amax), -448.0), 448.0)
        out = payload + expert.to(tl.int64) * out_e + row.to(tl.int64) * out_m
        tl.store(out + col, quant, col < H)
        tl.store(scales + expert.to(tl.int64) * sc_e + row, amax / 448.0)


# Programs per expert. Each program walks rows ``pid, pid + programs, ...``;
# small-batch decode experts receive ~4-40 rows (32 programs -> 8.7 us), while
# high-batch decode (m >= 1024, bs=32/64/rank) can see 200-1100 skewed rows per
# hot expert where 128 programs cuts straggler latency from 97.6 us -> 47.6 us
# (2.05x faster) and moderate routing from 39.0 -> 31.4 us.
# Override via DSV4_PPU_SWIGLU_MASKED_PROGRAMS.
_SWIGLU_PROGRAMS = 32
_SWIGLU_HIGHBS_PROGRAMS = 128


def _default_swiglu_programs(max_rows: int = 0) -> int:
    raw = os.environ.get("DSV4_PPU_SWIGLU_MASKED_PROGRAMS")
    if not raw:
        return _SWIGLU_HIGHBS_PROGRAMS if max_rows >= 1024 else _SWIGLU_PROGRAMS
    val = int(raw)
    if val > 0:
        return val
    return _SWIGLU_HIGHBS_PROGRAMS if max_rows >= 1024 else _SWIGLU_PROGRAMS


@triton.jit
def _quant_masked_token_fp8(
    x,
    payload,
    scales,
    counts,
    in_e,
    in_m,
    out_e,
    out_m,
    sc_e,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    expert = tl.program_id(1)
    rows = tl.load(counts + expert)
    col = tl.arange(0, BLOCK)
    mask = col < K
    for row in tl.range(tl.program_id(0), rows, tl.num_programs(0)):
        base = x + expert.to(tl.int64) * in_e + row.to(tl.int64) * in_m
        value = tl.load(base + col, mask, 0).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(value), 0), 1.0e-4)
        quant = tl.minimum(tl.maximum(value * tl.div_rn(448.0, amax), -448.0), 448.0)
        out = payload + expert.to(tl.int64) * out_e + row.to(tl.int64) * out_m
        tl.store(out + col, quant, mask)
        tl.store(scales + expert.to(tl.int64) * sc_e + row, amax / 448.0)


def quant_masked_token_fp8(x, counts, programs=_SWIGLU_PROGRAMS, out=None):
    """[E, M, K] BF16 -> ([E, M, K] E4M3, [E, M, 1] FP32); valid rows only.

    Per-row amax/448, same contract as the SwiGLU requant above. Used by the
    Prefill masked-W4A8 path after the BF16 DeepEP scatter.
    """
    e, m, k = x.shape
    if out is None:
        payload = torch.empty((e, m, k), dtype=torch.float8_e4m3fn, device=x.device)
        scales = torch.empty((e, m, 1), dtype=torch.float32, device=x.device)
    else:
        payload, scales = out
    _quant_masked_token_fp8[(programs, e)](
        x,
        payload,
        scales,
        counts,
        x.stride(0),
        x.stride(1),
        payload.stride(0),
        payload.stride(1),
        scales.stride(0),
        K=k,
        BLOCK=triton.next_power_of_2(k),
        num_warps=8,
    )
    return payload, scales


@triton.jit
def _swiglu_masked_token_fp8_persistent(
    gate_up,
    payload,
    scales,
    counts,
    in_e,
    in_m,
    out_e,
    out_m,
    sc_e,
    H: tl.constexpr,
    LIMIT: tl.constexpr,
    BLOCK: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    EXPERTS_POW2: tl.constexpr,
):
    """Distribute valid expert rows across a bounded persistent grid via device prefix-sum."""
    offs_e = tl.arange(0, EXPERTS_POW2)
    cnts = tl.load(counts + offs_e, mask=offs_e < NUM_EXPERTS, other=0)
    ends = tl.cumsum(cnts, axis=0)
    starts = ends - cnts
    total = tl.sum(cnts)
    col = tl.arange(0, BLOCK)
    mask = col < H
    for work in tl.range(tl.program_id(0), total, tl.num_programs(0)):
        expert = tl.sum((ends <= work).to(tl.int32))
        row = work - tl.sum(tl.where(offs_e == expert, starts, 0))
        base = gate_up + expert.to(tl.int64) * in_e + row.to(tl.int64) * in_m
        gate = tl.load(base + col, mask, 0).to(tl.float32)
        up = tl.load(base + H + col, mask, 0).to(tl.float32)
        if LIMIT > 0:
            gate = tl.minimum(gate, LIMIT)
            up = tl.minimum(tl.maximum(up, -LIMIT), LIMIT)
        value = ((gate * tl.sigmoid(gate)) * up).to(tl.bfloat16).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(value), 0), 1.0e-4)
        quant = tl.minimum(tl.maximum(value * tl.div_rn(448.0, amax), -448.0), 448.0)
        out = payload + expert.to(tl.int64) * out_e + row.to(tl.int64) * out_m
        tl.store(out + col, quant, mask)
        tl.store(scales + expert.to(tl.int64) * sc_e + row, amax / 448.0)


# Persistent grid size (8 CTAs/CU on 39-CU ZW-M890P -> 312 programs).
# Verified bit-exact on ZW-M890P vs 2D grid: -11% (bs=8 uni), -28% (bs=8 skewed),
# -32% (bs=24 skewed: 24.90 -> 17.02 us), and parity on bs=64 skewed (38.79 vs 38.21 us).
_SWIGLU_PERSISTENT_CTAS_PER_SM = 8


def swiglu_masked_token_fp8(gate_up, counts, swiglu_limit=None, programs=None, out=None):
    """[E, M, 2H] BF16 gate|up -> ([E, M, H] E4M3, [E, M, 1] FP32); valid rows only."""
    e, m, two_h = gate_up.shape
    h = two_h // 2
    if out is None:
        payload = torch.empty((e, m, h), dtype=torch.float8_e4m3fn, device=gate_up.device)
        scales = torch.empty((e, m, 1), dtype=torch.float32, device=gate_up.device)
    else:
        payload, scales = out
    use_persistent = (
        programs is None
        and not os.environ.get("DSV4_PPU_SWIGLU_MASKED_PROGRAMS")
        and os.environ.get("DSV4_PPU_SWIGLU_MASKED_PERSISTENT", "1").strip().lower()
        not in ("0", "false", "off")
        and 0 < e <= 64
    )
    if use_persistent:
        sm_count = torch.cuda.get_device_properties(gate_up.device).multi_processor_count
        grid_n = max(sm_count * _SWIGLU_PERSISTENT_CTAS_PER_SM, 1)
        _swiglu_masked_token_fp8_persistent[(grid_n,)](
            gate_up,
            payload,
            scales,
            counts,
            gate_up.stride(0),
            gate_up.stride(1),
            payload.stride(0),
            payload.stride(1),
            scales.stride(0),
            H=h,
            LIMIT=float(swiglu_limit or 0.0),
            BLOCK=triton.next_power_of_2(h),
            NUM_EXPERTS=e,
            EXPERTS_POW2=triton.next_power_of_2(e),
            num_warps=4,
        )
        return payload, scales
    if programs is None:
        programs = _default_swiglu_programs(m)
    _swiglu_masked_token_fp8[(programs, e)](
        gate_up,
        payload,
        scales,
        counts,
        gate_up.stride(0),
        gate_up.stride(1),
        payload.stride(0),
        payload.stride(1),
        scales.stride(0),
        H=h,
        LIMIT=float(swiglu_limit or 0.0),
        BLOCK=triton.next_power_of_2(h),
        num_warps=4,
    )
    return payload, scales


def w4a8_experts_masked(
    expert_x,
    weight13,
    weight2,
    counts,
    *,
    inter,
    expected_m,
    swiglu_limit=None,
    out=None,
    configs=None,
    workspace=None,
):
    """Two masked W4A8 GEMMs around SwiGLU; rows beyond ``counts`` are undefined.

    ``expert_x`` is (E4M3 [E, M, D], FP32 [E, M, 1]); each weight is the
    (weights, scales, inv_scale) triple from W4A8_MXFP4_MMA preprocessing.
    ``workspace`` optionally supplies (gate_up [E, M, 2I] BF16, hidden
    [E, M, I] E4M3, hidden_scale [E, M, 1] FP32) so no per-call allocation is
    needed, e.g. on a side stream inside CUDA Graph capture.
    """
    import deep_gemm

    x, scale = expert_x
    w13, s13, inv13 = weight13
    w2, s2, inv2 = weight2
    e, m, d = x.shape
    if scale.shape != (e, m, 1) or counts.shape != (e,) or counts.dtype != torch.int32:
        raise ValueError("W4A8 experts require [E,M,D] E4M3 rows, [E,M,1] scales and int32 counts")
    kwargs = {"configs": configs} if configs is not None else {}
    if workspace is None:
        gate_up = torch.empty((e, m, 2 * inter), dtype=torch.bfloat16, device=x.device)
        hidden_out = None
    else:
        gate_up, hidden_payload, hidden_scale = workspace
        if gate_up.shape != (e, m, 2 * inter) or hidden_payload.shape != (e, m, inter):
            raise ValueError("W4A8 workspace does not match the dispatched expert rows")
        hidden_out = (hidden_payload, hidden_scale)
    deep_gemm.m_grouped_gemm_fp8_fp4_bf16_nt_masked(
        (x, scale), (w13, s13), gate_up, counts, expected_m, inv_scale=inv13, **kwargs
    )
    hidden = swiglu_masked_token_fp8(gate_up, counts, swiglu_limit, out=hidden_out)
    if out is None:
        out = torch.empty((e, m, d), dtype=torch.bfloat16, device=x.device)
    deep_gemm.m_grouped_gemm_fp8_fp4_bf16_nt_masked(
        hidden, (w2, s2), out, counts, expected_m, inv_scale=inv2, **kwargs
    )
    return out
