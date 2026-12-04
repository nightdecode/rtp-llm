"""JIT CUDA launchers for M890P decode mHC pre-norm-quant and uint4 post-sum."""

import os
from pathlib import Path

import torch

_CUH_INCLUDE = ('"' + str(Path(__file__).with_name("ppu_mhc_cuda.cuh")) + '"',)
_POST_SUM_CACHE = {}
_PRE_NORM_QUANT_CACHE = {}
_HC_HEAD_RMSNORM_CACHE = {}
_M890P_DEVICE_CACHE = {}

_POST_SUM_TEMPLATE = """
constexpr bool FUSE_SUM = {FUSE_SUM};
ppu_mhc_cuda::fast_hc_post_sum_uint4<FUSE_SUM><<<dim3(m, 8, 1), 64, 0, stream>>>(
    routed, shared_in, res_in, post, comb, res_out, m
);
"""

_PRE_NORM_QUANT_TEMPLATE = """
constexpr bool COL_SCALES = {COL_SCALES};
constexpr bool UE8M0 = {UE8M0};
constexpr bool EMIT_ROW_FP8 = {EMIT_ROW_FP8};
ppu_mhc_cuda::splitcta_pre_norm_quant_ieee<8, COL_SCALES, UE8M0, true, EMIT_ROW_FP8><<<2 * m, 256, 0, stream>>>(
    partials, squares, mhc_scale, mhc_base, residual, norm_w,
    post_mix, comb_mix, layer_in, reinterpret_cast<uint8_t*>(qout), qscale,
    m, num_splits, sinkhorn_iters, rms_eps, hc_eps, norm_eps,
    EMIT_ROW_FP8 ? row_qout : nullptr,
    EMIT_ROW_FP8 ? row_qscale : nullptr
);
"""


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


def mhc_splitcta_enabled() -> bool:
    return os.environ.get("DSV4_PPU_DECODE_MHC_SPLITCTA", "1") != "0"


def mhc_cuda_post_sum_enabled() -> bool:
    return os.environ.get("DSV4_PPU_DECODE_MHC_CUDA_POST_SUM", "1") != "0"


def try_cuda_hc_post_sum(
    routed: torch.Tensor,
    shared: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    out: torch.Tensor,
    *,
    fuse_sum: bool,
) -> bool:
    """Launch 128-bit uint4 CUDA HC post-sum when eligible; return False to fall back."""
    if not mhc_cuda_post_sum_enabled():
        return False
    if not residual.is_cuda or not _is_m890p_device(residual.device):
        return False
    if residual.ndim not in (3, 4) or residual.shape[-2:] != (4, 4096):
        return False
    rows = residual.numel() // 16384
    if not (0 < rows <= 512):
        return False
    if (
        routed.dtype != torch.bfloat16
        or residual.dtype != torch.bfloat16
        or out.dtype != torch.bfloat16
        or post.dtype != torch.float32
        or comb.dtype != torch.float32
        or (fuse_sum and shared.dtype != torch.bfloat16)
    ):
        return False
    tensors = (routed, shared, residual, post, comb, out) if fuse_sum else (
        routed, residual, post, comb, out
    )
    if any(t.device != residual.device or not t.is_contiguous() for t in tensors):
        return False
    vec_tensors = (routed, shared, residual, out) if fuse_sum else (routed, residual, out)
    if any(t.data_ptr() % 16 != 0 for t in vec_tensors):
        return False

    key = bool(fuse_sum)
    runtime = _POST_SUM_CACHE.get(key)
    stream = torch.cuda.current_stream(residual.device)
    shared_arg = shared if fuse_sum else routed
    args = (routed, shared_arg, residual, post, comb, out, rows, stream)
    if runtime is None:
        if torch.cuda.is_current_stream_capturing():
            return False
        from rtp_llm.models_py.kernels.ppu.jit.ppu_jit_compiler import compile_and_load

        runtime = compile_and_load(
            name="rtp_dsv4_hc_post_sum_uint4_v1",
            keys={"FUSE_SUM": "true" if key else "false"},
            includes=_CUH_INCLUDE,
            arg_defs=(
                ("routed", torch.bfloat16),
                ("shared_in", torch.bfloat16),
                ("res_in", torch.bfloat16),
                ("post", torch.float32),
                ("comb", torch.float32),
                ("res_out", torch.bfloat16),
                ("m", int),
                ("stream", torch.cuda.Stream),
            ),
            template=_POST_SUM_TEMPLATE,
            compiler="hgcc",
        )
        _POST_SUM_CACHE[key] = runtime
    runtime(*args)
    return True


def try_cuda_pre_norm_quant(
    partials: torch.Tensor,
    squares: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    y: torch.Tensor,
    payload: torch.Tensor,
    scales: torch.Tensor,
    *,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    norm_eps: float,
    column_scales: bool,
    scale_ue8m0: bool,
    row_qout: torch.Tensor | None = None,
    row_qscale: torch.Tensor | None = None,
) -> bool:
    """Launch Split-CTA IEEE expf mHC pre-norm-quant on M890P decode; return False to fall back."""
    if not mhc_splitcta_enabled():
        return False
    if not residual.is_cuda or not _is_m890p_device(residual.device):
        return False
    rows = residual.numel() // 16384
    if not (0 < rows <= 512) or sinkhorn_iters <= 0:
        return False
    if partials.ndim != 3 or squares.ndim != 2:
        return False
    num_splits = int(partials.shape[0])
    if (
        num_splits <= 0
        or partials.shape != (num_splits, rows, 24)
        or squares.shape != (num_splits, rows)
        or scale.shape != (3,)
        or base.shape != (24,)
        or weight.shape != (4096,)
    ):
        return False
    all_tensors = (
        partials, squares, scale, base, residual, weight,
        post, comb, y, payload, scales,
    )
    if any(t.device != residual.device or not t.is_contiguous() for t in all_tensors):
        return False
    if (
        partials.dtype != torch.float32
        or squares.dtype != torch.float32
        or scale.dtype != torch.float32
        or base.dtype != torch.float32
        or residual.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or post.dtype != torch.float32
        or comb.dtype != torch.float32
        or y.dtype != torch.bfloat16
        or payload.dtype != torch.float8_e4m3fn
        or scales.dtype != torch.float32
    ):
        return False
    if (
        residual.data_ptr() % 8 != 0
        or weight.data_ptr() % 8 != 0
        or y.data_ptr() % 8 != 0
        or payload.data_ptr() % 4 != 0
    ):
        return False

    emit_row = row_qout is not None and row_qscale is not None
    if emit_row:
        if (
            row_qout.device != residual.device
            or row_qscale.device != residual.device
            or not row_qout.is_contiguous()
            or not row_qscale.is_contiguous()
            or row_qout.numel() != rows * 4096
            or row_qscale.numel() != rows
            or row_qout.dtype not in (torch.uint8, torch.float8_e4m3fn)
            or row_qscale.dtype != torch.float32
            or row_qout.data_ptr() % 4 != 0
        ):
            return False
        row_qout_u8 = row_qout.view(torch.uint8).view(rows, 4096)
        row_qscale_1d = row_qscale.view(rows)
    else:
        row_qout_u8 = payload.view(torch.uint8)
        row_qscale_1d = post

    key = (bool(column_scales), bool(scale_ue8m0), bool(emit_row))
    runtime = _PRE_NORM_QUANT_CACHE.get(key)
    stream = torch.cuda.current_stream(residual.device)
    args = (
        partials,
        squares,
        scale,
        base,
        residual,
        weight,
        post,
        comb,
        y,
        payload,
        scales,
        row_qout_u8,
        row_qscale_1d,
        rows,
        num_splits,
        int(sinkhorn_iters),
        float(rms_eps),
        float(hc_eps),
        float(norm_eps),
        stream,
    )
    if runtime is None:
        if torch.cuda.is_current_stream_capturing():
            return False
        from rtp_llm.models_py.kernels.ppu.jit.ppu_jit_compiler import compile_and_load

        runtime = compile_and_load(
            name="rtp_dsv4_hc_pre_norm_quant_splitcta_v3",
            keys={
                "COL_SCALES": "true" if key[0] else "false",
                "UE8M0": "true" if key[1] else "false",
                "EMIT_ROW_FP8": "true" if key[2] else "false",
            },
            includes=_CUH_INCLUDE,
            arg_defs=(
                ("partials", torch.float32),
                ("squares", torch.float32),
                ("mhc_scale", torch.float32),
                ("mhc_base", torch.float32),
                ("residual", torch.bfloat16),
                ("norm_w", torch.bfloat16),
                ("post_mix", torch.float32),
                ("comb_mix", torch.float32),
                ("layer_in", torch.bfloat16),
                ("qout", torch.float8_e4m3fn),
                ("qscale", torch.float32),
                ("row_qout", torch.uint8),
                ("row_qscale", torch.float32),
                ("m", int),
                ("num_splits", int),
                ("sinkhorn_iters", int),
                ("rms_eps", float),
                ("hc_eps", float),
                ("norm_eps", float),
                ("stream", torch.cuda.Stream),
            ),
            template=_PRE_NORM_QUANT_TEMPLATE,
            compiler="hgcc",
        )
        _PRE_NORM_QUANT_CACHE[key] = runtime
    runtime(*args)
    return True

_HC_HEAD_RMSNORM_TEMPLATE = """
constexpr bool APPLY_NORM = {APPLY_NORM};
const int grid = (m <= 39) ? m : ((m < 78) ? 39 : 78);
if (grid > 0) {
    ppu_mhc_cuda::fused_hc_head_rmsnorm_bf16<APPLY_NORM><<<grid, 256, 0, stream>>>(
        mixes_pad, sqr_sum, scale4, base4, x, norm_w, out,
        m, n_stride, rms_eps, hc_eps, norm_eps
    );
}
"""


def try_cuda_hc_head_rmsnorm(
    mixes_pad: torch.Tensor,
    sqr_sum: torch.Tensor,
    scale4: torch.Tensor,
    base4: torch.Tensor,
    x: torch.Tensor,
    norm_w: torch.Tensor | None,
    out: torch.Tensor,
    *,
    rms_eps: float,
    hc_eps: float,
    norm_eps: float,
    apply_norm: bool,
) -> bool:
    """Launch persistent 39-CU fused HC head reduce (+ optional final RMSNorm)."""
    if not x.is_cuda or not _is_m890p_device(x.device):
        return False
    rows = x.numel() // 16384
    if not (0 < rows <= 512):
        return False
    if (
        mixes_pad.ndim != 2
        or mixes_pad.shape[0] != rows
        or mixes_pad.shape[1] < 4
        or mixes_pad.dtype != torch.float32
        or not mixes_pad.is_contiguous()
        or sqr_sum.shape != (rows,)
        or sqr_sum.dtype != torch.float32
        or not sqr_sum.is_contiguous()
        or scale4.shape != (4,)
        or scale4.dtype != torch.float32
        or not scale4.is_contiguous()
        or base4.shape != (4,)
        or base4.dtype != torch.float32
        or not base4.is_contiguous()
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or out.dtype != torch.bfloat16
        or not out.is_contiguous()
        or x.data_ptr() % 16 != 0
        or out.data_ptr() % 16 != 0
    ):
        return False
    if apply_norm and (
        norm_w is None
        or norm_w.shape != (4096,)
        or norm_w.dtype != torch.bfloat16
        or not norm_w.is_contiguous()
        or norm_w.device != x.device
        or norm_w.data_ptr() % 16 != 0
    ):
        return False
    key = bool(apply_norm)
    runtime = _HC_HEAD_RMSNORM_CACHE.get(key)
    if runtime is None:
        if torch.cuda.is_current_stream_capturing():
            return False
        from rtp_llm.models_py.kernels.ppu.jit.ppu_jit_compiler import compile_and_load

        runtime = compile_and_load(
            name=f"rtp_dsv4_hc_head_rmsnorm_n{int(key)}_v1",
            keys={"APPLY_NORM": "true" if key else "false"},
            includes=_CUH_INCLUDE,
            arg_defs=(
                ("mixes_pad", torch.float32),
                ("sqr_sum", torch.float32),
                ("scale4", torch.float32),
                ("base4", torch.float32),
                ("x", torch.bfloat16),
                ("norm_w", torch.bfloat16),
                ("out", torch.bfloat16),
                ("m", int),
                ("n_stride", int),
                ("rms_eps", float),
                ("hc_eps", float),
                ("norm_eps", float),
                ("stream", torch.cuda.Stream),
            ),
            template=_HC_HEAD_RMSNORM_TEMPLATE,
            compiler="hgcc",
        )
        _HC_HEAD_RMSNORM_CACHE[key] = runtime
    stream = torch.cuda.current_stream(x.device)
    runtime(
        mixes_pad,
        sqr_sum,
        scale4,
        base4,
        x,
        norm_w if apply_norm else out,
        out,
        rows,
        int(mixes_pad.shape[1]),
        float(rms_eps),
        float(hc_eps),
        float(norm_eps),
        stream,
    )
    return True
