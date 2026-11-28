"""JIT CUDA launchers for M890P decode mHC pre-norm-quant and uint4 post-sum."""

import os
from pathlib import Path

import torch

_CUH_INCLUDE = ('"' + str(Path(__file__).with_name("ppu_mhc_cuda.cuh")) + '"',)
_POST_SUM_CACHE = {}
_PRE_NORM_QUANT_CACHE = {}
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
ppu_mhc_cuda::splitcta_pre_norm_quant_ieee<8, COL_SCALES, UE8M0, true><<<2 * m, 256, 0, stream>>>(
    partials, squares, mhc_scale, mhc_base, residual, norm_w,
    post_mix, comb_mix, layer_in, reinterpret_cast<uint8_t*>(qout), qscale,
    m, num_splits, sinkhorn_iters, rms_eps, hc_eps, norm_eps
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
        from deep_gemm.jit_kernels.tuner import jit_tuner

        runtime = jit_tuner.compile_and_tune(
            name="rtp_dsv4_hc_post_sum_uint4_v1",
            keys={"FUSE_SUM": "true" if key else "false"},
            space=(),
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
            args=args,
            jit_include_dir="actlize_v1.0.0",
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

    key = (bool(column_scales), bool(scale_ue8m0))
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
        from deep_gemm.jit_kernels.tuner import jit_tuner

        runtime = jit_tuner.compile_and_tune(
            name="rtp_dsv4_hc_pre_norm_quant_splitcta_v1",
            keys={
                "COL_SCALES": "true" if key[0] else "false",
                "UE8M0": "true" if key[1] else "false",
            },
            space=(),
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
                ("m", int),
                ("num_splits", int),
                ("sinkhorn_iters", int),
                ("rms_eps", float),
                ("hc_eps", float),
                ("norm_eps", float),
                ("stream", torch.cuda.Stream),
            ),
            template=_PRE_NORM_QUANT_TEMPLATE,
            args=args,
            jit_include_dir="actlize_v1.0.0",
        )
        _PRE_NORM_QUANT_CACHE[key] = runtime
    runtime(*args)
    return True
