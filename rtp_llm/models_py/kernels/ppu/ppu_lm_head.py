"""Decode BF16xBF16->FP32 lm_head via deep_gemm.bf16_gemm_nt on M890P.

Returns ``None`` whenever ineligible or unavailable so C++ falls back cleanly
to ``cublas_gemm_bf16_bf16_fp32``.
"""

import os
from typing import Optional

import torch

_UNPROBED = object()
_BF16_GEMM_NT = _UNPROBED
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


def _load_bf16_gemm_nt():
    global _BF16_GEMM_NT
    if _BF16_GEMM_NT is not _UNPROBED:
        return _BF16_GEMM_NT
    try:
        import deep_gemm

        fn = getattr(deep_gemm, "bf16_gemm_nt", None)
        _BF16_GEMM_NT = fn if callable(fn) else None
    except Exception:
        _BF16_GEMM_NT = None
    return _BF16_GEMM_NT


def ppu_lm_head_enabled() -> bool:
    raw = os.environ.get("DSV4_PPU_LM_HEAD_DEEPGEMM")
    if raw is None:
        raw = os.environ.get("DSV4_PPU_LM_HEAD_ROUTE_A", "1")
    return raw != "0"


def ppu_lm_head_max_m() -> int:
    raw = os.environ.get("DSV4_PPU_LM_HEAD_DEEPGEMM_MAX_M")
    if not raw:
        raw = os.environ.get("DSV4_PPU_LM_HEAD_ROUTE_A_MAX_M", "512")
    try:
        parsed = int(raw)
        return parsed if parsed > 0 else 512
    except (TypeError, ValueError):
        return 512


def bf16_lm_head_route_a(
    hidden: torch.Tensor, weight: torch.Tensor
) -> Optional[torch.Tensor]:
    """Compute BF16 hidden [M, K] @ weight [N, K]^T -> FP32 [M, N] on M890P Decode."""
    if not ppu_lm_head_enabled():
        return None
    if os.environ.get("ROLE_TYPE", "").upper() == "PREFILL":
        return None
    if (
        not hidden.is_cuda
        or not weight.is_cuda
        or hidden.ndim != 2
        or weight.ndim != 2
        or hidden.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or hidden.device != weight.device
        or not weight.is_contiguous()
    ):
        return None
    m, k = int(hidden.shape[0]), int(hidden.shape[1])
    n, wk = int(weight.shape[0]), int(weight.shape[1])
    max_m = ppu_lm_head_max_m()
    if (
        m <= 0
        or m > max_m
        or k != wk
        or k < 64
        or k % 64 != 0
        or n < 64
        or n % 64 != 0
    ):
        return None
    if not _is_m890p_device(hidden.device):
        return None
    fn = _load_bf16_gemm_nt()
    if fn is None:
        return None
    x = hidden if hidden.is_contiguous() else hidden.contiguous()
    out = torch.empty((m, n), device=hidden.device, dtype=torch.float32)
    fn(x, weight, out)
    return out
