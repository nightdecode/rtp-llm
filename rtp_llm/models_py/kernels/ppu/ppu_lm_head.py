"""Decode BF16xBF16->FP32 lm_head via deep_gemm_route_a._C.bf16_gemm_nt on M890P.

Guarded against Prefill and ``deep_gemm_exact4`` (which cannot coexist with
``deep_gemm_route_a`` in the same process due to pybind11 type registration).
Returns ``None`` whenever ineligible or unavailable so C++ falls back cleanly
to ``cublas_gemm_bf16_bf16_fp32``.
"""

import os
import sys
from typing import Optional

import torch

_UNPROBED = object()
_ROUTE_A_BF16_GEMM_NT = _UNPROBED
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


def _is_exact4_active() -> bool:
    if "exact4" in os.environ.get("DSV4_PPU_DEEPGEMM_PACKAGE", "").lower():
        return True
    if "deep_gemm_exact4" in sys.modules:
        return True
    dg = sys.modules.get("deep_gemm")
    if dg is not None:
        for attr in ("__name__", "__file__", "__spec__"):
            if "exact4" in str(getattr(dg, attr, "")).lower():
                return True
    return False


def _load_route_a_bf16_gemm_nt():
    global _ROUTE_A_BF16_GEMM_NT
    if _ROUTE_A_BF16_GEMM_NT is not _UNPROBED:
        return _ROUTE_A_BF16_GEMM_NT
    if _is_exact4_active():
        return None
    try:
        from deep_gemm_route_a import _C as route_a

        fn = getattr(route_a, "bf16_gemm_nt", None)
        _ROUTE_A_BF16_GEMM_NT = fn if callable(fn) else None
    except Exception:
        _ROUTE_A_BF16_GEMM_NT = None
    return _ROUTE_A_BF16_GEMM_NT


def bf16_lm_head_route_a(
    hidden: torch.Tensor, weight: torch.Tensor
) -> Optional[torch.Tensor]:
    """Compute BF16 hidden [M, K] @ weight [N, K]^T -> FP32 [M, N] on M890P Decode."""
    if os.environ.get("DSV4_PPU_LM_HEAD_ROUTE_A", "1") == "0":
        return None
    if os.environ.get("ROLE_TYPE", "").upper() == "PREFILL":
        return None
    if _is_exact4_active():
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
    max_m = int(os.environ.get("DSV4_PPU_LM_HEAD_ROUTE_A_MAX_M", "512"))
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
    fn = _load_route_a_bf16_gemm_nt()
    if fn is None:
        return None
    x = hidden if hidden.is_contiguous() else hidden.contiguous()
    out = torch.empty((m, n), device=hidden.device, dtype=torch.float32)
    fn(x, weight, out)
    return out
