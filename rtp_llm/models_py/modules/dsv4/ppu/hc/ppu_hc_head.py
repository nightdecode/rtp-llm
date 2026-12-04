"""PPU HC head with an instance-owned chunk policy and FP32 reference math."""

import torch
import torch.nn.functional as F

from rtp_llm.models_py.modules.dsv4.hc.base import HCHeadBase


class PpuHCHead(HCHeadBase):
    def __init__(self, *args, options, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        try:
            self._chunk_tokens = max(int(options.get("DSV4_HC_FALLBACK_CHUNK_TOKENS", "16384")), 1)
        except (TypeError, ValueError):
            self._chunk_tokens = 16384

    def _head_impl(self, x: torch.Tensor) -> torch.Tensor:
        shape, dtype = x.size(), x.dtype
        # ``x_flat.float()`` materialises a full fp32 copy ``[T, hc*dim]`` —
        # ~17 GiB at 274K tokens × hc=4 × dim=4096.  Chunk along T so the fp32
        # intermediate stays per-chunk-bounded and we never ride above the
        # KV-cache headroom.
        T = shape[0] if x.dim() == 3 else int(torch.tensor(shape[:-2]).prod().item())
        chunk = self._chunk_tokens

        def _head_chunk(_x):
            _x_flat = _x.flatten(-2).float()
            _rsqrt = torch.rsqrt(
                _x_flat.square().mean(-1, keepdim=True) + self.norm_eps
            )
            _mixes = F.linear(_x_flat, self.fn) * _rsqrt
            _pre = torch.sigmoid(_mixes * self.scale + self.base) + self.hc_eps
            return torch.sum(_pre.unsqueeze(-1) * _x_flat.view(_x.shape), dim=-2)

        if x.dim() == 3 and T > chunk:
            y = torch.empty((T, shape[-1]), dtype=torch.float32, device=x.device)
            for s in range(0, T, chunk):
                e = min(s + chunk, T)
                y[s:e] = _head_chunk(x[s:e])
            y = y.view(*shape[:-2], shape[-1])
        else:
            y = _head_chunk(x)
        return y.to(dtype)


class PpuDecodeHCHead(PpuHCHead):
    def __init__(self, *args, options=None, **kwargs):
        super().__init__(*args, options={} if options is None else options, **kwargs)
        self._tf32_fn_pad8 = None
        self._tf32_scale4 = None
        self._tf32_base4 = None
        self._tf32_gemm_fn = None
        self._tf32_checked = False

    def _ensure_tf32_head_resources(self, device: torch.device) -> bool:
        import os

        if os.environ.get("DSV4_PPU_DECODE_HC_HEAD_TF32", "1").strip().lower() in (
            "0",
            "false",
            "off",
        ):
            return False
        if not self._tf32_checked:
            self._tf32_checked = True
            try:
                import deep_gemm

                fn = (
                    getattr(deep_gemm, "tf32_hc_prenorm_gemm", None)
                    if getattr(deep_gemm, "_C", None) is not None
                    else None
                )
                self._tf32_gemm_fn = fn if callable(fn) else None
            except ImportError:
                self._tf32_gemm_fn = None
        if self._tf32_gemm_fn is None:
            return False
        if (
            self._tf32_fn_pad8 is not None
            and self._tf32_fn_pad8.device == device
            and self._tf32_scale4 is not None
            and self._tf32_base4 is not None
        ):
            return True
        if torch.cuda.is_current_stream_capturing():
            return False
        if tuple(self.fn.shape) != (4, 16384):
            return False
        fn_pad = torch.zeros((8, 16384), dtype=torch.float32, device=device)
        fn_pad[:4].copy_(self.fn.to(device=device, dtype=torch.float32))
        scale_f = self.scale.to(device=device, dtype=torch.float32).reshape(-1)
        if scale_f.numel() == 1:
            scale4 = scale_f.expand(4).contiguous()
        elif scale_f.numel() == 4:
            scale4 = scale_f.contiguous()
        else:
            return False
        base_f = self.base.to(device=device, dtype=torch.float32).reshape(-1)
        if base_f.numel() == 1:
            base4 = base_f.expand(4).contiguous()
        elif base_f.numel() == 4:
            base4 = base_f.contiguous()
        else:
            return False
        self._tf32_fn_pad8 = fn_pad
        self._tf32_scale4 = scale4
        self._tf32_base4 = base4
        return True

    def _can_use_decode_fast(self, x: torch.Tensor) -> bool:
        return (
            x.is_cuda
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
            and x.ndim in (3, 4)
            and x.shape[-2:] == (4, 4096)
            and 0 < x.numel() // 16384 <= 512
            and getattr(self, "tp_size", 1) == 1
        )

    def _run_tf32_fused(self, x: torch.Tensor, norm_w=None, norm_eps: float = 0.0):
        if not self._ensure_tf32_head_resources(x.device):
            return None
        from rtp_llm.models_py.kernels.ppu.hc.ppu_hc_cuda import (
            try_cuda_hc_head_rmsnorm,
        )

        leading = x.shape[:-2]
        rows = x.numel() // 16384
        x_flat = x.view(rows, 16384)
        mixes_pad = torch.empty((rows, 8), dtype=torch.float32, device=x.device)
        sqr_sum = torch.empty((rows,), dtype=torch.float32, device=x.device)
        self._tf32_gemm_fn(x_flat, self._tf32_fn_pad8, mixes_pad, sqr_sum)
        out = torch.empty((rows, 4096), dtype=torch.bfloat16, device=x.device)
        ok = try_cuda_hc_head_rmsnorm(
            mixes_pad,
            sqr_sum,
            self._tf32_scale4,
            self._tf32_base4,
            x.view(rows, 4, 4096),
            norm_w,
            out,
            rms_eps=self.norm_eps,
            hc_eps=self.hc_eps,
            norm_eps=norm_eps,
            apply_norm=(norm_w is not None),
        )
        if not ok:
            return None
        return out.view(*leading, 4096)

    def head_norm(self, x: torch.Tensor, norm) -> torch.Tensor | None:
        """Fused TF32 HCHead + Final RMSNorm (2 kernels vs 13); None on fallback."""
        if not self._can_use_decode_fast(x) or norm is None:
            return None
        weight = getattr(norm, "weight", None)
        eps = getattr(norm, "variance_epsilon", None)
        if weight is None or eps is None:
            return None
        w_data = weight.data if hasattr(weight, "data") else weight
        return self._run_tf32_fused(x, norm_w=w_data, norm_eps=float(eps))

    def _head_impl(self, x):
        if not self._can_use_decode_fast(x):
            return super()._head_impl(x)
        fused = self._run_tf32_fused(x, norm_w=None, norm_eps=0.0)
        if fused is not None:
            return fused
        from rtp_llm.models_py.kernels.ppu.hc.ppu_hc_head_sum import hc_head_sum

        mixes = F.linear(x.flatten(-2).float(), self.fn.float())
        mixes *= torch.rsqrt(x.flatten(-2).float().square().mean(-1, keepdim=True) + self.norm_eps)
        pre = torch.sigmoid(mixes * self.scale + self.base)
        return hc_head_sum(x, pre, self.hc_eps)
