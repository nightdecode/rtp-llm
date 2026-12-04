"""PPU routing arithmetic over the shared gate's weight and payload contract."""

import os
from functools import partial
from rtp_llm.utils.model_weight import W
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.gate import (
    Gate as BaseGate, _GATE_FUSED_OK, _select_routes_with_nonfinite_fallback,
    fused_sqrtsoftplus_gate, fused_sqrtsoftplus_hash_gate,
)


def _use_fused_gate(score_func: str, x_size_0: int, topk: int, *, enabled=None) -> bool:
    """Gate for the fused router-gate kernel.

    Defaults to ON (2026-05-04): the kernel is bit-equivalent to the eager
    FP32 epilogue in microbench (max abs diff 4.5e-8 at rel ~2e-7, top-k
    strict-equal 100% across 5 random seeds).  ULP-scale fp32 reduction-order
    drift in ``weights / weights.sum()`` can flip greedy decode on tied or
    near-tied logits across many layers, so model smoke goldens may need to be
    re-captured. The broader value is collapsing 7-10
    elementwise + topk launches per layer into one kernel, which compounds
    nicely with launch-overhead-bound regimes (small prefill, decode).

    Set ``MOE_GATE_FUSED=0`` to revert to the eager epilogue for debugging.
    """
    if enabled is None:
        enabled = os.environ.get("MOE_GATE_FUSED", "1") != "0"
    if not enabled:
        return False
    if score_func != "sqrtsoftplus":
        return False
    if x_size_0 == 0 or not 1 <= topk <= 32:
        return False
    if not _GATE_FUSED_OK or fused_sqrtsoftplus_gate is None:
        raise RuntimeError("The fused MoE gate is enabled by default but unavailable")
    return True


class Gate(BaseGate):
    def __init__(self, *args, linear=None, fp32_gemm=None, fused_gate=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._bf16_fp32_linear = F.linear if linear is None else linear
        self._fp32_gemm = fp32_gemm
        self._fused_gate = fused_gate

    def _fp32_gemm_enabled(self) -> bool:
        return (
            os.environ.get("MOE_GATE_FP32", "0") == "1"
            if self._fp32_gemm is None else self._fp32_gemm
        )

    def can_prepare_gate_payload(
        self,
        x: torch.Tensor,
        input_ids: Optional[torch.Tensor] = None,
    ) -> bool:
        """Return whether this call can use the fused route-and-pack path."""

        if (
            x.size(0) == 0
            or self._fp32_gemm_enabled()
            or not _use_fused_gate(
                self.score_func, x.size(0), self.topk, enabled=self._fused_gate
            )
        ):
            return False
        if self.hash and input_ids is None:
            raise ValueError("hash-routed MoE requires input_ids")
        return True

    def forward(
        self,
        x: torch.Tensor,
        input_ids: Optional[torch.Tensor] = None,
        *,
        include_route_scale: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: [N, dim] flat.  Empty-batch safe — some paths (DP rank with
        # zero local tokens; F.softplus on certain degenerate shapes)
        # blow up with "unknown parameter type" on empty ``scores``, so
        # short-circuit with correctly-shaped empty outputs.
        if x.size(0) == 0:
            return (
                torch.zeros((0, self.topk), dtype=torch.float32, device=x.device),
                torch.zeros((0, self.topk), dtype=torch.long, device=x.device),
            )
        effective_route_scale = float(self.route_scale) if include_route_scale else 1.0
        if self._fp32_gemm_enabled():
            scores = F.linear(x.float(), self.weight.float())
        else:
            x_bf16 = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
            scores = self._bf16_fp32_linear(x_bf16, self._weight_bf16())
            if (
                self.hash
                and self.fuse_hash_gate
                and _use_fused_gate(
                    self.score_func, x.size(0), self.topk, enabled=self._fused_gate
                )
            ):
                assert input_ids is not None
                return fused_sqrtsoftplus_hash_gate(
                    scores.contiguous(),
                    input_ids.reshape(-1).contiguous(),
                    self.tid2eid.contiguous(),
                    route_scale=effective_route_scale,
                    norm_eps=1e-12,
                )
            scores = scores.float()
        if (
            not self.hash
            and self.bias is not None
            and _use_fused_gate(
                self.score_func, x.size(0), self.topk, enabled=self._fused_gate
            )
        ):
            return fused_sqrtsoftplus_gate(
                scores.contiguous(),
                self.bias.contiguous(),
                topk=self.topk,
                route_scale=effective_route_scale,
                norm_eps=1e-12,
            )

        if self.score_func == "softmax":
            scores = scores.softmax(dim=-1)
        elif self.score_func == "sigmoid":
            scores = scores.sigmoid()
        else:  # "sqrtsoftplus"
            scores = F.softplus(scores).sqrt()

        original_scores = scores
        if self.bias is not None:
            scores = scores + self.bias

        if self.hash:
            assert input_ids is not None
            indices = self.tid2eid[input_ids].long()  # [N, topk]
        else:
            indices = None

        return _select_routes_with_nonfinite_fallback(
            original_scores,
            scores,
            self.topk,
            effective_route_scale,
            self.score_func != "softmax",
            indices,
        )


class PpuGate(Gate):
    def __init__(self, *args, layer_weights, platform_provider, **kwargs):
        if platform_provider is None:
            raise ValueError("PPU Gate requires an instance-owned operator adapter")
        keys = {
            W.v4_router_w: W.moe_gate,
            W.v4_router_bias: W.moe_gate_bias,
            W.v4_router_tid2eid: W.moe_gate_tid2eid,
        }
        weights = {
            dst: layer_weights[src] for src, dst in keys.items() if src in layer_weights
        }
        options = platform_provider.execution_options
        super().__init__(
            *args,
            layer_weights=weights,
            linear=partial(platform_provider.run_bf16_fp32_linear, F.linear),
            fp32_gemm=options.get("DSV4_GATE_FP32", "0") == "1",
            fused_gate=options.get("DSV4_GATE_FUSED", "1") != "0",
            **kwargs,
        )
        self._fuse_padding = getattr(platform_provider, "_decode_fusions", False)
        self._eplb_ep_rank = 0
        self._eplb_to_physical_map = None
        self._eplb_logical_count = None
        self._mega_gate_fn = None
        if (
            self._fuse_padding
            and getattr(platform_provider, "_moe_backend", None) == "gc_moe_w4a8"
            and options.get("DSV4_PPU_MEGA_GATE", "1") != "0"
        ):
            try:
                import deep_gemm

                fn = getattr(deep_gemm, "bf16_mega_gate", None)
                if callable(fn):
                    self._mega_gate_fn = fn
            except ImportError:
                pass

    def bind_eplb(self, *, ep_rank: int, to_physical_map: torch.Tensor, logical_count: torch.Tensor):
        self._eplb_ep_rank = int(ep_rank)
        self._eplb_to_physical_map = to_physical_map
        self._eplb_logical_count = logical_count

    def _map_eplb_indices_eager(self, indices: torch.Tensor) -> torch.Tensor:
        if self._eplb_to_physical_map is None or indices.numel() == 0:
            return indices
        valid = indices >= 0
        safe_idx = torch.where(valid, indices, torch.zeros_like(indices))
        cnt = self._eplb_logical_count[safe_idx].to(torch.int64).clamp_min(1)
        rows = torch.arange(indices.shape[0], device=indices.device, dtype=torch.int64).unsqueeze(1)
        tok_hash = (int(self._eplb_ep_rank) + rows * 23333) & 0x7FFFFFFF
        dup_idx = tok_hash % cnt
        phy = self._eplb_to_physical_map[safe_idx, dup_idx].to(indices.dtype)
        return torch.where(valid, phy, indices)

    def forward(self, x, input_ids=None, *, include_route_scale=True):
        result = self._fused_forward(x, input_ids, include_route_scale, None)
        if result is not None:
            return result
        weights, indices = super().forward(x, input_ids, include_route_scale=include_route_scale)
        return weights, self._map_eplb_indices_eager(indices)

    def forward_with_mask(self, x, input_ids, active_token_mask, *, out=None):
        """Return the mask still required by the expert dispatch implementation."""
        result = self._fused_forward(x, input_ids, True, active_token_mask, out=out)
        if result is not None:
            return *result, None
        weights, indices = super().forward(x, input_ids)
        return weights, self._map_eplb_indices_eager(indices), active_token_mask

    def _fused_forward(self, x, input_ids, include_route_scale, active_token_mask, *, out=None):
        if (
            self._fuse_padding
            and not (self.hash and self.fuse_hash_gate)
            and not self._fp32_gemm
            and self._fused_gate
            and self.score_func == "sqrtsoftplus"
            and (self.hash or self.bias is not None)
            and 1 <= self.topk <= 16
            and x.is_cuda
            and x.shape[0]
        ):
            from rtp_llm.models_py.kernels.ppu.moe.ppu_gate_padding import gate_with_padding

            x_bf16 = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
            scale = float(self.route_scale) if include_route_scale else 1.0
            if (
                not self.hash
                and self._mega_gate_fn is not None
                and x_bf16.ndim == 2
                and x_bf16.shape[1] % 256 == 0
                and self.weight.shape[0] <= 512
                and self.weight.shape[0] % 8 == 0
                and (
                    active_token_mask is None
                    or (
                        active_token_mask.is_cuda
                        and active_token_mask.dtype == torch.bool
                        and active_token_mask.shape == (x_bf16.shape[0],)
                    )
                )
            ):
                x_contig = x_bf16 if x_bf16.is_contiguous() else x_bf16.contiguous()
                w_bf16 = self._weight_bf16()
                if not w_bf16.is_contiguous():
                    w_bf16 = w_bf16.contiguous()
                bias_f32 = (
                    self.bias
                    if self.bias.dtype == torch.float32 and self.bias.is_contiguous()
                    else self.bias.float().contiguous()
                )
                mask_arg = (
                    None
                    if active_token_mask is None
                    else (
                        active_token_mask
                        if active_token_mask.is_contiguous()
                        else active_token_mask.contiguous()
                    )
                )
                out_arg = None
                if out is not None:
                    out_i, out_w = out
                    if (
                        out_i.shape == (x_contig.shape[0], self.topk)
                        and out_w.shape == (x_contig.shape[0], self.topk)
                        and out_i.dtype == torch.int64
                        and out_w.dtype == torch.float32
                        and out_i.device == x_contig.device
                        and out_w.device == x_contig.device
                        and out_i.is_contiguous()
                        and out_w.is_contiguous()
                    ):
                        out_arg = (out_i, out_w)
                mega_kwargs = {
                    "mask": mask_arg,
                    "bias": bias_f32,
                    "out": out_arg,
                }
                if self._eplb_to_physical_map is not None:
                    mega_kwargs["to_physical_map"] = self._eplb_to_physical_map
                    mega_kwargs["logical_count"] = self._eplb_logical_count
                topk_idx, topk_weights = self._mega_gate_fn(
                    x_contig,
                    w_bf16,
                    self.topk,
                    False,
                    0,
                    scale,
                    self._eplb_ep_rank,
                    "sqrtsoftplus",
                    **mega_kwargs,
                )
                return topk_weights, topk_idx

            scores = self._bf16_fp32_linear(x_bf16, self._weight_bf16()).float()
            if self.hash:
                from rtp_llm.models_py.kernels.ppu.moe.ppu_hash_gate import (
                    hash_gate_with_padding,
                    is_supported,
                )

                if is_supported(scores, input_ids, self.tid2eid):
                    return hash_gate_with_padding(
                        scores,
                        input_ids,
                        self.tid2eid,
                        scale,
                        active_token_mask=active_token_mask,
                        out=out,
                        to_physical_map=self._eplb_to_physical_map,
                        logical_count=self._eplb_logical_count,
                        ep_rank=self._eplb_ep_rank,
                    )
                return None
            weights, indices = gate_with_padding(
                scores.contiguous(),
                self.bias.contiguous(),
                self.topk,
                scale,
                active_token_mask=active_token_mask,
            )
            return weights, self._map_eplb_indices_eager(indices)
        return None
