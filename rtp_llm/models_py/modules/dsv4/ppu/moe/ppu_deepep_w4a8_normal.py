"""Prefill EP MoE with normal-mode DeepEP dispatch and ordinary W4A8 grouped GEMM.

Numerics match the TP4 prefill W4A8 path (``PpuGroupedW4A8Strategy``): FP8
activations with 128-wide UE8M0 groups, checkpoint MXFP4 experts carried
exactly in the NVFP4 ABI, fused weighted SwiGLU between the two GEMMs.  Only
the token→expert transport changes: DeepEP normal dispatch replaces the local
all-experts layout, and the engine's TP slice/all-gather replaces the TP
all-reduce, so GEMM2 sees the full intermediate width (K=2048, not 512).
"""

from __future__ import annotations

import os

import torch

from rtp_llm.models_py.modules.dsv4.ppu.moe.ppu_grouped_fp4 import (
    _compact_fp8_routes_nopad,
    _prepare_mxfp4_as_nvfp4,
    _quantize_block128_ue8m0_fp8,
)
from rtp_llm.models_py.modules.dsv4.ppu.moe.ppu_legacy_deepep import (
    _DEEPEP_SUPPORTED_TOPK,
)


def prepare_routed_w4a8_weights(cfg, layer_weights, *, execution="fused"):
    """NVFP4-prepare EP-local MXFP4 checkpoint experts for the W4A8 GEMM ABI."""
    from rtp_llm.models_py.modules.dsv4.ppu.moe.ppu_deepep_fp4 import (
        take_raw_routed_mxfp4_weights,
    )

    import deep_gemm

    w13, s13, w2, s2 = take_raw_routed_mxfp4_weights(cfg, layer_weights)
    if execution == "dequantize":
        # dequantize mode decodes weights into the FP8 workspace before the
        # FP8 GEMM; the preprocess layout differs from the fused decoder.
        mode = deep_gemm.PreprocessMode.W4A8_NVFP4_FP8
        pw13, ps13, po13 = _prepare_mxfp4_as_nvfp4(w13, s13, deep_gemm, mode=mode)
        pw2, ps2, po2 = _prepare_mxfp4_as_nvfp4(w2, s2, deep_gemm, mode=mode)
    else:
        pw13, ps13, po13 = _prepare_mxfp4_as_nvfp4(w13, s13, deep_gemm)
        pw2, ps2, po2 = _prepare_mxfp4_as_nvfp4(w2, s2, deep_gemm)
    return pw13, ps13, po13, pw2, ps2, po2


_DEQUANT_WORKSPACES = {}


class PpuDeepEPW4A8NormalStrategy(torch.nn.Module):
    """Eager Prefill EP routed compute: DeepEP normal + W4A8 nopad grouped GEMM."""

    name = "ppu_deepep_w4a8_normal"
    # BF16 straight from DeepEP combine: the fused MoE epilogue loads and
    # accumulates in FP32 either way, so an FP32 round trip here would be a
    # pure copy ([slice, 4096] FP32 per layer) with identical arithmetic.
    output_dtype = torch.bfloat16

    def __init__(self, cfg, *, options=None):
        super().__init__()
        self.cfg = cfg
        self.fused_swiglu = True
        # A/B knobs for the W4A8 nopad GEMM (validated by
        # scripts/rtp_tests/bench_w4a8_nopad_tuning.py before enabling):
        #   DSV4_PPU_PREFILL_W4A8_GEMM_EXEC=fused|dequantize
        #   DSV4_PPU_PREFILL_W4A8_GEMM_CFG=bm,bn,bk,wm,wn,wk,st   (fused only)
        self._gemm_exec = os.environ.get("DSV4_PPU_PREFILL_W4A8_GEMM_EXEC", "fused")
        if self._gemm_exec not in ("fused", "dequantize"):
            raise ValueError("DSV4_PPU_PREFILL_W4A8_GEMM_EXEC must be fused or dequantize")
        self._gemm_cfg = None
        raw = os.environ.get("DSV4_PPU_PREFILL_W4A8_GEMM_CFG", "")
        if raw:
            parts = tuple(int(v) for v in raw.split(","))
            if len(parts) != 7:
                raise ValueError("DSV4_PPU_PREFILL_W4A8_GEMM_CFG must have 7 integers")
            sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
            self._gemm_cfg = (sms, *parts)
        if self._gemm_cfg is not None and self._gemm_exec != "fused":
            raise ValueError("tile configs apply to fused execution only")
        self._dequant_ws = {}
        self._fp8_dispatch = (
            os.environ.get("DSV4_PPU_PREFILL_EP_FP8_DISPATCH", "1") == "1"
        )
        # Layout of the local expert compute: "nopad" (compacted rows, the
        # ordinary deep_gemm W4A8 grouped GEMM) or "masked" (per-expert padded
        # slots, Route A's masked FP8 x MXFP4 GEMM — 1.9x faster at Prefill
        # shapes on M890P: 410/390 vs 238/181 TFLOPS for GEMM1/GEMM2).
        # "masked" quantizes activations per token (not block128), the same
        # W4A8 contract the decode deepep_w4a8 backend already serves.
        self._layout = os.environ.get("DSV4_PPU_PREFILL_EP_LAYOUT", "nopad")
        if self._layout not in ("nopad", "masked"):
            raise ValueError("DSV4_PPU_PREFILL_EP_LAYOUT must be nopad or masked")
        if self._layout == "masked":
            if os.environ.get("DSV4_PPU_DEEPGEMM_PACKAGE", "").strip() == "deep_gemm_exact4":
                raise RuntimeError(
                    "masked Prefill EP imports deep_gemm_route_a, which conflicts "
                    "with DSV4_PPU_DEEPGEMM_PACKAGE=deep_gemm_exact4; use layout=nopad"
                )
            from deep_gemm_route_a import _C as route_a

            if not all(
                hasattr(route_a, name)
                for name in ("m_grouped_gemm_fp8_fp4_bf16_nt_masked", "preprocess_weights_and_scales")
            ):
                raise RuntimeError("masked Prefill EP requires Route A's masked FP8 x MXFP4 GEMM")
            if self._gemm_cfg is not None or self._gemm_exec != "fused":
                raise ValueError("masked Prefill EP takes no nopad GEMM knobs")

    def setup_weights(self, layer_weights):
        if self._layout == "masked":
            from rtp_llm.models_py.modules.dsv4.ppu.moe.ppu_deepep_fp4 import (
                take_raw_routed_mxfp4_weights,
            )
            from deep_gemm_route_a import _C as route_a

            w13, s13, w2, s2 = take_raw_routed_mxfp4_weights(self.cfg, layer_weights)
            mode = route_a.PreprocessMode.W4A8_MXFP4_MMA
            self._w13_masked = route_a.preprocess_weights_and_scales(
                mode, False, w13, s13.view(torch.uint8)
            )
            self._w2_masked = route_a.preprocess_weights_and_scales(
                mode, False, w2, s2.view(torch.uint8)
            )
            return
        weights = prepare_routed_w4a8_weights(
            self.cfg, layer_weights, execution=self._gemm_exec
        )
        for name, value in zip(
            ("_ppu_w13", "_ppu_s13", "_ppu_outer13", "_ppu_w2", "_ppu_s2", "_ppu_outer2"),
            weights,
        ):
            self.register_buffer(name, value, persistent=False)

    @staticmethod
    def _pad_topk_for_deepep(indices, weights):
        n_act = indices.size(-1)
        if n_act in _DEEPEP_SUPPORTED_TOPK:
            return indices, weights
        pad_to = next((k for k in _DEEPEP_SUPPORTED_TOPK if k > n_act), None)
        if pad_to is None:
            raise RuntimeError(
                f"n_activated_experts={n_act} exceeds largest DeepEP-supported "
                f"topk ({max(_DEEPEP_SUPPORTED_TOPK)})"
            )
        n = indices.size(0)
        pad_idx = torch.full(
            (n, pad_to - n_act), -1, dtype=indices.dtype, device=indices.device
        )
        pad_w = torch.zeros(
            (n, pad_to - n_act), dtype=weights.dtype, device=weights.device
        )
        return torch.cat([indices, pad_idx], dim=-1), torch.cat(
            [weights, pad_w], dim=-1
        )

    def _compute_local(self, recv_x, recv_weights, recv_indices, num_recv_per_expert):
        """Per-expert W4A8 compute over the received (token, rank) rows."""
        from rtp_llm.models_py.kernels.ppu.moe.ppu_route_compact import (
            compact_routes_fused,
        )
        from rtp_llm.models_py.kernels.ppu.moe.ppu_route_gather import (
            route_gather_sum,
        )
        from rtp_llm.models_py.kernels.ppu.moe.ppu_shared_swiglu import (
            silu_mul_weighted_bf16,
        )

        cfg = self.cfg
        if isinstance(recv_x, tuple):
            # FP8 dispatch: rows arrive already quantized (block128 UE8M0 FP32
            # scales, exactly what the GEMM consumes) — no recv-side pass.
            payload, scale = recv_x
            m = payload.shape[0]
            dim = int(cfg.dim)
        else:
            m, dim = recv_x.shape
            payload = scale = None
        device = recv_indices.device
        if m == 0:
            return torch.zeros(0, dim, dtype=torch.bfloat16, device=device)
        e = int(cfg.n_local_experts)
        inter = int(cfg.moe_inter_dim)

        # DeepEP pads the route slots (topk 6 -> 8) with -1 in the TRAILING
        # columns; slice them off up front (no valid routes by construction).
        # The valid routes compact tightly (invalid sort to the tail and are
        # sliced away using the dispatch's host-side per-expert counts), so the
        # SwiGLU/quant/GEMM chain runs on valid rows only — the sparse gather
        # (ppu_route_gather) has no dense tokens*topk contract.
        n_act = int(cfg.n_activated_experts)
        recv_indices = recv_indices[:, :n_act].contiguous()
        recv_weights = recv_weights[:, :n_act].contiguous()
        if payload is None:
            payload, scale = _quantize_block128_ue8m0_fp8(recv_x.contiguous())
        else:
            payload, scale = payload.contiguous(), scale.contiguous()
        total_valid = sum(int(c) for c in num_recv_per_expert)
        if total_valid == 0:
            return torch.zeros(m, dim, dtype=torch.bfloat16, device=device)
        # The argsort chain beats a fused counting-scatter on this hardware
        # (2184 vs 5469 us at the production shape): its gathers run grid-wide
        # while the fused kernel serializes row copies per token program.
        # Keep the chain by default; the fused variant stays behind the switch.
        if os.environ.get("DSV4_PPU_PREFILL_EP_FUSED_COMPACT", "0") == "1":
            counts_device = torch.tensor(
                [int(c) for c in num_recv_per_expert], dtype=torch.int32, device=device
            )
            (
                compact_payload,
                compact_scale,
                expert_ids,
                output_index,
                counts,
                compact_weights,
            ) = compact_routes_fused(
                payload, scale, recv_indices, recv_weights, e, counts_device, total_valid
            )
        else:
            (
                compact_payload,
                compact_scale,
                expert_ids,
                output_index,
                counts,
                permutation,
            ) = _compact_fp8_routes_nopad(payload, scale, recv_indices, e)
            # Valid rows are the prefix (invalid sort last); slice with the
            # dispatch's host-side counts (no extra device sync).
            if total_valid > compact_payload.shape[0]:
                raise RuntimeError("DeepEP receive counts exceed the compacted layout")
            if os.environ.get("DSV4_PPU_PREFILL_EP_DEBUG") == "1":
                if total_valid != int(counts.sum().item()):
                    raise RuntimeError("DeepEP receive counts disagree with route compaction")
            compact_payload = compact_payload[:total_valid]
            compact_scale = compact_scale[:total_valid]
            expert_ids = expert_ids[:total_valid]
            permutation = permutation[:total_valid]
            compact_weights = recv_weights.reshape(-1).index_select(0, permutation).float()

        gate_up = torch.empty((total_valid, 2 * inter), dtype=torch.bfloat16, device=device)
        self._run_gemm(
            (compact_payload, compact_scale),
            (self._ppu_w13, self._ppu_s13),
            self._ppu_outer13,
            gate_up,
            expert_ids,
            counts,
        )
        compact_weights = compact_weights.float()
        limit = float(cfg.swiglu_limit)
        hidden = silu_mul_weighted_bf16(
            gate_up, compact_weights.contiguous(), limit if limit > 0 else 0.0
        )
        hidden_payload, hidden_scale = _quantize_block128_ue8m0_fp8(hidden)
        down = torch.empty((total_valid, dim), dtype=torch.bfloat16, device=device)
        self._run_gemm(
            (hidden_payload, hidden_scale),
            (self._ppu_w2, self._ppu_s2),
            self._ppu_outer2,
            down,
            expert_ids,
            counts,
        )
        # Route weights were applied before GEMM2 (same contract as the TP4
        # W4A8 path), so the gather only sums each token's valid local routes.
        return route_gather_sum(down, output_index)

    def _run_gemm(self, lhs, rhs, outer, out, expert_ids, counts):
        import deep_gemm

        kwargs = dict(
            lhs_scale_group_size=128,
            rhs_scales=outer,
            rhs_scale_block_size=128,
            execution=self._gemm_exec,
        )
        if self._gemm_cfg is not None:
            kwargs["configs"] = self._gemm_cfg
        if self._gemm_exec == "dequantize":
            # [E, N, K] E4M3 decode target, shared across layers (eager prefill
            # runs MoE layers serially on one stream) and refreshed per call.
            shape = (int(rhs[0].shape[0]), int(out.shape[1]), int(lhs[0].shape[1]))
            key = (out.device, *shape)
            ws = _DEQUANT_WORKSPACES.get(key)
            if ws is None:
                ws = torch.empty(shape, dtype=torch.float8_e4m3fn, device=out.device)
                _DEQUANT_WORKSPACES[key] = ws
            kwargs["fp8_workspace"] = ws
        deep_gemm.m_grouped_gemm_fp8_nvfp4_bf16_nt_nopad(
            lhs, rhs, out, expert_ids, counts, **kwargs
        )

    def _compute_local_masked(self, recv_x, recv_weights, recv_indices, num_recv_per_expert):
        """Masked-layout W4A8 compute: BF16 scatter to per-expert slots, per-token
        FP8 quantization, Route A masked GEMMs, weighted gather (legacy FP4 order)."""
        from rtp_llm.models_py.kernels.ppu.moe.ppu_w4a8_masked import (
            quant_masked_token_fp8,
            w4a8_experts_masked,
        )
        from rtp_llm.models_py.triton_kernels.moe.ep_kernels import (
            ep_gather,
            ep_scatter_v2,
            recompute_topk_ids_sum_expert_count,
        )

        cfg = self.cfg
        m, dim = recv_x.shape
        if m == 0:
            return torch.zeros(0, dim, dtype=torch.bfloat16, device=recv_x.device)
        e = int(cfg.n_local_experts)
        inter = int(cfg.moe_inter_dim)

        local_idx = recv_indices.to(torch.int64).contiguous()
        adjusted_idx, actual_counts = recompute_topk_ids_sum_expert_count(
            local_idx, current_expert_start_id=0, num_local_experts=e
        )
        # Fixed-shape buckets for the masked GEMM's cached launch plans: round
        # the busiest expert up to 1024-row buckets (never truncating), so the
        # plan cache sees a bounded set of shapes across chunks and layers.
        max_count = max(int(c) for c in num_recv_per_expert)
        capacity = max(1024, ((max_count + 1023) // 1024) * 1024)
        total = e * capacity
        safe_counts = actual_counts.clamp(max=capacity).to(torch.int32).contiguous()
        expert_start = torch.empty(e, dtype=torch.int32, device=recv_x.device)
        output_index = torch.full_like(adjusted_idx, -1)
        scatter_x = torch.empty((total, dim), dtype=torch.bfloat16, device=recv_x.device)
        # ep_scatter is dtype-generic; dummy scales satisfy its fixed layout
        # (the real per-token scales come out of quant_masked_token_fp8).
        dummy_in_scale = torch.zeros((m, dim // 128), dtype=torch.float32, device=recv_x.device)
        dummy_out_scale = torch.zeros((e, capacity, dim // 128), dtype=torch.float32, device=recv_x.device)
        ep_scatter_v2(
            recv_x.contiguous(),
            dummy_in_scale,
            adjusted_idx,
            capacity,
            expert_start,
            scatter_x,
            dummy_out_scale,
            output_index,
            scale_ue8m0=False,
        )
        payload, scales = quant_masked_token_fp8(scatter_x.view(e, capacity, dim), safe_counts)
        down = w4a8_experts_masked(
            (payload, scales),
            self._w13_masked,
            self._w2_masked,
            safe_counts,
            inter=inter,
            expected_m=capacity,
            swiglu_limit=float(cfg.swiglu_limit) if float(cfg.swiglu_limit) > 0 else None,
        )
        gathered = torch.empty((m, dim), dtype=torch.bfloat16, device=recv_x.device)
        ep_gather(
            down.view(total, dim),
            adjusted_idx,
            recv_weights.contiguous(),
            output_index,
            gathered,
        )
        return gathered

    def forward(self, x, weights, indices, *, active_token_mask=None):
        """DeepEP normal dispatch → local W4A8 experts → DeepEP combine."""
        from rtp_llm.models_py.distributed.deepep_wrapper import (
            DeepEPMode,
            DeepEPWrapper,
        )

        wrapper = DeepEPWrapper._instance
        if wrapper is None:
            raise RuntimeError(
                "DeepEPWrapper not initialised; ep_size>1 requires "
                "init_deepep_wrapper() at engine startup (enable via "
                "--use_deepep_moe 1)."
            )
        if wrapper.mode != DeepEPMode.NORMAL:
            raise RuntimeError(
                "PPU Prefill W4A8 EP requires normal-mode dispatch; "
                f"got {wrapper.mode}"
            )
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("PPU Prefill DeepEP requires eager execution")
        buf = wrapper.buffer
        cfg = self.cfg

        if active_token_mask is not None:
            mask = active_token_mask.unsqueeze(-1)
            indices = torch.where(mask, indices, -1)
            weights = torch.where(mask, weights, 0)
        indices_p, weights_p = self._pad_topk_for_deepep(indices, weights)

        # FP8 dispatch (nopad layout default): quantize this rank's token slice
        # once with the block128 UE8M0 kernel, then transport (payload, scale) —
        # halves the dispatch bytes and removes the recv-side quantization pass.
        # Bitwise identical to quantizing after dispatch (the quantizer is
        # row-local). The masked layout quantizes per token after the BF16
        # scatter instead, so it always dispatches BF16.
        # DSV4_PPU_PREFILL_EP_FP8_DISPATCH=0 reverts to BF16 dispatch.
        dispatch_x = x
        if self._fp8_dispatch and self._layout == "nopad":
            dispatch_x = _quantize_block128_ue8m0_fp8(x.contiguous())

        (
            num_tokens_per_rank,
            num_tokens_per_rdma_rank,
            num_tokens_per_expert,
            is_token_in_rank,
            _,
        ) = buf.get_dispatch_layout(indices_p, cfg.n_routed_experts)

        (
            recv_x,
            recv_topk_idx,
            recv_topk_weights,
            num_recv_tokens_per_expert,
            handle,
            _,
        ) = buf.dispatch(
            dispatch_x,
            None,
            num_tokens_per_rank,
            num_tokens_per_rdma_rank,
            is_token_in_rank,
            num_tokens_per_expert,
            indices_p,
            weights_p,
            expert_alignment=1,
            num_worst_tokens=0,
        )

        # ACCL-EP dispatch returns recv_topk_idx in the LOCAL expert index
        # space [0, n_local_experts) with -1 padding, which the nopad
        # compaction consumes directly.
        if self._layout == "masked":
            y_local = self._compute_local_masked(
                recv_x, recv_topk_weights, recv_topk_idx, num_recv_tokens_per_expert
            )
        else:
            y_local = self._compute_local(
                recv_x, recv_topk_weights, recv_topk_idx, num_recv_tokens_per_expert
            )

        y_combined, _, _ = buf.combine(y_local, handle)
        return y_combined


__all__ = ["PpuDeepEPW4A8NormalStrategy", "prepare_routed_w4a8_weights"]
