import os
"""PPU EP MoE composition with instance-owned shared-expert scheduling.

The engine owns DeepEP communication. This module binds the selected PPU
routed implementation and preserves BF16 routed/shared outputs through the
FP32 add epilogue. It does not participate in CUDA's FP8/FP4 strategy registry.

At TP>1 the hidden tokens entering MoE are replicated across the TP group.
Each rank dispatches only its contiguous token slice and all-gathers the
combined result, so every (token, expert) pair is computed exactly once and
the shared expert runs on one slice instead of every rank.
"""

from contextlib import nullcontext

import torch
import torch.distributed as dist
from rtp_llm.models_py.modules.dsv4.ppu.chunk_env import chunked_moe_enabled
from rtp_llm.models_py.modules.dsv4.ppu.moe.gate import PpuGate
from rtp_llm.models_py.modules.dsv4.ppu.moe.ppu_moe_config import PpuMoeConfig
from rtp_llm.models_py.triton_kernels.moe.shared_expert import (
    fused_moe_epilogue as combine_routed_and_shared,
)
from rtp_llm.utils.model_weight import W
from torch import nn


def _gather_tp_slices(out: torch.Tensor, original_tokens: int, tp_size: int):
    """All-gather per-rank token slices back into the replicated layout."""

    from rtp_llm.models_py.distributed.collective_torch import Group, all_gather

    tp_tokens = (original_tokens + tp_size - 1) // tp_size
    if out.size(0) < tp_tokens:
        padding = torch.zeros(
            (tp_tokens - out.size(0), out.size(1)),
            dtype=out.dtype,
            device=out.device,
        )
        out = torch.cat((out, padding), dim=0)
    gathered = all_gather(out, group=Group.TP)
    return gathered.reshape(tp_size * tp_tokens, out.size(1))[:original_tokens]


def _slice_tokens_for_tp(flat, ids, positions, active_token_mask, tp_size, tp_rank):
    """Narrow the replicated token batch to this rank's dispatch slice."""

    original_tokens = flat.size(0)
    tp_tokens = (original_tokens + tp_size - 1) // tp_size
    slice_begin = min(tp_tokens * tp_rank, original_tokens)
    slice_size = min(original_tokens - slice_begin, tp_tokens)
    flat = flat.narrow(0, slice_begin, slice_size)
    ids = ids.narrow(0, slice_begin, slice_size)
    if positions is not None:
        positions = positions.narrow(0, slice_begin, slice_size)
    if active_token_mask is not None:
        active_token_mask = active_token_mask.narrow(0, slice_begin, slice_size)
    return flat, ids, positions, active_token_mask, original_tokens


class PpuEPMoE(nn.Module):
    def __init__(
        self,
        *,
        layer_id,
        dim,
        moe_inter_dim,
        n_routed_experts,
        n_activated_experts,
        n_shared_experts,
        score_func,
        route_scale,
        swiglu_limit,
        n_hash_layers,
        vocab_size,
        layer_weights,
        tp_size=1,
        tp_rank=0,
        ep_size=8,
        ep_rank=0,
        world_size=None,
        world_rank=None,
        max_tokens_per_rank=8192,
        is_decode_role=False,
        strategy=None,
        n_physical_experts=None,
        platform_provider,
        strategy_type,
        strategy_kwargs=None,
        observer_factory=None,
        record_function_scope=nullcontext,
    ):
        super().__init__()
        if n_shared_experts != 1:
            raise ValueError("PPU EP MoE requires one shared expert")
        if n_physical_experts not in (None, n_routed_experts):
            raise ValueError("PPU EP MoE does not support redundant experts")
        if (
            tp_size <= 0
            or not 0 <= tp_rank < tp_size
            or ep_size <= 0
            or max_tokens_per_rank <= 0
            or n_routed_experts % ep_size
            or not 0 <= ep_rank < ep_size
        ):
            raise ValueError("Invalid PPU EP capacity or expert ownership")
        self.layer_id, self.dim = int(layer_id), int(dim)
        self.max_tokens_per_rank = int(max_tokens_per_rank)
        self._tp_size = int(tp_size)
        self._tp_rank = int(tp_rank)
        self._ep_size = int(ep_size)
        self._is_decode_role = bool(is_decode_role)
        self._fuse_hc_sum = getattr(platform_provider, "_decode_fusions", False)
        self.chunking_enabled = chunked_moe_enabled(platform_provider.execution_options)
        self._observer_factory = observer_factory
        self._record_function_scope = record_function_scope
        self.gate = PpuGate(
            layer_id,
            dim,
            n_routed_experts,
            n_activated_experts,
            score_func,
            route_scale,
            n_hash_layers,
            vocab_size,
            layer_weights=layer_weights,
            platform_provider=platform_provider,
        )
        local_experts = n_routed_experts // ep_size
        cfg = PpuMoeConfig(
            layer_id,
            dim,
            moe_inter_dim,
            n_routed_experts,
            n_activated_experts,
            swiglu_limit,
            ep_size,
            ep_rank,
            local_experts,
            ep_rank * local_experts,
            (ep_rank + 1) * local_experts,
            self.max_tokens_per_rank,
            tp_size,
        )
        self._strategy = strategy_type(cfg, **(strategy_kwargs or {}))
        self._strategy.setup_weights(layer_weights)
        self.strategy_name = self._strategy.name
        if self.strategy_name == "ppu_gc_moe_w4a8":
            gc_res = getattr(self._strategy, "_resources", None)
            eplb = getattr(gc_res, "eplb", None)
            if eplb is not None and eplb.enabled_for(cfg):
                eplb.register_layer(cfg, self._strategy, self.gate)
        shared_weights = {
            "w13_w": layer_weights[W.v4_shared_w13_w],
            "w13_s": layer_weights[W.v4_shared_w13_s],
            "w2_w": layer_weights[W.v4_shared_w2_w],
            "w2_s": layer_weights[W.v4_shared_w2_s],
        }
        # Route A's MegaMoE shared expert keeps the exact strategies bit-exact
        # against Route A.  Providers that opt out fall back to the plain FP8
        # linears the TP MegaMoE strategies already use.
        exact_shared = (
            getattr(self._strategy, "build_shared_expert", None)
            if getattr(platform_provider, "exact_shared_expert", True)
            else None
        )
        self.shared_experts = (
            exact_shared(shared_weights, swiglu_limit)
            if callable(exact_shared)
            else platform_provider.build_shared_expert(
                dim,
                moe_inter_dim,
                expert_weights=shared_weights,
                swiglu_limit=swiglu_limit,
                sglang_moe=True,
            )
        )
        self._shared_executor = platform_provider.build_shared_expert_executor()
        self._shared_executor.prepare(self.shared_experts)
        if getattr(self._shared_executor, "staged", False):
            self._strategy.require_staged_shared()
        # For GC MoE W4A8 (300-450us routed >> 35us shared), launch shared_experts
        # AFTER bf16_mega_gate so cooperative mega_gate runs 100% uncontended on 39 CUs
        # while shared_experts still hides completely inside GC MoE dispatch+GEMM.
        if (
            getattr(self, "strategy_name", None) == "ppu_gc_moe_w4a8"
            and not getattr(self._shared_executor, "staged", False)
            and os.environ.get("DSV4_PPU_GC_MOE_LATE_SHARED", "1") != "0"
            and hasattr(self._shared_executor, "start_before_routing")
        ):
            self._shared_executor.start_before_routing = False

    def _route_and_start_shared(
        self, x, input_ids, active_token_mask=None, input_quantized=None, route_out=None
    ):
        shared_kwargs = (
            {} if input_quantized is None else {"input_quantized": input_quantized}
        )
        early = self._shared_executor.start_before_routing
        if early:
            self._shared_executor.start(self.shared_experts, x, **shared_kwargs)
        try:
            masked_gate = getattr(self.gate, "forward_with_mask", None)
            if callable(masked_gate):
                if route_out is not None:
                    routing = masked_gate(x, input_ids, active_token_mask, out=route_out)
                else:
                    routing = masked_gate(x, input_ids, active_token_mask)
            else:
                weights, indices = self.gate(x, input_ids)
                routing = weights, indices, active_token_mask
        except Exception:
            if early:
                if hasattr(self._shared_executor, "abort"):
                    self._shared_executor.abort()
                else:
                    self._shared_executor.finish()
            raise
        if not early:
            self._shared_executor.start(self.shared_experts, x, **shared_kwargs)
        return routing

    def _run_experts(
        self,
        x,
        input_ids,
        *,
        observer=None,
        active_token_mask=None,
        input_quantized=None,
        prepacked_sym=None,
        prepacked_x=False,
    ):
        rows = x.size(0)
        route_out = None
        if (
            observer is None
            and getattr(self, "strategy_name", None) == "ppu_gc_moe_w4a8"
            and prepacked_sym is not None
            and prepacked_x
            and 0 < rows <= prepacked_sym.num_max_tokens_per_rank
        ):
            route_out = (
                prepacked_sym.topk_idx[:rows],
                prepacked_sym.topk_weights[:rows],
            )
        weights, indices, remaining_mask = self._route_and_start_shared(
            x,
            input_ids,
            active_token_mask if observer is None else None,
            input_quantized,
            route_out=route_out,
        )
        if observer is not None:
            remaining_mask = active_token_mask
        try:
            if observer is not None:
                observer("input", x)
                observer("topk_weights", weights)
                observer("topk_indices", indices)
            schedule = {}
            if getattr(self._shared_executor, "staged", False):
                schedule["after_gemm1"] = self._shared_executor.after_routed_gemm1
            if route_out is not None:
                prepacked_routes = (
                    remaining_mask is None
                    and indices.data_ptr() == prepacked_sym.topk_idx.data_ptr()
                    and weights.data_ptr() == prepacked_sym.topk_weights.data_ptr()
                )
                schedule["prepacked_x"] = prepacked_x
                schedule["prepacked_routes"] = prepacked_routes
            if remaining_mask is None:
                routed = self._strategy(x, weights, indices, **schedule)
            else:
                routed = self._strategy(
                    x, weights, indices, active_token_mask=remaining_mask, **schedule
                )
        except Exception:
            if hasattr(self._shared_executor, "abort"):
                self._shared_executor.abort()
            else:
                self._shared_executor.finish()
            raise
        shared = self._shared_executor.finish()
        if observer is not None:
            observer("routed_y", routed)
            observer("shared_y", shared)
        return routed, shared

    def _run_chunk(self, x, input_ids, out, *, observer=None, active_token_mask=None):
        routed, shared = self._run_experts(
            x, input_ids, observer=observer, active_token_mask=active_token_mask
        )
        combine_routed_and_shared(routed, shared, x.dtype, out=out)
        if observer is not None:
            observer("final_y", out)

    def forward_with_hc(
        self,
        x,
        input_ids,
        hc,
        residual,
        post,
        comb,
        *,
        active_token_mask=None,
        input_quantized=None,
        prepacked_sym=None,
        prepacked_x=False,
    ):
        """Return None before execution when the ordinary FFN/HC path is needed."""
        can_fuse = getattr(hc, "can_fuse_moe_sum", None)
        if (
            not self._fuse_hc_sum
            or not self._is_decode_role
            or self._tp_size != 1
            or self._strategy.output_dtype != torch.bfloat16
            or not callable(can_fuse)
            or not can_fuse(x, residual, post, comb)
            or x.numel() // self.dim > self.max_tokens_per_rank
        ):
            return None
        # Tensor recording requires the materialized MoE output boundary.
        if self._observer_factory and self._observer_factory(None) is not None:
            return None
        flat, ids = x.reshape(-1, self.dim), input_ids.reshape(-1)
        if ids.numel() != flat.size(0):
            raise ValueError("MoE input_ids/token mismatch")
        if active_token_mask is not None and (
            active_token_mask.shape != (flat.size(0),)
            or active_token_mask.dtype != torch.bool
            or active_token_mask.device != flat.device
            or not active_token_mask.is_contiguous()
        ):
            raise ValueError("MoE active_token_mask must be one device bool per token")
        rows = flat.size(0)
        can_fuse_combine_hc = (
            getattr(self, "strategy_name", None) == "ppu_gc_moe_w4a8"
            and getattr(self._strategy, "supports_fused_hc_combine", False)
            and callable(getattr(self._shared_executor, "detach_for_combine", None))
            and not getattr(self._shared_executor, "staged", False)
            and rows > 0
            and residual.is_contiguous()
            and residual.data_ptr() % 16 == 0
            and post.is_contiguous()
            and comb.is_contiguous()
        )
        if can_fuse_combine_hc:
            with self._record_function_scope():
                route_out = None
                if (
                    prepacked_sym is not None
                    and prepacked_x
                    and 0 < rows <= prepacked_sym.num_max_tokens_per_rank
                ):
                    route_out = (
                        prepacked_sym.topk_idx[:rows],
                        prepacked_sym.topk_weights[:rows],
                    )
                weights, indices, remaining_mask = self._route_and_start_shared(
                    flat,
                    ids,
                    active_token_mask,
                    input_quantized,
                    route_out=route_out,
                )
                shared_out, shared_done_evt = self._shared_executor.detach_for_combine()
                try:
                    schedule = {}
                    if route_out is not None:
                        prepacked_routes = (
                            remaining_mask is None
                            and indices.data_ptr() == prepacked_sym.topk_idx.data_ptr()
                            and weights.data_ptr() == prepacked_sym.topk_weights.data_ptr()
                        )
                        schedule["prepacked_x"] = prepacked_x
                        schedule["prepacked_routes"] = prepacked_routes
                    if remaining_mask is not None:
                        schedule["active_token_mask"] = remaining_mask
                    shared_flat = shared_out.reshape(rows, self.dim)
                    if (
                        shared_flat.dtype == torch.bfloat16
                        and shared_flat.is_contiguous()
                        and shared_flat.data_ptr() % 16 == 0
                    ):
                        self._strategy(
                            flat,
                            weights,
                            indices,
                            hc_shared_add=shared_flat,
                            hc_residual=residual.view(rows, 4, self.dim),
                            hc_post=post.view(rows, 4),
                            hc_comb=comb.view(rows, 4, 4),
                            hc_shared_done_event=shared_done_evt,
                            **schedule,
                        )
                        return residual
                    routed = self._strategy(flat, weights, indices, **schedule)
                    if shared_done_evt is not None:
                        torch.cuda.current_stream(flat.device).wait_event(shared_done_evt)
                    return hc.post_moe_sum(
                        routed.view_as(x), shared_out.view_as(x), residual, post, comb
                    )
                except Exception:
                    if shared_done_evt is not None:
                        torch.cuda.current_stream(flat.device).wait_event(shared_done_evt)
                    elif hasattr(self._shared_executor, "abort"):
                        self._shared_executor.abort()
                    raise
        with self._record_function_scope():
            routed, shared = self._run_experts(
                flat,
                ids,
                active_token_mask=active_token_mask,
                input_quantized=input_quantized,
                prepacked_sym=prepacked_sym,
                prepacked_x=prepacked_x,
            )
        # finish() above joins the shared stream before either buffer is read.
        return hc.post_moe_sum(
            routed.view_as(x), shared.view_as(x), residual, post, comb
        )

    def forward_with_hc_pre(
        self, residual, input_ids, hc, norm, *, active_token_mask=None
    ):
        from rtp_llm.models_py.modules.dsv4.ppu.moe.ppu_shared_expert import (
            PpuSharedExpertExecutor,
        )
        from rtp_llm.models_py.modules.factory.linear.ppu_impl.fp8_linear import (
            PpuFp8Linear,
        )

        if (
            not self._fuse_hc_sum
            or not self._is_decode_role
            or self._tp_size != 1
            or self._strategy.output_dtype != torch.bfloat16
            or not isinstance(self._shared_executor, PpuSharedExpertExecutor)
            or type(self.shared_experts.w13) is not PpuFp8Linear
            or self.shared_experts.w13.quantization != "v2_column"
            or not callable(getattr(hc, "can_fuse_pre_quant", None))
            or not hc.can_fuse_pre_quant(residual, norm)
            or not getattr(hc, "_fuse_moe_sum", False)
            or residual.numel() // (4 * self.dim) > self.max_tokens_per_rank
            or (self._observer_factory and self._observer_factory(None) is not None)
        ):
            return None
        rows = residual.numel() // (4 * self.dim)
        prepacked_sym = None
        prepacked_x = False
        if (
            getattr(self, "strategy_name", None) == "ppu_gc_moe_w4a8"
            and rows > 0
            and os.environ.get("DSV4_PPU_GC_MOE_FUSE_PACK", "1") != "0"
            and callable(getattr(self._strategy, "ensure_workspace", None))
        ):
            sym = self._strategy.ensure_workspace()
            if sym is not None and rows <= sym.num_max_tokens_per_rank:
                prepacked_sym = sym
        if prepacked_sym is not None:
            x, post, comb, quantized, prepacked_x = hc.pre_norm_quantized(
                residual,
                norm,
                row_qout=prepacked_sym.x[:rows],
                row_qscale=prepacked_sym.x_sf[:rows],
                return_row_packed=True,
            )
        else:
            x, post, comb, quantized = hc.pre_norm_quantized(residual, norm)
        result = self.forward_with_hc(
            x,
            input_ids,
            hc,
            residual,
            post,
            comb,
            active_token_mask=active_token_mask,
            input_quantized=quantized,
            prepacked_sym=prepacked_sym,
            prepacked_x=prepacked_x,
        )
        if result is None:
            # The inputs have been prepared, but no expert work has run yet.
            return hc.post(
                self.forward(
                    x,
                    input_ids,
                    is_decode_forward=True,
                    active_token_mask=active_token_mask,
                ),
                residual,
                post,
                comb,
            )
        return result

    def forward(
        self,
        x,
        input_ids,
        *,
        is_decode_forward=False,
        positions=None,
        active_token_mask=None,
    ):
        shape = x.shape
        flat = x.reshape(-1, self.dim)
        ids = input_ids.reshape(-1)
        if ids.numel() != flat.size(0):
            raise ValueError("MoE input_ids/token mismatch")
        if active_token_mask is not None and (
            active_token_mask.shape != (flat.size(0),)
            or active_token_mask.dtype != torch.bool
            or active_token_mask.device != flat.device
            or not active_token_mask.is_contiguous()
        ):
            raise ValueError("MoE active_token_mask must be one device bool per token")
        capacity = self.max_tokens_per_rank
        capturing = (
            torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        )
        if flat.size(0) > capacity and (
            self._is_decode_role or is_decode_forward or capturing
        ):
            raise ValueError("Decode or graph MoE input exceeds max_tokens_per_rank")
        original_tokens = flat.size(0)
        if self._tp_size > 1:
            # DeepEP dispatch consumes one rank's token slice, not the
            # TP-replicated batch. Slices are deterministic and identical on
            # every rank, so chunk counts and collective order stay in sync.
            flat, ids, positions, active_token_mask, original_tokens = (
                _slice_tokens_for_tp(
                    flat,
                    ids,
                    positions,
                    active_token_mask,
                    self._tp_size,
                    self._tp_rank,
                )
            )
        rounds = max((flat.size(0) + capacity - 1) // capacity, 1)
        if not self._is_decode_role and not is_decode_forward and not capturing:
            if not dist.is_initialized() or dist.get_world_size() != self._ep_size:
                raise RuntimeError(
                    "PPU Prefill requires the engine's WORLD-sized EP group"
                )
            # The engine creates DeepEP on WORLD; every rank must dispatch the
            # same number of rounds even after its local token slice is empty.
            common_rounds = torch.tensor(rounds, dtype=torch.int64, device=flat.device)
            dist.all_reduce(common_rounds, op=dist.ReduceOp.MAX, group=dist.group.WORLD)
            rounds = int(common_rounds.item())
        if rounds > 1 and not self.chunking_enabled:
            raise ValueError("PPU EP MoE input exceeds capacity with chunking disabled")
        # Each call owns its output, including graph-pool allocations. Retaining
        # a result from one model/layer cannot alias another model's workspace.
        out = torch.empty_like(flat)
        for chunk in range(rounds):
            start = min(chunk * capacity, flat.size(0))
            end = min(start + capacity, flat.size(0))
            observer = (
                self._observer_factory(
                    positions[start:end] if positions is not None else None
                )
                if self._observer_factory
                else None
            )
            with self._record_function_scope():
                self._run_chunk(
                    flat[start:end],
                    ids[start:end],
                    out[start:end],
                    observer=observer,
                    active_token_mask=(
                        active_token_mask[start:end]
                        if active_token_mask is not None
                        else None
                    ),
                )
        if self._tp_size > 1:
            out = _gather_tp_slices(out, original_tokens, self._tp_size)
        return out.view(shape)
