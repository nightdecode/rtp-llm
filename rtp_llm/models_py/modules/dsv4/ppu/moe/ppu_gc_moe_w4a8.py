"""Sail GC MoE W4A8 (per-token E4M3 x MXFP4 K32) routed experts for PPU Decode.

Uses gc_moe's fused symmetric-memory dispatch + W4A8 Tensor-Cell GEMM + combine
operator (ppu_fp8_fp4_gc_moe) while keeping RTP's existing overlapped 128x128
blockwise FP8 shared expert and fused mHC post-sum (BF16 output).
"""

import inspect
import logging
import os

import torch
import triton
import triton.language as tl

from rtp_llm.models_py.modules.dsv4.ppu.moe.ppu_deepep_fp4 import (
    PpuDeepEPFP4Strategy,
    take_raw_routed_mxfp4_weights,
)
from rtp_llm.models_py.modules.dsv4.ppu.moe.ppu_eplb import PpuGCMoEEplbController


@triton.jit
def _pack_w4a8_gc_moe_inputs(
    X,
    IDS,
    WEIGHTS,
    VALID,
    OUT_X,
    OUT_SF,
    OUT_IDS,
    OUT_W,
    M,
    STRIDE_X_M,
    STRIDE_IDS_M,
    STRIDE_W_M,
    STRIDE_V_M,
    H_DIM: tl.constexpr,
    K_DIM: tl.constexpr,
    K_PAD: tl.constexpr,
    HAS_VALID: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= M:
        return
    cols = tl.arange(0, BLOCK_H)
    mask = cols < H_DIM
    vals = tl.load(X + row * STRIDE_X_M + cols, mask=mask, other=0.0).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(vals), axis=0), 1.0e-10)
    scale = amax * (1.0 / 448.0)
    inv_scale = 448.0 / amax
    q = tl.minimum(tl.maximum(vals * inv_scale, -448.0), 448.0).to(tl.float8e4nv)
    tl.store(OUT_X + row * H_DIM + cols, q, mask=mask)
    tl.store(OUT_SF + row, scale)

    k_idx = tl.arange(0, K_PAD)
    k_mask = k_idx < K_DIM
    ids = tl.load(IDS + row * STRIDE_IDS_M + k_idx, mask=k_mask, other=-1).to(tl.int64)
    ws = tl.load(WEIGHTS + row * STRIDE_W_M + k_idx, mask=k_mask, other=0.0).to(tl.float32)
    if HAS_VALID:
        live = tl.load(VALID + row * STRIDE_V_M) != 0
        ids = tl.where(live, ids, -1)
        ws = tl.where(live, ws, 0.0)
    tl.store(OUT_IDS + row * K_DIM + k_idx, ids, mask=k_mask)
    tl.store(OUT_W + row * K_DIM + k_idx, ws, mask=k_mask)


def pack_ppu_gc_moe_w4a8_inputs(x, ids, weights, workspace, *, active_token_mask=None):
    """Quantize BF16 x to per-token E4M3 and stage routes into GC MoE workspace."""
    rows, hidden = x.shape
    topk = workspace.num_topk
    if rows == 0:
        return
    if (
        rows > workspace.num_max_tokens_per_rank
        or hidden != workspace.hidden
        or ids.shape[0] != rows
        or weights.shape != ids.shape
        or ids.shape[1] < topk
    ):
        raise ValueError(
            f"GC MoE W4A8 input shape ({rows}, {hidden}, topk={ids.shape[1]}) incompatible with workspace "
            f"(cap={workspace.num_max_tokens_per_rank}, H={workspace.hidden}, topk={topk})"
        )
    if x.stride(1) != 1:
        x = x.contiguous()
    if ids.stride(1) != 1:
        ids = ids.contiguous()
    if weights.stride(1) != 1:
        weights = weights.contiguous()
    valid = active_token_mask if active_token_mask is not None else ids
    stride_v = active_token_mask.stride(0) if active_token_mask is not None else 0
    _pack_w4a8_gc_moe_inputs[(rows,)](
        x,
        ids,
        weights,
        valid,
        workspace.x,
        workspace.x_sf,
        workspace.topk_idx,
        workspace.topk_weights,
        rows,
        x.stride(0),
        ids.stride(0),
        weights.stride(0),
        stride_v,
        H_DIM=hidden,
        K_DIM=topk,
        K_PAD=triton.next_power_of_2(topk),
        HAS_VALID=(active_token_mask is not None),
        BLOCK_H=triton.next_power_of_2(hidden),
        num_warps=8,
    )


class PpuGCMoEResources:
    """One serial symmetric workspace shared by this model's GC MoE W4A8 layers."""

    def __init__(self):
        self._key = None
        self.buffer = None
        self.eplb = PpuGCMoEEplbController()

    def bind(self, cfg, wrapper, module):
        import torch.distributed as dist

        group = dist.group.WORLD
        if (
            group is None
            or dist.get_world_size(group) != cfg.ep_size
            or dist.get_rank(group) != cfg.ep_rank
        ):
            raise RuntimeError("GC MoE W4A8 must use the engine's EP WORLD group")
        engine_capacity = int(wrapper.ll_num_max_token_per_rank)
        capacity = engine_capacity
        cap_override = os.environ.get("DSV4_PPU_GC_MOE_MAX_TOKENS")
        if cap_override:
            capacity = int(cap_override)
            if capacity < engine_capacity:
                raise ValueError(
                    f"DSV4_PPU_GC_MOE_MAX_TOKENS={capacity} must be >= engine "
                    f"ll_num_max_token_per_rank={engine_capacity} to avoid partial-rank EP8 failure"
                )
        num_phy_experts = self.eplb.num_physical_experts(cfg)
        key = (
            id(group),
            num_phy_experts,
            capacity,
            cfg.n_activated_experts,
            cfg.dim,
            cfg.moe_inter_dim,
        )
        if self.buffer is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("GC MoE W4A8 requires an eager warmup before graph capture")
            cache_dir = os.environ.get("GC_MOE_CACHE_DIR") or None
            # Allocate scratch with m_tiles=0 so dynamic per-bucket m_tiles overrides fit.
            saved_mt = os.environ.get("GC_MOE_PPU_M_TILES")
            os.environ["GC_MOE_PPU_M_TILES"] = "0"
            try:
                self.buffer = module.get_symm_buffer_for_gc_moe_ppu(
                    group,
                    num_phy_experts,
                    capacity,
                    cfg.n_activated_experts,
                    cfg.dim,
                    cfg.moe_inter_dim,
                    routed_precision="fp8_fp4",
                    num_shared_experts=0,
                    shared_fp8_fp8_ptpc=False,
                    cache_dir=cache_dir,
                    graph_safe=True,
                )
            finally:
                if saved_mt is None:
                    os.environ.pop("GC_MOE_PPU_M_TILES", None)
                else:
                    os.environ["GC_MOE_PPU_M_TILES"] = saved_mt
            self._key = key
        elif self._key != key:
            raise RuntimeError("GC MoE W4A8 layers cannot share different workspace layouts")
        return self.buffer


class PpuGCMoEW4A8Strategy(PpuDeepEPFP4Strategy):
    """EP8 routed W4A8 Decode using Sail GC MoE (ppu_fp8_fp4_gc_moe)."""

    name = "ppu_gc_moe_w4a8"
    _LOGGED_INIT = False

    def __init__(self, cfg, *, resources, **kwargs):
        super().__init__(cfg, output_dtype=torch.bfloat16)
        import gc_moe

        if not all(
            hasattr(gc_moe, sym)
            for sym in (
                "get_symm_buffer_for_gc_moe_ppu",
                "transform_weights_for_gc_moe_ppu",
                "ppu_fp8_fp4_gc_moe",
            )
        ):
            raise RuntimeError("gc_moe lacks Sail PPU W4A8 decode operators (require ppu branch)")
        if cfg.ep_size != 8 or cfg.tp_size != 1:
            raise ValueError("PpuGCMoEW4A8Strategy requires single-node EP8 / TP1 Decode")
        self._gc_moe = gc_moe
        self._resources = resources
        self._sym = None
        self._eplb_state = None
        self._m_tiles = int(os.environ.get("DSV4_PPU_GC_MOE_M_TILES", "2"))
        if self._m_tiles not in (0, 1, 2, 3):
            raise ValueError("GC MoE m_tiles must be 0, 1, 2, or 3")
        sig_params = inspect.signature(gc_moe.ppu_fp8_fp4_gc_moe).parameters
        self.supports_fused_hc_combine = (
            "hc_residual" in sig_params
            and os.environ.get("DSV4_PPU_GC_MOE_FUSE_COMBINE_HC", "1") != "0"
        )

    def bind_eplb(self, layer_state):
        self._eplb_state = layer_state

    def setup_weights(self, layer_weights):
        w13, s13, w2, s2 = take_raw_routed_mxfp4_weights(self.cfg, layer_weights)
        (pw13, inv13), (pw2, inv2) = self._gc_moe.transform_weights_for_gc_moe_ppu(
            (w13, s13.view(torch.uint8)),
            (w2, s2.view(torch.uint8)),
            routed_precision="fp8_fp4",
        )
        eplb = getattr(self._resources, "eplb", None)
        if pw13.is_cuda and eplb is not None and eplb.enabled_for(self.cfg):
            slots = eplb.slots_per_rank(self.cfg)
            if slots > pw13.shape[0]:
                w13_buf = torch.zeros(
                    (slots, *pw13.shape[1:]), dtype=pw13.dtype, device=pw13.device
                )
                w2_buf = torch.zeros(
                    (slots, *pw2.shape[1:]), dtype=pw2.dtype, device=pw2.device
                )
                w13_buf[: pw13.shape[0]].copy_(pw13)
                w2_buf[: pw2.shape[0]].copy_(pw2)
                pw13, pw2 = w13_buf, w2_buf
        self.register_buffer("_w13", pw13, persistent=False)
        self.register_buffer("_w2", pw2, persistent=False)
        self._inv13 = float(inv13)
        self._inv2 = float(inv2)

    def require_staged_shared(self):
        raise RuntimeError("GC MoE W4A8 does not support staged shared execution")

    def ensure_workspace(self):
        if self._sym is None:
            if torch.cuda.is_current_stream_capturing():
                return None
            wrapper = self._wrapper if self._wrapper is not None else self._bind_wrapper()
            self._sym = self._resources.bind(self.cfg, wrapper, self._gc_moe)
            if not PpuGCMoEW4A8Strategy._LOGGED_INIT:
                PpuGCMoEW4A8Strategy._LOGGED_INIT = True
                if int(os.environ.get("WORLD_RANK", os.environ.get("LOCAL_RANK", "0"))) == 0:
                    logging.info(
                        "[ppu-gc-moe-w4a8] initialized cap=%d topk=%d m_tiles=%d (rank-uniform bound)",
                        self._sym.num_max_tokens_per_rank,
                        self._sym.num_topk,
                        self._m_tiles,
                    )
        return self._sym

    def forward(
        self,
        x,
        weights,
        indices,
        *,
        active_token_mask=None,
        prepacked_x=False,
        prepacked_routes=False,
        hc_shared_add=None,
        hc_residual=None,
        hc_post=None,
        hc_comb=None,
        hc_shared_done_event=None,
    ):
        rows = x.shape[0]
        if self._sym is None:
            wrapper = self._wrapper if self._wrapper is not None else self._bind_wrapper()
            self._sym = self._resources.bind(self.cfg, wrapper, self._gc_moe)
            if not PpuGCMoEW4A8Strategy._LOGGED_INIT:
                PpuGCMoEW4A8Strategy._LOGGED_INIT = True
                if int(os.environ.get("WORLD_RANK", os.environ.get("LOCAL_RANK", "0"))) == 0:
                    logging.info(
                        "[ppu-gc-moe-w4a8] initialized cap=%d topk=%d m_tiles=%d (rank-uniform bound)",
                        self._sym.num_max_tokens_per_rank,
                        self._sym.num_topk,
                        self._m_tiles,
                    )
        # Never early-return on rows == 0: symmetric-memory EP8 collectives require
        # every rank to enter ppu_fp8_fp4_gc_moe. Stage a single inactive dummy row
        # with topk_ids = -1 and slice y[:0] on return.
        self._sym._m_tiles = self._m_tiles
        if rows == 0:
            x_in = torch.zeros((1, self.cfg.dim), dtype=x.dtype, device=x.device)
            indices_in = torch.full(
                (1, self._sym.num_topk), -1, dtype=indices.dtype, device=indices.device
            )
            weights_in = torch.zeros(
                (1, self._sym.num_topk), dtype=weights.dtype, device=weights.device
            )
            pack_ppu_gc_moe_w4a8_inputs(
                x_in, indices_in, weights_in, self._sym, active_token_mask=None
            )
            out_rows = 1
        else:
            if not (prepacked_x and prepacked_routes and active_token_mask is None):
                pack_ppu_gc_moe_w4a8_inputs(
                    x, indices, weights, self._sym, active_token_mask=active_token_mask
                )
            out_rows = rows
        stats = self._eplb_state.stats if self._eplb_state is not None else None
        if hc_residual is not None and rows > 0:
            self._gc_moe.ppu_fp8_fp4_gc_moe(
                None,
                (self._w13, self._inv13),
                (self._w2, self._inv2),
                self._sym,
                cumulative_local_expert_recv_stats=stats,
                activation_clamp=self.cfg.swiglu_limit if self.cfg.swiglu_limit > 0 else None,
                num_tokens_bound=self._sym.num_max_tokens_per_rank,
                hc_shared_add=hc_shared_add,
                hc_residual=hc_residual,
                hc_post=hc_post,
                hc_comb=hc_comb,
                hc_shared_done_event=hc_shared_done_event,
            )
            return hc_residual
        y = torch.empty((out_rows, self.cfg.dim), dtype=torch.bfloat16, device=x.device)
        self._gc_moe.ppu_fp8_fp4_gc_moe(
            y,
            (self._w13, self._inv13),
            (self._w2, self._inv2),
            self._sym,
            cumulative_local_expert_recv_stats=stats,
            activation_clamp=self.cfg.swiglu_limit if self.cfg.swiglu_limit > 0 else None,
            num_tokens_bound=self._sym.num_max_tokens_per_rank,
        )
        if hc_shared_done_event is not None:
            torch.cuda.current_stream(x.device).wait_event(hc_shared_done_event)
        if hc_residual is not None:
            return hc_residual
        return y[:rows]
