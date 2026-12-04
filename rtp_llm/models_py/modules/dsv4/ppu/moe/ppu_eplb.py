"""Zero-Sync Adaptive EP8 Expert Parallel Load Balancing (EPLB) for PPU GC MoE W4A8.

Architecture (RFC-007 Slice 7A, Audit #12 serial main-stream contract):
  - Allocates E_phy = 256 + 8 * extra_per_rank physical slots (default extra_per_rank=2
    => E_phy=272, 34 local slots/rank, +1.15 GiB HBM across 43 layers).
  - Unused redundant slots receive 0 routed tokens => 0 extra weight reads and 0.0 us
    penalty on uniform routing or cold start.
  - Accumulates per-physical-expert receive counts inside gc-moe's decode_page_dispatch
    via p.stats (zero extra kernel launches) and routes logical -> physical experts inside
    DeepGEMM bf16_mega_gate & ppu_hash_gate (zero extra kernel launches).
  - All buffers captured into CUDA Graph (_w13, _w2, to_physical_map, logical_count, stats)
    keep immutable GPU storage pointers for the lifetime of the process (zero graph recapture).
  - Rebalance runs strictly serially on the engine main thread / main stream inside
    on_cuda_graph_replay between Decode steps (synchronize before -> P2P minimal-churn
    weight exchange + in-place .copy_() -> synchronize + barrier after).
  - 2-phase lockstep state machine (WAIT_TRAFFIC -> COLLECT -> STEADY) guarantees 0 Host
    syncs during steady-state windows and automatic adaptation across workload transitions.
"""

from __future__ import annotations

import logging
import math
import os
import time
from typing import Any, List, Optional, Tuple

import torch
import torch.distributed as dist

DUP_MAX = 8
TILE_ROWS = 32  # gc-moe m_tiles=2


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return int(raw.strip())


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return float(raw.strip())


def tile_cost(rows: float, tile_rows: int = TILE_ROWS) -> float:
    """Roofline cost model of one physical expert on ZW-M890P gc-moe (m_tiles=2).

    Each active 32-row tile streams ~13.4 MiB of W4A8 weights; marginal compute
    scales linearly with rows. Inactive experts (0 rows) incur zero cost.
    """
    if rows <= 1e-6:
        return 0.0
    return float(math.ceil(rows / tile_rows)) + 0.12 * (rows / tile_rows)


def build_to_physical_map(
    phy2log: List[int],
    active_mask: List[bool],
    e_log: int,
    dup_max: int = DUP_MAX,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convert phy2log [E_phy] + active_mask [E_phy] into (to_physical_map, logical_count)."""
    to_phy = [[0] * dup_max for _ in range(e_log)]
    log_cnt = [0] * e_log
    for phy_id, (log_id, act) in enumerate(zip(phy2log, active_mask)):
        if not act or log_id < 0:
            continue
        c = log_cnt[log_id]
        if c < dup_max:
            to_phy[log_id][c] = phy_id
            log_cnt[log_id] = c + 1
    for e in range(e_log):
        if log_cnt[e] < 1:
            raise RuntimeError(f"EPLB invariant violated: logical expert {e} has 0 physical replicas")
        first = to_phy[e][0]
        for j in range(log_cnt[e], dup_max):
            to_phy[e][j] = first
    return (
        torch.tensor(to_phy, dtype=torch.int32, device="cpu"),
        torch.tensor(log_cnt, dtype=torch.int32, device="cpu"),
    )


def evaluate_layout_max_cost(
    avg_rows: List[float],
    phy2log: List[int],
    active_mask: List[bool],
    ep_size: int,
    slots_per_rank: int,
) -> float:
    """Compute bottleneck (max-over-ranks) Roofline tile cost for a placement."""
    e_log = len(avg_rows)
    log_cnt = [0] * e_log
    for log_id, act in zip(phy2log, active_mask):
        if act and 0 <= log_id < e_log:
            log_cnt[log_id] += 1
    rank_cost = [0.0] * ep_size
    for phy_id, (log_id, act) in enumerate(zip(phy2log, active_mask)):
        if not act or not (0 <= log_id < e_log):
            continue
        r = phy_id // slots_per_rank
        rank_cost[r] += tile_cost(avg_rows[log_id] / max(1, log_cnt[log_id]))
    return max(rank_cost) if rank_cost else 0.0


def plan_eplb_sticky(
    avg_rows: List[float],
    old_phy2log: List[int],
    old_active: List[bool],
    *,
    ep_size: int = 8,
    slots_per_rank: int = 34,
    split_threshold: float = 32.0,
) -> Tuple[List[int], List[bool], int]:
    """Minimal-Churn Sticky Tile-Aware EPLB planner.

    1. Replicate only experts whose expected per-replica rows exceed split_threshold
       (~1 tile = 32 rows), leaving unused redundant slots inactive (0 weight reads).
    2. Retain existing expert-to-rank ownership wherever possible.
    3. Place newly created hot replicas onto the lightest ranks not holding that expert.
    4. Iteratively reduce bottleneck rank tile cost via single-expert moves or 1-for-1
       swaps until balanced, then preserve exact local slot indices for non-moving experts.
    """
    e_log = len(avg_rows)
    extra_budget = ep_size * slots_per_rank - e_log
    max_dup = min(DUP_MAX, ep_size)
    logcnt = [1] * e_log
    for _ in range(max(0, extra_budget)):
        best_e = -1
        best_score = (-1, 0.0)
        for e in range(e_log):
            k = logcnt[e]
            if k >= max_dup:
                continue
            r = avg_rows[e]
            load = r / k
            if load <= split_threshold:
                continue
            t_old = k * math.ceil(r / (TILE_ROWS * k))
            t_new = (k + 1) * math.ceil(r / (TILE_ROWS * (k + 1)))
            if t_new < t_old:
                score = (2, load)
            elif t_new == t_old and load > TILE_ROWS:
                score = (1, load)
            elif load > 160.0:
                score = (0, load)
            else:
                continue
            if score > best_score:
                best_score = score
                best_e = e
        if best_e < 0:
            break
        logcnt[best_e] += 1

    per_rep = [avg_rows[e] / logcnt[e] for e in range(e_log)]
    per_cost = [tile_cost(per_rep[e]) for e in range(e_log)]

    # Keep existing replicas on their current ranks (dropping excess from heaviest ranks later if shrunk)
    rank_experts: List[List[int]] = [[] for _ in range(ep_size)]
    rank_counts: List[dict] = [{} for _ in range(ep_size)]

    def _add(r: int, eid: int) -> None:
        rank_experts[r].append(eid)
        rank_counts[r][eid] = rank_counts[r].get(eid, 0) + 1

    def _dec(r: int, eid: int) -> None:
        c = rank_counts[r].get(eid, 0) - 1
        if c <= 0:
            rank_counts[r].pop(eid, None)
        else:
            rank_counts[r][eid] = c

    placed_cnt = [0] * e_log
    for phy_id, (log_id, act) in enumerate(zip(old_phy2log, old_active)):
        if not act or not (0 <= log_id < e_log):
            continue
        r = phy_id // slots_per_rank
        if (
            placed_cnt[log_id] < logcnt[log_id]
            and log_id not in rank_counts[r]
            and len(rank_experts[r]) < slots_per_rank
        ):
            _add(r, log_id)
            placed_cnt[log_id] += 1

    rank_cost = [sum(per_cost[e] for e in rank_experts[r]) for r in range(ep_size)]

    # Place unplaced replicas (new hot replicas), heaviest first, onto lightest distinct ranks
    to_place: List[int] = []
    for e in range(e_log):
        for _ in range(logcnt[e] - placed_cnt[e]):
            to_place.append(e)
    to_place.sort(key=lambda e: (per_cost[e], per_rep[e]), reverse=True)
    for e in to_place:
        cands = [
            r for r in range(ep_size)
            if len(rank_experts[r]) < slots_per_rank and e not in rank_counts[r]
        ]
        if not cands:
            cands = [r for r in range(ep_size) if len(rank_experts[r]) < slots_per_rank]
        best_r = min(cands, key=lambda r: (rank_cost[r], len(rank_experts[r])))
        _add(best_r, e)
        rank_cost[best_r] += per_cost[e]

    # Iterative bottleneck reduction via single-expert move or 1-for-1 swap
    for _ in range(64):
        hi_r = max(range(ep_size), key=lambda r: rank_cost[r])
        lo_r = min(range(ep_size), key=lambda r: rank_cost[r])
        cur_max = rank_cost[hi_r]
        if cur_max - rank_cost[lo_r] <= 0.65:
            break
        best_action = None
        best_new_pair_max = cur_max - 1e-4

        for r in range(ep_size):
            if r == hi_r or len(rank_experts[r]) >= slots_per_rank:
                continue
            for idx_e, e in enumerate(rank_experts[hi_r]):
                if e in rank_counts[r]:
                    continue
                c = per_cost[e]
                if c <= 1e-6:
                    continue
                pair_max = max(rank_cost[hi_r] - c, rank_cost[r] + c)
                if pair_max < best_new_pair_max:
                    best_new_pair_max = pair_max
                    best_action = ("move", hi_r, idx_e, r, -1)

        for r in range(ep_size):
            if r == hi_r or rank_cost[r] >= cur_max - 0.5:
                continue
            hi_cands = sorted(
                range(len(rank_experts[hi_r])),
                key=lambda i: per_cost[rank_experts[hi_r][i]],
                reverse=True,
            )[:12]
            lo_cands = sorted(
                range(len(rank_experts[r])),
                key=lambda i: per_cost[rank_experts[r][i]],
            )[:12]
            for i_hi in hi_cands:
                e_hi = rank_experts[hi_r][i_hi]
                if e_hi in rank_counts[r]:
                    continue
                c_hi = per_cost[e_hi]
                for i_lo in lo_cands:
                    e_lo = rank_experts[r][i_lo]
                    if e_lo in rank_counts[hi_r]:
                        continue
                    c_lo = per_cost[e_lo]
                    if c_hi <= c_lo + 1e-4:
                        continue
                    pair_max = max(
                        rank_cost[hi_r] - c_hi + c_lo,
                        rank_cost[r] - c_lo + c_hi,
                    )
                    if pair_max < best_new_pair_max:
                        best_new_pair_max = pair_max
                        best_action = ("swap", hi_r, i_hi, r, i_lo)

        if best_action is None:
            break
        kind, r1, i1, r2, i2 = best_action
        if kind == "move":
            e = rank_experts[r1].pop(i1)
            _dec(r1, e)
            _add(r2, e)
            rank_cost[r1] -= per_cost[e]
            rank_cost[r2] += per_cost[e]
        else:
            e1 = rank_experts[r1][i1]
            e2 = rank_experts[r2][i2]
            rank_experts[r1][i1] = e2
            rank_experts[r2][i2] = e1
            _dec(r1, e1)
            rank_counts[r1][e2] = rank_counts[r1].get(e2, 0) + 1
            _dec(r2, e2)
            rank_counts[r2][e1] = rank_counts[r2].get(e1, 0) + 1
            rank_cost[r1] += per_cost[e2] - per_cost[e1]
            rank_cost[r2] += per_cost[e1] - per_cost[e2]

    # Slot-sticky final placement: keep non-moving experts in their exact existing slots
    old_rank_slots: dict = {}
    for phy_id, (log_id, act) in enumerate(zip(old_phy2log, old_active)):
        if act and log_id >= 0:
            old_rank_slots.setdefault((phy_id // slots_per_rank, log_id), []).append(
                phy_id % slots_per_rank
            )

    phy2log = [-1] * (ep_size * slots_per_rank)
    active_mask = [False] * (ep_size * slots_per_rank)
    moved_slots = 0
    for r in range(ep_size):
        used_slots = set()
        new_arrivals = []
        for e in rank_experts[r]:
            avail = old_rank_slots.get((r, e))
            if avail:
                sl = avail.pop(0)
                phy2log[r * slots_per_rank + sl] = e
                active_mask[r * slots_per_rank + sl] = True
                used_slots.add(sl)
            else:
                new_arrivals.append(e)
        free_slots = [s for s in range(slots_per_rank) if s not in used_slots]
        for e, sl in zip(new_arrivals, free_slots):
            phy2log[r * slots_per_rank + sl] = e
            active_mask[r * slots_per_rank + sl] = True
            moved_slots += 1

    return phy2log, active_mask, moved_slots


def swap_weights_in_place_minimal(
    w13: torch.Tensor,
    w2: torch.Tensor,
    old_phy2log: List[int],
    old_active: List[bool],
    new_phy2log: List[int],
    new_active: List[bool],
    rank: int,
    group,
) -> None:
    """In-place minimal P2P weight transfer on the current CUDA stream.

    Transfers ONLY physical slots whose logical expert changed, staging incoming
    buffers before committing in-place into (w13, w2) so storage pointers stay
    immutable for captured CUDA Graphs.
    """
    per_rank = int(w13.shape[0])
    log_owner = {}
    for phy_id, (log_id, act) in enumerate(zip(old_phy2log, old_active)):
        if act and log_id >= 0 and log_id not in log_owner:
            log_owner[log_id] = (phy_id // per_rank, phy_id % per_rank)

    recv_w13 = {}
    recv_w2 = {}
    local_copies = []
    ops = []

    for dst_phy, (new_log, new_act) in enumerate(zip(new_phy2log, new_active)):
        old_log = old_phy2log[dst_phy]
        old_act = old_active[dst_phy]
        if new_act == old_act and (not new_act or new_log == old_log):
            continue
        dst_r = dst_phy // per_rank
        dst_l = dst_phy % per_rank
        if not new_act or new_log < 0:
            continue
        src_r, src_l = log_owner[new_log]
        if src_r == dst_r:
            if rank == dst_r:
                local_copies.append((dst_l, src_l))
        else:
            if rank == src_r:
                ops.append(dist.P2POp(dist.isend, w13[src_l], dst_r, group=group))
                ops.append(dist.P2POp(dist.isend, w2[src_l], dst_r, group=group))
            elif rank == dst_r:
                b13 = torch.empty_like(w13[0])
                b2 = torch.empty_like(w2[0])
                recv_w13[dst_l] = b13
                recv_w2[dst_l] = b2
                ops.append(dist.P2POp(dist.irecv, b13, src_r, group=group))
                ops.append(dist.P2POp(dist.irecv, b2, src_r, group=group))

    staged_local = [
        (dst_l, w13[src_l].clone(), w2[src_l].clone()) for dst_l, src_l in local_copies
    ]
    if ops:
        reqs = dist.batch_isend_irecv(ops)
        for req in reqs:
            req.wait()
    for dst_l, b13, b2 in staged_local:
        w13[dst_l].copy_(b13)
        w2[dst_l].copy_(b2)
    for dst_l, b13 in recv_w13.items():
        w13[dst_l].copy_(b13)
        w2[dst_l].copy_(recv_w2[dst_l])


class PpuEplbLayerState:
    """Immutable-pointer GPU routing tables + stats for one MoE layer."""

    def __init__(
        self,
        layer_id: int,
        e_log: int,
        ep_size: int,
        ep_rank: int,
        slots_per_rank: int,
        strategy: Any,
        device: torch.device,
    ):
        self.layer_id = int(layer_id)
        self.e_log = int(e_log)
        self.ep_size = int(ep_size)
        self.ep_rank = int(ep_rank)
        self.slots_per_rank = int(slots_per_rank)
        self.e_phy = self.ep_size * self.slots_per_rank
        self.strategy = strategy
        self.inv_aligned: Optional[bool] = None

        local_log = self.e_log // self.ep_size
        phy2log: List[int] = []
        active_mask: List[bool] = []
        for r in range(self.ep_size):
            for le in range(local_log):
                phy2log.append(r * local_log + le)
                active_mask.append(True)
            for _ in range(self.slots_per_rank - local_log):
                phy2log.append(-1)
                active_mask.append(False)
        self.phy2log = phy2log
        self.active_mask = active_mask

        map_cpu, cnt_cpu = build_to_physical_map(phy2log, active_mask, self.e_log, DUP_MAX)
        self.to_physical_map = map_cpu.to(device=device, non_blocking=False).contiguous()
        self.logical_count = cnt_cpu.to(device=device, non_blocking=False).contiguous()
        self.stats = torch.zeros((self.slots_per_rank,), dtype=torch.int32, device=device)


class PpuGCMoEEplbController:
    """Per-model Zero-Sync EP8 EPLB controller attached to PpuGCMoEResources.

    Hardware-stats-driven 4-state lockstep FSM (100% identical across all EP8 ranks):
      INIT (step 4): discard warmup/capture stats, check inv alignment, warm P2P once.
      WAIT_TRAFFIC (every 8 steps): check 8-byte global stats sum; when > 0, zero stats
        and enter COLLECT.
      COLLECT (16 pure active steps): gather clean histogram, run Minimal-Churn Sticky
        Tile-Aware EPLB + serialized main-stream in-place weight/map copy, enter STEADY.
      STEADY (every 256 steps): 0 Host syncs for 255/256 steps; if idle or regime shifted
        (>30% route-rate change), re-enter WAIT_TRAFFIC/COLLECT to re-measure cleanly.
    """

    _PHASE_INIT = "INIT"
    _PHASE_WAIT = "WAIT_TRAFFIC"
    _PHASE_COLLECT = "COLLECT"
    _PHASE_STEADY = "STEADY"

    def __init__(self):
        self._enabled = os.environ.get("DSV4_PPU_GC_MOE_EPLB", "1") != "0"
        self._extra_per_rank = max(0, _env_int("DSV4_PPU_GC_MOE_EPLB_EXTRA_PER_RANK", 2))
        self._init_step = max(1, _env_int("DSV4_PPU_GC_MOE_EPLB_INIT_STEP", 4))
        self._wait_poll_steps = max(1, _env_int("DSV4_PPU_GC_MOE_EPLB_WAIT_POLL", 8))
        self._collect_steps = max(4, _env_int("DSV4_PPU_GC_MOE_EPLB_COLLECT_STEPS", 8))
        self._regime_poll_steps = max(16, _env_int("DSV4_PPU_GC_MOE_EPLB_REGIME_POLL", 64))
        self._steady_interval = max(256, _env_int("DSV4_PPU_GC_MOE_EPLB_INTERVAL", 4096))
        self._split_threshold = _env_float("DSV4_PPU_GC_MOE_EPLB_SPLIT_THRESHOLD", 32.0)
        self._min_gain_ratio = _env_float("DSV4_PPU_GC_MOE_EPLB_MIN_GAIN", 0.05)
        self._steady_min_gain_ratio = _env_float("DSV4_PPU_GC_MOE_EPLB_STEADY_MIN_GAIN", 0.12)
        self._min_active_rate = _env_float("DSV4_PPU_GC_MOE_EPLB_MIN_ACTIVE_RATE", 1536.0)

        self._layers: List[PpuEplbLayerState] = []
        self._ep_size = 8
        self._ep_rank = 0
        self._device: Optional[torch.device] = None
        self._p2p_warmed = False
        self._inv_checked = False

        self._step = 0
        self._phase = self._PHASE_INIT
        self._next_action_step = self._init_step
        self._last_routes_per_step = 0.0
        self._deployed_rate = 0.0
        self._steady_start_step = 0
        self._last_poll_step = 0
        self._last_l0_sum = 0
        self._prev_poll_rate = 0.0

    def disable(self) -> None:
        self._enabled = False

    def enabled_for(self, cfg) -> bool:
        return (
            self._enabled
            and bool(getattr(cfg, "is_decode_role", True))
            and int(cfg.ep_size) == 8
            and int(cfg.tp_size) == 1
            and int(cfg.n_routed_experts) == 256
            and (int(cfg.n_routed_experts) // int(cfg.ep_size) + self._extra_per_rank) <= 64
        )

    def slots_per_rank(self, cfg) -> int:
        base = int(cfg.n_routed_experts) // int(cfg.ep_size)
        return base + (self._extra_per_rank if self.enabled_for(cfg) else 0)

    def num_physical_experts(self, cfg) -> int:
        return self.slots_per_rank(cfg) * int(cfg.ep_size)

    def register_layer(self, cfg, strategy, gate) -> Optional[PpuEplbLayerState]:
        if not self.enabled_for(cfg):
            return None
        w13 = getattr(strategy, "_w13", None)
        if w13 is None or w13.is_meta or not w13.is_cuda:
            return None
        device = w13.device
        slots = self.slots_per_rank(cfg)
        state = PpuEplbLayerState(
            layer_id=cfg.layer_id,
            e_log=cfg.n_routed_experts,
            ep_size=cfg.ep_size,
            ep_rank=cfg.ep_rank,
            slots_per_rank=slots,
            strategy=strategy,
            device=device,
        )
        self._layers.append(state)
        self._ep_size = int(cfg.ep_size)
        self._ep_rank = int(cfg.ep_rank)
        self._device = device
        if hasattr(gate, "bind_eplb"):
            gate.bind_eplb(
                ep_rank=cfg.ep_rank,
                to_physical_map=state.to_physical_map,
                logical_count=state.logical_count,
            )
        if hasattr(strategy, "bind_eplb"):
            strategy.bind_eplb(state)
        return state

    def on_decode_step_done(self) -> None:
        """Called strictly serially on engine main thread after CUDA Graph replay.

        Hot path (255/256 steps): 2 integer ops, 0 GPU kernels, 0 Host syncs.
        """
        if not self._enabled or not self._layers:
            return
        self._step += 1
        if self._step < self._next_action_step:
            return
        if not dist.is_initialized() or dist.group.WORLD is None:
            self._next_action_step = self._step + self._steady_interval
            return
        self._run_phase_transition()

    def _warm_p2p_once(self, group) -> None:
        if self._p2p_warmed or self._device is None:
            return
        dummy = torch.zeros((16,), dtype=torch.uint8, device=self._device)
        ops = []
        for peer in range(self._ep_size):
            if peer != self._ep_rank:
                ops.append(dist.P2POp(dist.isend, dummy, peer, group=group))
                ops.append(dist.P2POp(dist.irecv, torch.empty_like(dummy), peer, group=group))
        if ops:
            for req in dist.batch_isend_irecv(ops):
                req.wait()
        self._p2p_warmed = True

    def _check_inv_alignment_once(self, group) -> None:
        if self._inv_checked or self._device is None:
            return
        local_inv = torch.tensor(
            [[float(s.strategy._inv13), float(s.strategy._inv2)] for s in self._layers],
            dtype=torch.float32,
            device=self._device,
        )
        gathered = [torch.empty_like(local_inv) for _ in range(self._ep_size)]
        dist.all_gather(gathered, local_inv, group=group)
        stacked = torch.stack(gathered, dim=0).cpu()  # [EP, L, 2]
        for idx, state in enumerate(self._layers):
            ref = stacked[0, idx]
            state.inv_aligned = bool((stacked[:, idx] == ref).all().item())
        self._inv_checked = True

    def _zero_all_stats(self) -> None:
        for state in self._layers:
            state.stats.zero_()

    def _run_phase_transition(self) -> None:
        group = dist.group.WORLD
        device = self._device
        assert device is not None
        # Ensure the just-replayed CUDA Graph has 100% finished on the main stream
        # before reading stats or touching any captured weight/routing buffer.
        torch.cuda.current_stream(device).synchronize()

        if self._phase == self._PHASE_INIT:
            # Discard capture/warmup stats, verify W4A8 inv alignment, warm P2P channels once.
            self._zero_all_stats()
            self._check_inv_alignment_once(group)
            self._warm_p2p_once(group)
            torch.cuda.current_stream(device).synchronize()
            dist.barrier(group)
            self._phase = self._PHASE_WAIT
            self._next_action_step = self._step + self._wait_poll_steps
            return

        if self._phase == self._PHASE_WAIT:
            # Lightweight 8-byte global check on layer 0 stats sum
            s0 = self._layers[0].stats.to(torch.int64).sum().reshape(1)
            dist.all_reduce(s0, op=dist.ReduceOp.SUM, group=group)
            cur_rate = float(int(s0.item())) / float(self._wait_poll_steps)
            self._zero_all_stats()
            if cur_rate < self._min_active_rate:
                # Below high-load floor (idle, Cold 32K, GSM8K, tail-drain): keep existing bijection.
                self._prev_poll_rate = 0.0
                self._next_action_step = self._step + self._wait_poll_steps
                return
            if (
                self._prev_poll_rate <= 0.0
                or abs(cur_rate - self._prev_poll_rate) > 0.02 * cur_rate
            ):
                # Ramp-up still moving: require 2 consecutive polls within <=8% before COLLECT.
                self._prev_poll_rate = cur_rate
                self._next_action_step = self._step + self._wait_poll_steps
                return
            # Plateau confirmed! If already deployed for this concurrency (within 20%), skip swap.
            self._prev_poll_rate = 0.0
            if (
                self._deployed_rate > 0.0
                and abs(cur_rate - self._deployed_rate) <= 0.20 * self._deployed_rate
            ):
                self._phase = self._PHASE_STEADY
                self._steady_start_step = self._step
                self._last_poll_step = self._step
                self._last_l0_sum = 0
                self._next_action_step = self._step + self._regime_poll_steps
                return
            torch.cuda.current_stream(device).synchronize()
            self._phase = self._PHASE_COLLECT
            self._next_action_step = self._step + self._collect_steps
            return

        # Lightweight 8-byte regime-shift poll during STEADY: zero swaps on drain/idle/GSM8K.
        if (
            self._phase == self._PHASE_STEADY
            and (self._step - self._steady_start_step) < self._steady_interval
        ):
            s0 = self._layers[0].stats.to(torch.int64).sum().reshape(1)
            dist.all_reduce(s0, op=dist.ReduceOp.SUM, group=group)
            cur_l0_sum = int(s0.item())
            delta_l0 = cur_l0_sum - self._last_l0_sum
            poll_span = max(1, self._step - self._last_poll_step)
            self._last_l0_sum = cur_l0_sum
            self._last_poll_step = self._step
            cur_rate = float(delta_l0) / float(poll_span)
            if cur_rate < self._min_active_rate:
                # Idle/low-load/tail-drain: keep current bijection and return to WAIT.
                self._zero_all_stats()
                self._prev_poll_rate = 0.0
                self._phase = self._PHASE_WAIT
                self._next_action_step = self._step + self._wait_poll_steps
                return
            if (
                self._deployed_rate > 0.0
                and cur_rate > 1.20 * self._deployed_rate
            ):
                # Genuine high-load step-up: debounce plateau in WAIT before COLLECT.
                self._zero_all_stats()
                self._prev_poll_rate = cur_rate
                self._phase = self._PHASE_WAIT
                self._next_action_step = self._step + self._wait_poll_steps
                return
            # Steady or draining (cur_rate <= 1.20 * _deployed_rate): zero swaps!
            self._next_action_step = min(
                self._step + self._regime_poll_steps,
                self._steady_start_step + self._steady_interval,
            )
            return

        # COLLECT or STEADY (>= _steady_interval): gather all layers' physical stats in one batched collective
        window_steps = (
            self._collect_steps
            if self._phase == self._PHASE_COLLECT
            else max(1, self._step - self._steady_start_step)
        )
        t0 = time.perf_counter()
        local_stats = torch.stack([s.stats for s in self._layers], dim=0).contiguous()  # [L, slots]
        gathered_stats = [torch.empty_like(local_stats) for _ in range(self._ep_size)]
        dist.all_gather(gathered_stats, local_stats, group=group)
        # [L, EP * slots] on CPU
        all_phy_stats = torch.stack(gathered_stats, dim=1).reshape(len(self._layers), -1).cpu()
        self._zero_all_stats()

        total_routes_l0 = int(all_phy_stats[0].sum().item())
        routes_per_step = total_routes_l0 / float(window_steps)
        if routes_per_step < self._min_active_rate:
            self._prev_poll_rate = 0.0
            self._phase = self._PHASE_WAIT
            self._next_action_step = self._step + self._wait_poll_steps
            return

        if (
            self._phase == self._PHASE_STEADY
            and self._deployed_rate > 0.0
            and routes_per_step < 0.80 * self._deployed_rate
        ):
            # Ignore drain at steady interval boundary; keep deployed bijection.
            self._steady_start_step = self._step
            self._last_poll_step = self._step
            self._last_l0_sum = 0
            self._next_action_step = self._step + self._regime_poll_steps
            return
        if (
            self._phase == self._PHASE_STEADY
            and self._deployed_rate > 0.0
            and routes_per_step > 1.20 * self._deployed_rate
        ):
            self._prev_poll_rate = routes_per_step
            self._phase = self._PHASE_WAIT
            self._next_action_step = self._step + self._wait_poll_steps
            return

        self._last_routes_per_step = routes_per_step
        denom = float(window_steps)
        plans = []
        for idx, state in enumerate(self._layers):
            if not state.inv_aligned:
                continue
            phy_counts = all_phy_stats[idx].tolist()
            avg_rows = [0.0] * state.e_log
            for phy_id, (log_id, act) in enumerate(zip(state.phy2log, state.active_mask)):
                if act and 0 <= log_id < state.e_log:
                    avg_rows[log_id] += phy_counts[phy_id] / denom
            cur_max = evaluate_layout_max_cost(
                avg_rows, state.phy2log, state.active_mask, state.ep_size, state.slots_per_rank
            )
            new_phy2log, new_active, moved = plan_eplb_sticky(
                avg_rows,
                state.phy2log,
                state.active_mask,
                ep_size=state.ep_size,
                slots_per_rank=state.slots_per_rank,
                split_threshold=self._split_threshold,
            )
            if moved == 0:
                continue
            new_max = evaluate_layout_max_cost(
                avg_rows, new_phy2log, new_active, state.ep_size, state.slots_per_rank
            )
            is_steady_replan = self._phase == self._PHASE_STEADY
            gain_ok = (
                new_max <= (1.0 - self._steady_min_gain_ratio) * cur_max
                if is_steady_replan
                else (
                    new_max <= (1.0 - self._min_gain_ratio) * cur_max
                    or (cur_max - new_max) >= 1.5
                )
            )
            if gain_ok:
                map_cpu, cnt_cpu = build_to_physical_map(new_phy2log, new_active, state.e_log, DUP_MAX)
                plans.append((state, new_phy2log, new_active, map_cpu, cnt_cpu, moved, cur_max, new_max))

        t_plan_ms = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        total_moved = 0
        for state, new_phy2log, new_active, map_cpu, cnt_cpu, moved, _, _ in plans:
            swap_weights_in_place_minimal(
                state.strategy._w13,
                state.strategy._w2,
                state.phy2log,
                state.active_mask,
                new_phy2log,
                new_active,
                self._ep_rank,
                group,
            )
            state.to_physical_map.copy_(map_cpu.to(device=device, non_blocking=True))
            state.logical_count.copy_(cnt_cpu.to(device=device, non_blocking=True))
            state.phy2log = new_phy2log
            state.active_mask = new_active
            total_moved += moved

        if plans:
            torch.cuda.current_stream(device).synchronize()
            dist.barrier(group)
        t_swap_ms = (time.perf_counter() - t1) * 1000.0

        if self._ep_rank == 0:
            avg_active = sum(sum(1 for a in s.active_mask if a) for s in self._layers) / len(self._layers)
            logging.info(
                "[ppu-gc-moe-eplb] step=%d phase=%s routes_per_step=%.1f updated=%d/%d "
                "moved_slots=%d active_phy_avg=%.1f/%d plan=%.1fms swap=%.1fms",
                self._step,
                self._phase,
                routes_per_step,
                len(plans),
                len(self._layers),
                total_moved,
                avg_active,
                self._layers[0].e_phy,
                t_plan_ms,
                t_swap_ms,
            )

        self._deployed_rate = routes_per_step
        self._phase = self._PHASE_STEADY
        self._steady_start_step = self._step
        self._last_poll_step = self._step
        self._last_l0_sum = 0
        self._next_action_step = self._step + self._regime_poll_steps
