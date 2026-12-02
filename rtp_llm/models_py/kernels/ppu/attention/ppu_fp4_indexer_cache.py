"""Translate RTP native block resources into SG FP4 Indexer contracts."""

import torch
import triton
import triton.language as tl

# One C4 page holds four ring entries.  The cache spec sizes the ring as
# ``window + gen_num_per_cycle`` rounded up to a whole page, so a compliant ring
# is page aligned and at least the two-page window: 12 for MTP2 (gamma=2), 16
# for DSpARK (gamma=5).  Anything else means the pool and the plan disagree.
C4_RING_MIN_ENTRIES = 8


def _c4_ring_ok(state_entries) -> bool:
    return state_entries >= C4_RING_MIN_ENTRIES and state_entries % 4 == 0


@triton.jit
def _plans(
    POS,
    REQ,
    START,
    STATE_SLOTS,
    KV_SLOTS,
    BT,
    C,
    W,
    OUT,
    N: tl.constexpr,
    BT_STRIDE: tl.constexpr,
    MAX_BLOCKS: tl.constexpr,
    TOKENS_PER_BLOCK: tl.constexpr,
    STATE_ENTRIES: tl.constexpr,
    VARLEN: tl.constexpr,
    SEQ_START: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = i < N
    pos = tl.load(POS + i, live, 0).to(tl.int32)
    req = tl.load(REQ + i, live, 0).to(tl.int32)
    if VARLEN:
        start = tl.load(START + req, live, 0).to(tl.int32)
    else:
        start = tl.full((BLOCK,), SEQ_START, tl.int32)
    seq_len = pos + 1
    valid = live & (seq_len % 4 == 0)
    slots = tl.load(KV_SLOTS + i, live, -1).to(tl.int32)
    valid = valid & (slots >= 0)
    buffer_len = tl.minimum(tl.maximum(start - (seq_len - 8), 0), 8)
    for part in tl.static_range(2):
        window = seq_len - 8 + part * 4
        logical = (window // TOKENS_PER_BLOCK) % MAX_BLOCKS
        need = valid & (window >= 0) & (buffer_len > part * 4)
        physical = tl.load(
            BT + req * BT_STRIDE + logical, need & (logical < MAX_BLOCKS), 0
        ).to(tl.int32)
        page = physical * (STATE_ENTRIES // 4) + ((window % STATE_ENTRIES) // 4)
        tl.store(C + i * 4 + 2 + part, tl.where(need, page, 0), live)
    tl.store(C + i * 4, tl.where(valid, seq_len, -1), live)
    tl.store(C + i * 4 + 1, i | (buffer_len << 28), live)
    state_slot = tl.load(STATE_SLOTS + i, live, -1).to(tl.int32)
    tl.store(W + i * 2, tl.where(state_slot >= 0, i, -1), live)
    tl.store(W + i * 2 + 1, state_slot, live)
    tl.store(OUT + i, slots, live)


def build_plans(meta, state_bt, state_entries, state_tokens, seq_start):
    n = meta.positions.numel()
    if (
        n > (1 << 28)
        or not _c4_ring_ok(state_entries)
        or state_tokens <= 0
        or state_tokens % 4
    ):
        raise ValueError(
            "SG C4 plans require <=2^28 rows and a page-aligned C4 ring >= 8 entries"
        )
    if state_bt.ndim != 2 or state_bt.shape[1] == 0:
        raise ValueError("SG C4 plans require a nonempty state block table")
    varlen = meta.is_batched and meta.seq_start_per_req is not None
    if seq_start is None and not varlen:
        raise ValueError("FP4 Indexer decode is not qualified")
    c = torch.empty((n, 4), dtype=torch.int32, device=meta.positions.device)
    w = torch.empty((n, 2), dtype=torch.int32, device=meta.positions.device)
    slots = torch.empty((n,), dtype=torch.int32, device=meta.positions.device)
    if n:
        _plans[(triton.cdiv(n, 128),)](
            meta.positions,
            meta.b_idx,
            meta.seq_start_per_req if varlen else meta.positions,
            meta.state_slots,
            meta.kv_slots,
            state_bt,
            c,
            w,
            slots,
            n,
            state_bt.stride(0),
            state_bt.shape[1],
            state_tokens,
            state_entries,
            varlen,
            int(seq_start or 0),
            128,
        )
    return c.view(torch.uint8), w.view(torch.uint8), slots


@triton.jit
def _decode_plans(
    POS,
    REQ,
    STATE_SLOTS,
    KV_SLOTS,
    BT,
    PLAN,
    OUT,
    N: tl.constexpr,
    BT_STRIDE: tl.constexpr,
    MAX_BLOCKS: tl.constexpr,
    TOKENS_PER_BLOCK: tl.constexpr,
    STATE_ENTRIES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = i < N
    pos = tl.load(POS + i, live, 0).to(tl.int32)
    req = tl.load(REQ + i, live, 0).to(tl.int32)
    write = tl.load(STATE_SLOTS + i, live, -1).to(tl.int32)
    slots = tl.load(KV_SLOTS + i, live, -1).to(tl.int32)
    seq = pos + 1
    active = live & (write >= 0) & (pos >= 0)
    tl.store(PLAN + i * 4, tl.where(active, seq, 1), live)
    tl.store(PLAN + i * 4 + 1, tl.where(active, write, -1), live)
    for part in tl.static_range(2):
        window = seq - 8 + part * 4
        block = (window // TOKENS_PER_BLOCK) % MAX_BLOCKS
        need = active & (seq % 4 == 0) & (window >= 0) & (block < MAX_BLOCKS)
        physical = tl.load(BT + req * BT_STRIDE + block, need, 0).to(tl.int32)
        page = physical * (STATE_ENTRIES // 4) + (window % STATE_ENTRIES) // 4
        tl.store(PLAN + i * 4 + 2 + part, tl.where(need, page, 0), live)
    tl.store(OUT + i, tl.where(active, slots, -1), live)


def build_decode_plan(meta, state_bt, state_entries, state_tokens):
    """Map one token per request onto native Decode/MTP3 C4 state pages."""
    n = meta.positions.numel()
    if not _c4_ring_ok(state_entries) or state_tokens <= 0 or state_tokens % 4:
        raise ValueError(
            "FP4 Decode requires a page-aligned C4 state ring >= 8 entries"
        )
    if state_bt.ndim != 2 or state_bt.shape[1] == 0:
        raise ValueError("FP4 Decode requires a nonempty state block table")
    if (
        meta.b_idx.numel() != n
        or meta.state_slots.numel() != n
        or meta.kv_slots.numel() != n
    ):
        raise ValueError("FP4 Decode metadata row counts differ")
    plan = torch.empty((n, 4), dtype=torch.int32, device=meta.positions.device)
    slots = torch.empty(n, dtype=torch.int32, device=meta.positions.device)
    if n:
        _decode_plans[(triton.cdiv(n, 128),)](
            meta.positions,
            meta.b_idx,
            meta.state_slots,
            meta.kv_slots,
            state_bt,
            plan,
            slots,
            n,
            state_bt.stride(0),
            state_bt.shape[1],
            state_tokens,
            state_entries,
            128,
        )
    return plan.view(torch.uint8), slots


@triton.jit
def _gather(
    CACHE,
    BT,
    CU,
    K,
    SF,
    T: tl.constexpr,
    B: tl.constexpr,
    BT_STRIDE: tl.constexpr,
    EB: tl.constexpr,
    BLOCK: tl.constexpr,
):
    t = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = t < T
    req = tl.full((BLOCK,), 0, tl.int32)
    local = t
    for b in range(B):
        begin = tl.load(CU + b)
        end = tl.load(CU + b + 1)
        here = (t >= begin) & (t < end)
        req = tl.where(here, b, req)
        local = tl.where(here, t - begin, local)
    physical = tl.load(BT + req * BT_STRIDE + local // EB, live, 0)
    slot = local % EB
    d = tl.arange(0, 64)
    payload = tl.load(
        CACHE + physical[:, None] * (EB * 68) + slot[:, None] * 64 + d[None, :],
        live[:, None],
        0,
    )
    tl.store(K + t[:, None] * 64 + d[None, :], payload, live[:, None])
    sfbase = CACHE + physical * (EB * 68) + EB * 64 + slot * 4
    scale = tl.full((BLOCK,), 0, tl.uint32)
    for j in tl.static_range(4):
        byte = tl.load(sfbase + j, live, 0).to(tl.uint32)
        scale = scale | (byte << (8 * j))
    tl.store(SF + t, scale, live)


def gather_k(cache, block_table, cu_kv_seqlens, total, entries):
    if cache.dtype != torch.uint8 or not cache.is_contiguous() or cache.shape[-1] != 68:
        raise ValueError("FP4 gather requires native contiguous 68B cache resources")
    k = torch.empty((total, 64), device=cache.device, dtype=torch.int8)
    sf = torch.empty((total, 1), device=cache.device, dtype=torch.int32)
    if total:
        _gather[(triton.cdiv(total, 16),)](
            cache,
            block_table,
            cu_kv_seqlens,
            k,
            sf,
            total,
            cu_kv_seqlens.numel() - 1,
            block_table.stride(0),
            entries,
            16,
        )
    return k, sf


@triton.jit
def _write_states_kernel(
    SRC,
    DST,
    SLOTS,
    N,
    TOTAL_SLOTS,
    DIM: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64)
    if i >= N:
        return
    slot = tl.load(SLOTS + i).to(tl.int64)
    if slot < 0 or slot >= TOTAL_SLOTS:
        return
    d = tl.arange(0, DIM)
    vals = tl.load(SRC + i * DIM + d)
    tl.store(DST + slot * DIM + d, vals)


def write_states(fused, state_pool, state_slots):
    """Scatter raw fused FP32 [N, 512] rows into local CP-sliced state slots.

    Mirrors ``write_c4_prefill`` without its 4-row page divisibility matcher so
    CP-sliced state pools (e.g. ``local_eb`` = 1 or 2 under CP8) work cleanly
    for any block count. Negative slots are skipped.
    """
    if fused.ndim != 2 or fused.shape[1] != 512 or fused.dtype != torch.float32:
        raise ValueError("FP4 state write requires contiguous FP32 [N, 512] input")
    if (
        state_pool.dtype != torch.float32
        or state_pool.shape[-1] != 512
        or not state_pool.is_contiguous()
    ):
        raise ValueError("FP4 state write requires contiguous FP32 [..., 512] pool")
    n = int(fused.shape[0])
    if state_slots.numel() != n:
        raise ValueError(
            f"FP4 state write slot count {state_slots.numel()} != rows {n}"
        )
    total_slots = int(state_pool.numel() // 512)
    if n == 0 or total_slots == 0:
        return
    fused_c = fused if fused.is_contiguous() else fused.contiguous()
    slots_c = state_slots.reshape(-1)
    if not slots_c.is_contiguous():
        slots_c = slots_c.contiguous()
    _write_states_kernel[(n,)](
        fused_c,
        state_pool.view(-1, 512),
        slots_c,
        n,
        total_slots,
        DIM=512,
    )


@triton.jit(do_not_specialize=["T", "B", "BT_STRIDE", "NUM_CACHE_BLOCKS"])
def _gather_cp_padded(
    CACHE,
    BT,
    PADDED_CU,
    ACTUAL_LENS,
    OUT,
    T,
    B,
    BT_STRIDE,
    NUM_CACHE_BLOCKS,
    EB: tl.constexpr,
    BLOCK: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    live = t < T
    req = tl.full((BLOCK,), 0, tl.int32)
    local = tl.full((BLOCK,), 0, tl.int32)
    for b in range(B):
        begin = tl.load(PADDED_CU + b).to(tl.int64)
        end = tl.load(PADDED_CU + b + 1).to(tl.int64)
        here = (t >= begin) & (t < end)
        req = tl.where(here, b, req)
        local = tl.where(here, (t - begin).to(tl.int32), local)
    actual = tl.load(ACTUAL_LENS + req, live, 0).to(tl.int32)
    valid = live & (local >= 0) & (local < actual)
    col = (local // EB).to(tl.int64)
    in_bt = valid & (col >= 0) & (col < BT_STRIDE)
    safe_col = tl.where(in_bt, col, 0)
    physical = tl.load(
        BT + req.to(tl.int64) * BT_STRIDE + safe_col,
        in_bt,
        -1,
    ).to(tl.int64)
    in_cache = in_bt & (physical >= 0) & (physical < NUM_CACHE_BLOCKS)
    safe_physical = tl.where(in_cache, physical, 0)
    slot = (local % EB).to(tl.int64)
    d = tl.arange(0, 64).to(tl.int64)
    block_bytes = tl.full((), EB * 68, tl.int64)
    payload = tl.load(
        CACHE + safe_physical[:, None] * block_bytes + slot[:, None] * 64 + d[None, :],
        in_cache[:, None],
        0,
    )
    tl.store(OUT + t[:, None] * 68 + d[None, :], payload, live[:, None])
    s = tl.arange(0, 4).to(tl.int64)
    scales = tl.load(
        CACHE + safe_physical[:, None] * block_bytes + EB * 64 + slot[:, None] * 4 + s[None, :],
        in_cache[:, None],
        0,
    )
    tl.store(OUT + t[:, None] * 68 + 64 + s[None, :], scales, live[:, None])


def gather_k_cp_padded(
    cache,
    block_table,
    padded_lens,
    actual_lens,
    total_padded,
    entries,
):
    """Gather rank-owned 68B FP4 indexer K+scale rows into padded [total_padded, 68] uint8.

    Packing the 64B FP4 payload and 4B UE8M0 scales per entry allows a single
    ``uint8`` ``all_gather`` across CP ranks instead of two separate collectives.
    """
    if cache.dtype != torch.uint8 or not cache.is_contiguous() or cache.shape[-1] != 68:
        raise ValueError("FP4 CP gather requires native contiguous 68B cache resources")
    total_padded = int(total_padded)
    out = torch.empty((total_padded, 68), device=cache.device, dtype=torch.uint8)
    if total_padded == 0:
        return out
    padded_i32 = padded_lens.to(device=cache.device, dtype=torch.int32).reshape(-1).contiguous()
    actual_i32 = actual_lens.to(device=cache.device, dtype=torch.int32).reshape(-1).contiguous()
    b = int(padded_i32.numel())
    if actual_i32.numel() != b:
        raise ValueError(
            f"FP4 CP gather length mismatch: padded={b} vs actual={actual_i32.numel()}"
        )
    padded_cu = torch.zeros(b + 1, dtype=torch.int32, device=cache.device)
    padded_cu[1:] = torch.cumsum(padded_i32.to(torch.int64), dim=0).to(torch.int32)
    _gather_cp_padded[(triton.cdiv(total_padded, 16),)](
        cache,
        block_table,
        padded_cu,
        actual_i32,
        out,
        total_padded,
        b,
        int(block_table.stride(0)),
        int(cache.shape[0]),
        int(entries),
        16,
    )
    return out
