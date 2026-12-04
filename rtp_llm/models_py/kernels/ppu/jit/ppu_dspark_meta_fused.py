"""Native HGGC fused metadata & slot kernels for DSpARK Decode (Chain-D D4 + D5)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch

_CUH = ('"' + str(Path(__file__).with_name("ppu_dspark_meta_fused.cuh")) + '"',)
_DRAFT_SWA_CACHE: dict[tuple, Any] = {}
_COPY_BT_CACHE: dict[str, Any] = {}
_MEGA_META_CACHE: dict[str, Any] = {}

_DRAFT_SWA_TEMPLATE = """
if (batch_size > 0 && gamma > 0 && topk > 0) {
  ppu_dspark_meta_fused::dspark_draft_swa_slots_and_indices_kernel<{BT_T}, {PREF_T}, {ACT_T}, {POS_T}>
      <<<batch_size, 128, 0, stream>>>(
          prefix_lengths, active_requests, query_positions, block_table,
          out_query_slots, out_global_indices, out_topk_length,
          batch_size, gamma, window, topk,
          entries_per_block, tokens_per_block,
          bt_rows, bt_cols, bt_stride0, bt_stride1
      );
}
"""

_COPY_BT_TEMPLATE = """
if (count > 0 && max_dst_rows > 0 && max_cols_all > 0) {
  ppu_dspark_meta_fused::PoolBtCopyPack pack{};
  pack.count = count;
  pack.bs = bs;
  pack.items[0] = {src0, dst0, nr0, nc0, mc0, ss0, ds0, dr0, sc0, dc0};
  pack.items[1] = {src1, dst1, nr1, nc1, mc1, ss1, ds1, dr1, sc1, dc1};
  pack.items[2] = {src2, dst2, nr2, nc2, mc2, ss2, ds2, dr2, sc2, dc2};
  pack.items[3] = {src3, dst3, nr3, nc3, mc3, ss3, ds3, dr3, sc3, dc3};
  pack.items[4] = {src4, dst4, nr4, nc4, mc4, ss4, ds4, dr4, sc4, dc4};
  pack.items[5] = {src5, dst5, nr5, nc5, mc5, ss5, ds5, dr5, sc5, dc5};
  pack.items[6] = {src6, dst6, nr6, nc6, mc6, ss6, ds6, dr6, sc6, dc6};
  pack.items[7] = {src7, dst7, nr7, nc7, mc7, ss7, ds7, dr7, sc7, dc7};
  dim3 grid(max_dst_rows, (max_cols_all + 127) / 128, count);
  ppu_dspark_meta_fused::ppu_copy_pool_block_tables_all_kernel<<<grid, 128, 0, stream>>>(pack);
}
"""

_MEGA_META_TEMPLATE = """
if (bs > 0 && q_len > 0) {
  ppu_dspark_meta_fused::DecodeMetaMegaArgs a{};
  a.raw_sp_i32 = raw_sp_is_i64 ? nullptr : reinterpret_cast<const int32_t*>(raw_sp_ptr);
  a.raw_sp_i64 = raw_sp_is_i64 ? reinterpret_cast<const int64_t*>(raw_sp_ptr) : nullptr;
  a.raw_sp_is_i64 = raw_sp_is_i64;
  a.max_start = max_start;

  a.bs = bs;
  a.q_len = q_len;
  a.window_size = window_size;
  a.index_topk = index_topk;
  a.hca_dense_width = hca_dense_width;
  a.stride_cmp_4 = stride_cmp_4;
  a.stride_cmp_128 = stride_cmp_128;
  a.full_width = full_width;
  a.has_cmp_4 = has_cmp_4;
  a.has_cmp_128 = has_cmp_128;

  a.start_pos_out = start_pos_out;
  a.decode_seq_start_out = has_decode_seq_start ? decode_seq_start_out : nullptr;
  a.pos_ids_out = pos_ids_out;
  a.pos_ids_long_out = has_pos_ids_long ? pos_ids_long_out : nullptr;
  a.topk_buf_cmp_out = has_topk_buf_cmp ? topk_buf_cmp_out : nullptr;
  a.topk_buf_cmp_k = topk_buf_cmp_k;
  a.slot_swa_out = slot_swa_out;
  a.topk_window_out = topk_window_out;
  a.swa_abs_idx_out = swa_abs_idx_out;
  a.swa_topk_len_out = has_swa_topk_len ? swa_topk_len_out : nullptr;

  a.cmp_len_4_out = has_cmp_4 ? cmp_len_4_out : nullptr;
  a.cmp_len_pt_4_out = has_cmp_4 ? cmp_len_pt_4_out : nullptr;
  a.slot_cmp_4_out = has_cmp_4 ? slot_cmp_4_out : nullptr;
  a.tt_4_out = has_cmp_4 ? tt_4_out : nullptr;
  a.cmp_topk_len_4_out = (has_cmp_4 && has_cmp_topk_len_4) ? cmp_topk_len_4_out : nullptr;

  a.cmp_len_128_out = has_cmp_128 ? cmp_len_128_out : nullptr;
  a.cmp_len_pt_128_out = has_cmp_128 ? cmp_len_pt_128_out : nullptr;
  a.slot_cmp_128_out = has_cmp_128 ? slot_cmp_128_out : nullptr;
  a.tt_128_out = has_cmp_128 ? tt_128_out : nullptr;
  a.cmp_topk_len_128_out = (has_cmp_128 && has_cmp_topk_len_128) ? cmp_topk_len_128_out : nullptr;

  a.bt_swa = has_bt_swa ? bt_swa : nullptr;
  a.bt_swa_stride0 = bt_swa_stride0;
  a.bt_swa_cols = bt_swa_cols;
  a.swa_e = swa_e;
  a.swa_tpb = swa_tpb;
  a.pool_slot_swa_out = has_pool_slot_swa ? pool_slot_swa_out : nullptr;
  a.swa_global_slots_out = has_swa_global_slots ? swa_global_slots_out : nullptr;

  a.bt_csa = has_bt_csa ? bt_csa : nullptr;
  a.bt_csa_stride0 = bt_csa_stride0;
  a.bt_csa_cols = bt_csa_cols;
  a.csa_e = csa_e;
  a.csa_tpb = csa_tpb;
  a.pool_slot_csa_out = has_pool_slot_csa ? pool_slot_csa_out : nullptr;

  a.bt_idx = has_bt_idx ? bt_idx : nullptr;
  a.bt_idx_stride0 = bt_idx_stride0;
  a.bt_idx_cols = bt_idx_cols;
  a.idx_e = idx_e;
  a.idx_tpb = idx_tpb;
  a.pool_slot_idx_out = has_pool_slot_idx ? pool_slot_idx_out : nullptr;

  a.bt_hca = has_bt_hca ? bt_hca : nullptr;
  a.bt_hca_stride0 = bt_hca_stride0;
  a.bt_hca_cols = bt_hca_cols;
  a.hca_e = hca_e;
  a.hca_tpb = hca_tpb;
  a.pool_slot_hca_out = has_pool_slot_hca ? pool_slot_hca_out : nullptr;
  a.hca_cmp_global_slots_out = has_hca_global_slots ? hca_cmp_global_slots_out : nullptr;

  a.num_state_pools = num_state_pools;
  a.state_pools[0] = {st0_i64 ? nullptr : reinterpret_cast<const int32_t*>(st0_bt), st0_i64 ? reinterpret_cast<const int64_t*>(st0_bt) : nullptr, st0_out, st0_s0, st0_s1, st0_cols, st0_e, st0_tpb, st0_i64};
  a.state_pools[1] = {st1_i64 ? nullptr : reinterpret_cast<const int32_t*>(st1_bt), st1_i64 ? reinterpret_cast<const int64_t*>(st1_bt) : nullptr, st1_out, st1_s0, st1_s1, st1_cols, st1_e, st1_tpb, st1_i64};
  a.state_pools[2] = {st2_i64 ? nullptr : reinterpret_cast<const int32_t*>(st2_bt), st2_i64 ? reinterpret_cast<const int64_t*>(st2_bt) : nullptr, st2_out, st2_s0, st2_s1, st2_cols, st2_e, st2_tpb, st2_i64};
  a.state_pools[3] = {st3_i64 ? nullptr : reinterpret_cast<const int32_t*>(st3_bt), st3_i64 ? reinterpret_cast<const int64_t*>(st3_bt) : nullptr, st3_out, st3_s0, st3_s1, st3_cols, st3_e, st3_tpb, st3_i64};

  ppu_dspark_meta_fused::ppu_update_decode_meta_mega_kernel<<<bs * q_len, 256, 0, stream>>>(a);
}
"""

_DTYPE_CPP = {
    torch.int32: "int32_t",
    torch.int64: "int64_t",
    torch.uint8: "uint8_t",
    torch.bool: "uint8_t",
}


def _norm_act_tensor(t: torch.Tensor) -> Tuple[torch.Tensor, torch.dtype]:
    if t.dtype == torch.bool:
        return t.view(torch.uint8), torch.uint8
    return t, t.dtype


def _get_draft_swa_rt(bt_dt, pref_dt, act_dt, pos_dt):
    key = (bt_dt, pref_dt, act_dt, pos_dt)
    rt = _DRAFT_SWA_CACHE.get(key)
    if rt is not None:
        return rt
    if torch.cuda.is_current_stream_capturing():
        return None
    from rtp_llm.models_py.kernels.ppu.jit.ppu_jit_compiler import compile_and_load

    rt = compile_and_load(
        name=f"rtp_dsv4_dspark_draft_swa_{_DTYPE_CPP[bt_dt]}_{_DTYPE_CPP[pref_dt]}_{_DTYPE_CPP[act_dt]}_{_DTYPE_CPP[pos_dt]}_v1",
        keys={
            "BT_T": _DTYPE_CPP[bt_dt],
            "PREF_T": _DTYPE_CPP[pref_dt],
            "ACT_T": _DTYPE_CPP[act_dt],
            "POS_T": _DTYPE_CPP[pos_dt],
        },
        includes=_CUH,
        arg_defs=(
            ("prefix_lengths", pref_dt),
            ("active_requests", act_dt),
            ("query_positions", pos_dt),
            ("block_table", bt_dt),
            ("out_query_slots", torch.int64),
            ("out_global_indices", torch.int32),
            ("out_topk_length", torch.int32),
            ("batch_size", int),
            ("gamma", int),
            ("window", int),
            ("topk", int),
            ("entries_per_block", int),
            ("tokens_per_block", int),
            ("bt_rows", int),
            ("bt_cols", int),
            ("bt_stride0", int),
            ("bt_stride1", int),
            ("stream", torch.cuda.Stream),
        ),
        template=_DRAFT_SWA_TEMPLATE,
        compiler="hgcc",
    )
    _DRAFT_SWA_CACHE[key] = rt
    return rt


def try_dspark_draft_swa_slots_and_indices(
    prefix_lengths: torch.Tensor,
    active_requests: torch.Tensor,
    query_positions: torch.Tensor,
    block_table: torch.Tensor,
    *,
    gamma: int,
    window: int,
    entries_per_block: int,
    tokens_per_block: int,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Single-kernel replacement for Chain-D Segment D4 (~41 ATen kernels -> 1)."""
    if os.environ.get("DSV4_PPU_FUSED_DSPARK_DRAFT_META", "1").strip().lower() in (
        "0", "false", "off"
    ):
        return None
    act_t, act_dt = _norm_act_tensor(active_requests)
    qpos_flat = query_positions.reshape(-1)
    if not (
        prefix_lengths.is_cuda
        and act_t.is_cuda
        and qpos_flat.is_cuda
        and block_table.is_cuda
        and prefix_lengths.is_contiguous()
        and act_t.is_contiguous()
        and qpos_flat.is_contiguous()
        and block_table.ndim == 2
        and block_table.dtype in (torch.int32, torch.int64)
        and prefix_lengths.dtype in (torch.int32, torch.int64)
        and act_dt in (torch.int32, torch.int64, torch.uint8)
        and qpos_flat.dtype in (torch.int32, torch.int64)
        and entries_per_block > 0
        and tokens_per_block > 0
    ):
        return None
    batch_size = int(prefix_lengths.numel())
    topk = ((int(window) + int(gamma) + 127) // 128) * 128
    if batch_size <= 0 or qpos_flat.numel() != batch_size * gamma:
        return None
    rt = _get_draft_swa_rt(block_table.dtype, prefix_lengths.dtype, act_dt, qpos_flat.dtype)
    if rt is None:
        return None
    device = prefix_lengths.device
    query_slots = torch.empty((batch_size * gamma,), dtype=torch.int64, device=device)
    global_indices = torch.empty((batch_size, gamma, topk), dtype=torch.int32, device=device)
    topk_length = torch.empty((batch_size,), dtype=torch.int32, device=device)
    rt(
        prefix_lengths,
        act_t,
        qpos_flat,
        block_table,
        query_slots,
        global_indices,
        topk_length,
        batch_size,
        int(gamma),
        int(window),
        topk,
        int(entries_per_block),
        int(tokens_per_block),
        int(block_table.shape[0]),
        int(block_table.shape[1]),
        int(block_table.stride(0)),
        int(block_table.stride(1)),
        torch.cuda.current_stream(device),
    )
    return query_slots, global_indices, topk_length


def _get_copy_bt_rt():
    rt = _COPY_BT_CACHE.get("k")
    if rt is not None:
        return rt
    if torch.cuda.is_current_stream_capturing():
        return None
    from rtp_llm.models_py.kernels.ppu.jit.ppu_jit_compiler import compile_and_load

    arg_defs = []
    for i in range(8):
        arg_defs.extend([(f"src{i}", torch.int32), (f"dst{i}", torch.int32)])
    for i in range(8):
        for nm in ("nr", "nc", "mc", "ss", "ds", "dr", "sc", "dc"):
            arg_defs.append((f"{nm}{i}", int))
    arg_defs.extend(
        [
            ("count", int),
            ("bs", int),
            ("max_dst_rows", int),
            ("max_cols_all", int),
            ("stream", torch.cuda.Stream),
        ]
    )
    rt = compile_and_load(
        name="rtp_dsv4_copy_pool_bt_all8_v1",
        keys={},
        includes=_CUH,
        arg_defs=tuple(arg_defs),
        template=_COPY_BT_TEMPLATE,
        compiler="hgcc",
    )
    _COPY_BT_CACHE["k"] = rt
    return rt


def _get_mega_meta_rt():
    rt = _MEGA_META_CACHE.get("k")
    if rt is not None:
        return rt
    if torch.cuda.is_current_stream_capturing():
        return None
    from rtp_llm.models_py.kernels.ppu.jit.ppu_jit_compiler import compile_and_load

    arg_defs = [
        ("raw_sp_ptr", torch.float8_e4m3fn),
        ("raw_sp_is_i64", int),
        ("max_start", int),
        ("bs", int),
        ("q_len", int),
        ("window_size", int),
        ("index_topk", int),
        ("hca_dense_width", int),
        ("stride_cmp_4", int),
        ("stride_cmp_128", int),
        ("full_width", int),
        ("has_cmp_4", int),
        ("has_cmp_128", int),
        ("start_pos_out", torch.int32),
        ("has_decode_seq_start", int),
        ("decode_seq_start_out", torch.int64),
        ("pos_ids_out", torch.int32),
        ("has_pos_ids_long", int),
        ("pos_ids_long_out", torch.int64),
        ("has_topk_buf_cmp", int),
        ("topk_buf_cmp_out", torch.int32),
        ("topk_buf_cmp_k", int),
        ("slot_swa_out", torch.int32),
        ("topk_window_out", torch.int32),
        ("swa_abs_idx_out", torch.int32),
        ("has_swa_topk_len", int),
        ("swa_topk_len_out", torch.int32),
        ("cmp_len_4_out", torch.int32),
        ("cmp_len_pt_4_out", torch.int32),
        ("slot_cmp_4_out", torch.int32),
        ("tt_4_out", torch.int32),
        ("has_cmp_topk_len_4", int),
        ("cmp_topk_len_4_out", torch.int32),
        ("cmp_len_128_out", torch.int32),
        ("cmp_len_pt_128_out", torch.int32),
        ("slot_cmp_128_out", torch.int32),
        ("tt_128_out", torch.int32),
        ("has_cmp_topk_len_128", int),
        ("cmp_topk_len_128_out", torch.int32),
        ("has_bt_swa", int),
        ("bt_swa", torch.int32),
        ("bt_swa_stride0", int),
        ("bt_swa_cols", int),
        ("swa_e", int),
        ("swa_tpb", int),
        ("has_pool_slot_swa", int),
        ("pool_slot_swa_out", torch.int64),
        ("has_swa_global_slots", int),
        ("swa_global_slots_out", torch.int32),
        ("has_bt_csa", int),
        ("bt_csa", torch.int32),
        ("bt_csa_stride0", int),
        ("bt_csa_cols", int),
        ("csa_e", int),
        ("csa_tpb", int),
        ("has_pool_slot_csa", int),
        ("pool_slot_csa_out", torch.int64),
        ("has_bt_idx", int),
        ("bt_idx", torch.int32),
        ("bt_idx_stride0", int),
        ("bt_idx_cols", int),
        ("idx_e", int),
        ("idx_tpb", int),
        ("has_pool_slot_idx", int),
        ("pool_slot_idx_out", torch.int64),
        ("has_bt_hca", int),
        ("bt_hca", torch.int32),
        ("bt_hca_stride0", int),
        ("bt_hca_cols", int),
        ("hca_e", int),
        ("hca_tpb", int),
        ("has_pool_slot_hca", int),
        ("pool_slot_hca_out", torch.int64),
        ("has_hca_global_slots", int),
        ("hca_cmp_global_slots_out", torch.int32),
        ("num_state_pools", int),
    ]
    for i in range(4):
        arg_defs.extend(
            [
                (f"st{i}_bt", torch.float8_e4m3fn),
                (f"st{i}_out", torch.int64),
                (f"st{i}_s0", int),
                (f"st{i}_s1", int),
                (f"st{i}_cols", int),
                (f"st{i}_e", int),
                (f"st{i}_tpb", int),
                (f"st{i}_i64", int),
            ]
        )
    arg_defs.append(("stream", torch.cuda.Stream))
    rt = compile_and_load(
        name="rtp_dsv4_update_decode_meta_mega_v1",
        keys={},
        includes=_CUH,
        arg_defs=tuple(arg_defs),
        template=_MEGA_META_TEMPLATE,
        compiler="hgcc",
    )
    _MEGA_META_CACHE["k"] = rt
    return rt


def prewarm_dspark_meta_runtimes() -> None:
    try:
        _get_copy_bt_rt()
        _get_mega_meta_rt()
        for pref_dt in (torch.int32, torch.int64):
            for act_dt in (torch.uint8, torch.int32):
                _get_draft_swa_rt(torch.int32, pref_dt, act_dt, torch.int32)
                _get_draft_swa_rt(torch.int32, pref_dt, act_dt, torch.int64)
    except Exception:
        pass


def try_update_decode_metadata_mega_ppu(
    meta: Any,
    raw_start_pos: torch.Tensor,
    *,
    paged_block_tables: Optional[Dict[str, torch.Tensor]],
    paged_pool_entries_per_block: Optional[Dict[str, int]],
    paged_pool_tokens_per_block: Optional[Dict[str, int]],
    capture_full_width_lengths: bool,
    compressor_state_slot_updater=None,
) -> bool:
    """Two-kernel native HGGC replacement for Chain-D Segment D5 (~37 kernels -> 2)."""
    if os.environ.get("DSV4_PPU_FUSED_DECODE_META_MEGA", "1").strip().lower() in (
        "0", "false", "off"
    ):
        return False
    if compressor_state_slot_updater is not None:
        from rtp_llm.models_py.kernels.ppu.attention.ppu_decode_state_slots import (
            update_compressor_state_slots,
        )

        if compressor_state_slot_updater is not update_compressor_state_slots:
            return False
    if not (
        raw_start_pos.is_cuda
        and raw_start_pos.ndim == 1
        and raw_start_pos.is_contiguous()
        and raw_start_pos.dtype in (torch.int32, torch.int64)
        and meta.start_pos.is_cuda
    ):
        return False
    bs = int(raw_start_pos.shape[0])
    q_len = int(meta.q_len_per_req)
    if bs <= 0 or q_len <= 0:
        return False

    ratios = set(meta.compressed_lens.keys())
    if not ratios.issubset({4, 128}):
        return False
    has_4 = 4 in ratios
    has_128 = 128 in ratios

    if not (
        meta.start_pos.is_contiguous()
        and meta.position_ids.is_contiguous()
        and meta.slot_mapping_swa.is_contiguous()
        and meta.topk_window_idxs.is_contiguous()
        and meta.swa_abs_idx is not None
        and meta.swa_abs_idx.is_contiguous()
        and (meta.decode_seq_start_per_req is None or (meta.decode_seq_start_per_req.dtype == torch.int64 and meta.decode_seq_start_per_req.is_contiguous()))
    ):
        return False

    rt_mega = _get_mega_meta_rt()
    if rt_mega is None:
        return False

    device = meta.start_pos.device
    stream = torch.cuda.current_stream(device)

    has_paged = bool(paged_block_tables and paged_pool_entries_per_block)
    if has_paged:
        from rtp_llm.models_py.modules.dsv4.fp8.decode.decode_attn_metadata import (
            _resolve_paged_pool_tokens_per_block,
            _compressed_domain_tokens_per_block,
        )
        from rtp_llm.models_py.modules.dsv4.kv_cache_utils import (
            CSA_KV,
            HCA_KV,
            INDEXER_KV,
            SWA_KV,
        )

        paged_pool_tokens_per_block = _resolve_paged_pool_tokens_per_block(
            paged_pool_entries_per_block,
            paged_pool_tokens_per_block or meta.paged_pool_tokens_per_block,
        )
        bt_entries = []
        for at, src_bt in paged_block_tables.items():
            dst_bt = meta.pool_block_tables.get(at)
            if dst_bt is None or dst_bt.shape[0] == 0 or dst_bt.shape[1] == 0:
                continue
            if not (
                src_bt.is_cuda
                and dst_bt.is_cuda
                and src_bt.dtype == torch.int32
                and dst_bt.dtype == torch.int32
            ):
                return False
            bt_entries.append(
                (
                    src_bt,
                    dst_bt,
                    min(int(src_bt.shape[0]), int(dst_bt.shape[0])),
                    min(int(src_bt.shape[1]), int(dst_bt.shape[1])),
                    int(dst_bt.shape[1]),
                    int(src_bt.stride(0)),
                    int(dst_bt.stride(0)),
                    int(dst_bt.shape[0]),
                    int(src_bt.stride(1)),
                    int(dst_bt.stride(1)),
                )
            )
        if len(bt_entries) > 8:
            return False
        if bt_entries:
            rt_copy = _get_copy_bt_rt()
            if rt_copy is None:
                return False
            padded = list(bt_entries)
            while len(padded) < 8:
                padded.append(bt_entries[0])
            c_args = []
            for e in padded:
                c_args.extend((e[0], e[1]))
            for e in padded:
                c_args.extend(e[2:])
            max_dst_rows = max(e[7] for e in bt_entries)
            max_cols_all = max(e[4] for e in bt_entries)
            c_args.extend((len(bt_entries), bs, max_dst_rows, max_cols_all, stream))
            rt_copy(*c_args)
        meta.paged_pool_tokens_per_block = dict(paged_pool_tokens_per_block)

    dummy_i32 = meta.start_pos
    dummy_i64 = (
        meta.position_ids_long
        if meta.position_ids_long is not None
        else next(iter(meta.pool_write_slot_mappings.values()), None)
    )
    if dummy_i64 is None:
        dummy_i64 = next(iter(meta.compressor_state_slot_mappings.values()), None)
    if dummy_i64 is None:
        dummy_i64 = dummy_i32

    window_size = int(meta.window_size)
    max_seq_len = int(meta.max_seq_len)
    max_start = max(0, max_seq_len - q_len)

    tt4 = meta.topk_total_by_ratio.get(4) if has_4 else None
    tt128 = meta.topk_total_by_ratio.get(128) if has_128 else None
    index_topk = (int(tt4.shape[-1]) - window_size) if tt4 is not None else int(meta.topk_buffer_compressed.shape[-1])
    hca_dense_width = (int(tt128.shape[-1]) - window_size) if tt128 is not None else 0
    if (has_4 and (tt4 is None or not tt4.is_contiguous())) or (
        has_128 and (tt128 is None or not tt128.is_contiguous())
    ):
        return False

    tb_cmp = meta.topk_buffer_compressed
    has_tb_cmp = tb_cmp is not None and tb_cmp.is_contiguous() and tb_cmp.ndim == 3 and tb_cmp.shape[1] == q_len
    tb_cmp_k = int(tb_cmp.shape[2]) if has_tb_cmp else 0

    has_bt_swa = has_bt_csa = has_bt_idx = has_bt_hca = 0
    has_ps_swa = has_ps_csa = has_ps_idx = has_ps_hca = 0
    has_swa_gs = has_hca_gs = 0
    bt_swa = bt_csa = bt_idx = bt_hca = dummy_i32
    ps_swa = ps_csa = ps_idx = ps_hca = dummy_i64
    swa_gs = hca_gs = dummy_i32
    bt_swa_s0 = bt_swa_c = swa_e = swa_tpb = 1
    bt_csa_s0 = bt_csa_c = csa_e = csa_tpb = 1
    bt_idx_s0 = bt_idx_c = idx_e = idx_tpb = 1
    bt_hca_s0 = bt_hca_c = hca_e = hca_tpb = 1
    state_list = []

    if has_paged:
        def _bt_ok(t):
            return t is not None and t.is_cuda and t.dtype == torch.int32 and t.ndim == 2 and t.stride(1) == 1

        if SWA_KV in meta.pool_block_tables and _bt_ok(meta.pool_block_tables[SWA_KV]):
            bt_swa = meta.pool_block_tables[SWA_KV]
            has_bt_swa = 1
            bt_swa_s0, bt_swa_c = int(bt_swa.stride(0)), int(bt_swa.shape[1])
            swa_e = int(paged_pool_entries_per_block[SWA_KV])
            swa_tpb = int(paged_pool_tokens_per_block[SWA_KV])
            if SWA_KV in meta.pool_write_slot_mappings:
                ps_swa = meta.pool_write_slot_mappings[SWA_KV]
                has_ps_swa = 1
            if meta.req_id_per_token is not None and meta.swa_global_slots is not None and meta.swa_global_slots.is_contiguous():
                swa_gs = meta.swa_global_slots
                has_swa_gs = 1

        if CSA_KV in meta.pool_block_tables and _bt_ok(meta.pool_block_tables[CSA_KV]):
            bt_csa = meta.pool_block_tables[CSA_KV]
            has_bt_csa = 1
            bt_csa_s0, bt_csa_c = int(bt_csa.stride(0)), int(bt_csa.shape[1])
            csa_e = int(paged_pool_entries_per_block[CSA_KV])
            if int(paged_pool_tokens_per_block[CSA_KV]) % 4 != 0:
                return False
            csa_tpb = int(paged_pool_tokens_per_block[CSA_KV]) // 4
            if CSA_KV in meta.pool_write_slot_mappings:
                ps_csa = meta.pool_write_slot_mappings[CSA_KV]
                has_ps_csa = 1

        if INDEXER_KV in meta.pool_block_tables and _bt_ok(meta.pool_block_tables[INDEXER_KV]):
            bt_idx = meta.pool_block_tables[INDEXER_KV]
            has_bt_idx = 1
            bt_idx_s0, bt_idx_c = int(bt_idx.stride(0)), int(bt_idx.shape[1])
            idx_e = int(paged_pool_entries_per_block[INDEXER_KV])
            if int(paged_pool_tokens_per_block[INDEXER_KV]) % 4 != 0:
                return False
            idx_tpb = int(paged_pool_tokens_per_block[INDEXER_KV]) // 4
            if INDEXER_KV in meta.pool_write_slot_mappings:
                ps_idx = meta.pool_write_slot_mappings[INDEXER_KV]
                has_ps_idx = 1

        if HCA_KV in meta.pool_block_tables and _bt_ok(meta.pool_block_tables[HCA_KV]):
            bt_hca = meta.pool_block_tables[HCA_KV]
            has_bt_hca = 1
            bt_hca_s0, bt_hca_c = int(bt_hca.stride(0)), int(bt_hca.shape[1])
            hca_e = int(paged_pool_entries_per_block[HCA_KV])
            hca_tpb = int(_compressed_domain_tokens_per_block(HCA_KV, paged_pool_tokens_per_block[HCA_KV]))
            if HCA_KV in meta.pool_write_slot_mappings:
                ps_hca = meta.pool_write_slot_mappings[HCA_KV]
                has_ps_hca = 1
            if (
                has_128
                and meta.req_id_per_token is not None
                and meta.hca_cmp_global_slots is not None
                and meta.hca_cmp_global_slots.is_contiguous()
            ):
                hca_gs = meta.hca_cmp_global_slots
                has_hca_gs = 1

        if meta.compressor_state_slot_mappings:
            for tag, out_s in meta.compressor_state_slot_mappings.items():
                if tag not in meta.pool_block_tables:
                    continue
                tbl = meta.pool_block_tables[tag]
                if not (
                    tbl.is_cuda
                    and tbl.ndim == 2
                    and tbl.shape[1] > 0
                    and tbl.dtype in (torch.int32, torch.int64)
                    and out_s.is_cuda
                    and out_s.dtype == torch.int64
                    and out_s.is_contiguous()
                ):
                    return False
                state_list.append(
                    (
                        tbl,
                        out_s,
                        int(tbl.stride(0)),
                        int(tbl.stride(1)),
                        int(tbl.shape[1]),
                        int(paged_pool_entries_per_block[tag]),
                        int(paged_pool_tokens_per_block[tag]),
                        1 if tbl.dtype == torch.int64 else 0,
                    )
                )
            if len(state_list) > 4:
                return False

    padded_st = list(state_list)
    while len(padded_st) < 4:
        padded_st.append((dummy_i32, dummy_i64, 1, 1, 1, 1, 1, 0))

    ctl4 = meta.compressed_topk_length_by_ratio.get(4) if has_4 else None
    ctl128 = meta.compressed_topk_length_by_ratio.get(128) if has_128 else None

    args = [
        raw_start_pos,
        1 if raw_start_pos.dtype == torch.int64 else 0,
        max_start,
        bs,
        q_len,
        window_size,
        index_topk,
        hca_dense_width,
        max_seq_len // 4,
        max_seq_len // 128,
        1 if capture_full_width_lengths else 0,
        1 if has_4 else 0,
        1 if has_128 else 0,
        meta.start_pos,
        1 if meta.decode_seq_start_per_req is not None else 0,
        meta.decode_seq_start_per_req if meta.decode_seq_start_per_req is not None else dummy_i64,
        meta.position_ids,
        1 if meta.position_ids_long is not None else 0,
        meta.position_ids_long if meta.position_ids_long is not None else dummy_i64,
        1 if has_tb_cmp else 0,
        tb_cmp if has_tb_cmp else dummy_i32,
        tb_cmp_k,
        meta.slot_mapping_swa,
        meta.topk_window_idxs,
        meta.swa_abs_idx,
        1 if meta.swa_topk_length is not None else 0,
        meta.swa_topk_length if meta.swa_topk_length is not None else dummy_i32,
        meta.compressed_lens[4] if has_4 else dummy_i32,
        meta.compressed_lens_per_token[4] if has_4 else dummy_i32,
        meta.slot_mapping_compressed[4] if has_4 else dummy_i32,
        tt4 if has_4 else dummy_i32,
        1 if ctl4 is not None else 0,
        ctl4 if ctl4 is not None else dummy_i32,
        meta.compressed_lens[128] if has_128 else dummy_i32,
        meta.compressed_lens_per_token[128] if has_128 else dummy_i32,
        meta.slot_mapping_compressed[128] if has_128 else dummy_i32,
        tt128 if has_128 else dummy_i32,
        1 if ctl128 is not None else 0,
        ctl128 if ctl128 is not None else dummy_i32,
        has_bt_swa, bt_swa, bt_swa_s0, bt_swa_c, swa_e, swa_tpb, has_ps_swa, ps_swa, has_swa_gs, swa_gs,
        has_bt_csa, bt_csa, bt_csa_s0, bt_csa_c, csa_e, csa_tpb, has_ps_csa, ps_csa,
        has_bt_idx, bt_idx, bt_idx_s0, bt_idx_c, idx_e, idx_tpb, has_ps_idx, ps_idx,
        has_bt_hca, bt_hca, bt_hca_s0, bt_hca_c, hca_e, hca_tpb, has_ps_hca, ps_hca, has_hca_gs, hca_gs,
        len(state_list),
    ]
    for st in padded_st:
        args.extend(st)
    args.append(stream)
    rt_mega(*args)

    if not has_tb_cmp and meta.topk_buffer_compressed is not None:
        meta.topk_buffer_compressed[:bs].fill_(-1)

    meta.batch_size = bs
    meta.total_tokens = bs * q_len
    return True



_M890P_DEV_CACHE: dict[int, bool] = {}

def _is_m890p(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    val = _M890P_DEV_CACHE.get(idx)
    if val is None:
        val = torch.cuda.get_device_name(idx) == "ZW-M890P"
        _M890P_DEV_CACHE[idx] = val
    return val

_COMMIT_META_CACHE = None
_COMMIT_SLOTS_CACHE = None
_PROPOSE_META_CACHE = None

_COMMIT_META_TEMPLATE = """
if (batch_size > 0 && row_count > 0) {
    ppu_dspark_meta_fused::dspark_commit_meta_fused_kernel<<<1, 128, 0, stream>>>(
        prefix_src, prefix_is_i64, lengths_src, lengths_is_i64,
        out_committed_ends, out_req, out_pos, out_safe_pos,
        batch_size, row_count
    );
}
"""

_COMMIT_SLOTS_TEMPLATE = """
if (num_tokens > 0 && num_reqs > 0) {
    const int blocks = (num_tokens + 127) / 128;
    ppu_dspark_meta_fused::dspark_commit_swa_slots_kernel<<<blocks, 128, 0, stream>>>(
        block_table, bt_is_i64, bt_stride0, bt_stride1, max_blocks_per_seq,
        req_id_per_token, positions, seq_lens, out_slots,
        num_tokens, num_reqs, pool_entries_per_block, tokens_per_block, ring_entries
    );
}
"""

_PROPOSE_META_TEMPLATE = """
if (batch_size > 0 && width > 0) {
    ppu_dspark_meta_fused::dspark_propose_meta_fused_kernel<<<1, 128, 0, stream>>>(
        prefix_src, prefix_is_i64, raw_ids_src, ids_is_i64,
        out_prefix, out_active, out_query_ids, out_query_pos,
        batch_size, width, noise_token_id
    );
}
"""


def try_fused_dspark_commit_meta(
    prefix_lengths_src: torch.Tensor,
    lengths_src: torch.Tensor,
    row_count: int,
):
    """Fused Chain-D D1 commit metadata kernel. Returns (committed_ends_i32, req_i32, pos_i32, safe_pos_i64) or None."""
    global _COMMIT_META_CACHE
    if os.environ.get("DSV4_PPU_DSPARK_META_FUSED", "1") == "0":
        return None
    if (
        row_count <= 0
        or not prefix_lengths_src.is_cuda
        or not lengths_src.is_cuda
        or not _is_m890p(prefix_lengths_src.device)
        or prefix_lengths_src.device != lengths_src.device
        or prefix_lengths_src.dtype not in (torch.int32, torch.int64)
        or lengths_src.dtype not in (torch.int32, torch.int64)
        or not prefix_lengths_src.is_contiguous()
        or not lengths_src.is_contiguous()
    ):
        return None
    batch_size = int(prefix_lengths_src.numel())
    if batch_size <= 0 or batch_size > 256 or int(lengths_src.numel()) != batch_size:
        return None
    if _COMMIT_META_CACHE is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        from rtp_llm.models_py.kernels.ppu.jit.ppu_jit_compiler import compile_and_load

        _COMMIT_META_CACHE = compile_and_load(
            name="rtp_dsv4_dspark_commit_meta_v1",
            keys={"V": "1"},
            includes=_CUH,
            arg_defs=(
                ("prefix_src", torch.uint8),
                ("prefix_is_i64", int),
                ("lengths_src", torch.uint8),
                ("lengths_is_i64", int),
                ("out_committed_ends", torch.int32),
                ("out_req", torch.int32),
                ("out_pos", torch.int32),
                ("out_safe_pos", torch.int64),
                ("batch_size", int),
                ("row_count", int),
                ("stream", torch.cuda.Stream),
            ),
            template=_COMMIT_META_TEMPLATE,
            compiler="hgcc",
        )
    device = prefix_lengths_src.device
    out_ends = torch.empty((batch_size,), dtype=torch.int32, device=device)
    out_req = torch.empty((row_count,), dtype=torch.int32, device=device)
    out_pos = torch.empty((row_count,), dtype=torch.int32, device=device)
    out_safe_pos = torch.empty((row_count,), dtype=torch.int64, device=device)
    stream = torch.cuda.current_stream(device)
    _COMMIT_META_CACHE(
        prefix_lengths_src.view(torch.uint8),
        1 if prefix_lengths_src.dtype == torch.int64 else 0,
        lengths_src.view(torch.uint8),
        1 if lengths_src.dtype == torch.int64 else 0,
        out_ends,
        out_req,
        out_pos,
        out_safe_pos,
        batch_size,
        int(row_count),
        stream,
    )
    return out_ends, out_req, out_pos, out_safe_pos


def try_fused_dspark_commit_swa_slots(
    block_table: torch.Tensor,
    req_id_per_token: torch.Tensor,
    positions: torch.Tensor,
    seq_lens: torch.Tensor,
    pool_entries_per_block: int,
    tokens_per_block: int,
    ring_entries: int,
):
    """Fused zero-copy HGGC SWA slot mapping (no block_table.to(int32).contiguous() copy)."""
    global _COMMIT_SLOTS_CACHE
    if os.environ.get("DSV4_PPU_DSPARK_META_FUSED", "1") == "0":
        return None
    if (
        not block_table.is_cuda
        or not _is_m890p(block_table.device)
        or block_table.ndim != 2
        or block_table.dtype not in (torch.int32, torch.int64)
        or block_table.stride(1) != 1
        or req_id_per_token.dtype != torch.int32
        or positions.dtype != torch.int32
        or seq_lens.dtype != torch.int32
        or req_id_per_token.device != block_table.device
        or positions.device != block_table.device
        or seq_lens.device != block_table.device
        or not req_id_per_token.is_contiguous()
        or not positions.is_contiguous()
        or not seq_lens.is_contiguous()
    ):
        return None
    num_tokens = int(positions.numel())
    num_reqs = int(seq_lens.numel())
    if num_tokens == 0:
        return torch.empty(0, dtype=torch.int64, device=block_table.device)
    if num_reqs <= 0 or block_table.shape[0] < num_reqs:
        return None
    if _COMMIT_SLOTS_CACHE is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        from rtp_llm.models_py.kernels.ppu.jit.ppu_jit_compiler import compile_and_load

        _COMMIT_SLOTS_CACHE = compile_and_load(
            name="rtp_dsv4_dspark_commit_swa_slots_v1",
            keys={"V": "1"},
            includes=_CUH,
            arg_defs=(
                ("block_table", torch.uint8),
                ("bt_is_i64", int),
                ("bt_stride0", int),
                ("bt_stride1", int),
                ("max_blocks_per_seq", int),
                ("req_id_per_token", torch.int32),
                ("positions", torch.int32),
                ("seq_lens", torch.int32),
                ("out_slots", torch.int64),
                ("num_tokens", int),
                ("num_reqs", int),
                ("pool_entries_per_block", int),
                ("tokens_per_block", int),
                ("ring_entries", int),
                ("stream", torch.cuda.Stream),
            ),
            template=_COMMIT_SLOTS_TEMPLATE,
            compiler="hgcc",
        )
    out_slots = torch.empty((num_tokens,), dtype=torch.int64, device=block_table.device)
    stream = torch.cuda.current_stream(block_table.device)
    _COMMIT_SLOTS_CACHE(
        block_table.view(torch.uint8),
        1 if block_table.dtype == torch.int64 else 0,
        int(block_table.stride(0)),
        int(block_table.stride(1)),
        int(block_table.shape[1]),
        req_id_per_token,
        positions,
        seq_lens,
        out_slots,
        num_tokens,
        num_reqs,
        int(pool_entries_per_block),
        int(tokens_per_block),
        int(ring_entries),
        stream,
    )
    return out_slots


def try_fused_dspark_propose_meta(
    prefix_lengths_src: torch.Tensor,
    input_ids: torch.Tensor,
    batch_size: int,
    width: int,
    noise_token_id: int,
):
    """Fused Chain-D D3 propose metadata kernel. Returns (prefix_i32, query_ids_i32, query_pos_i64, active_bool) or None."""
    global _PROPOSE_META_CACHE
    if os.environ.get("DSV4_PPU_DSPARK_META_FUSED", "1") == "0":
        return None
    if (
        batch_size <= 0
        or width <= 0
        or not prefix_lengths_src.is_cuda
        or not input_ids.is_cuda
        or not _is_m890p(prefix_lengths_src.device)
        or prefix_lengths_src.device != input_ids.device
        or prefix_lengths_src.dtype not in (torch.int32, torch.int64)
        or input_ids.dtype not in (torch.int32, torch.int64)
        or not prefix_lengths_src.is_contiguous()
        or not input_ids.is_contiguous()
        or int(prefix_lengths_src.numel()) < batch_size
        or int(input_ids.numel()) != batch_size * width
    ):
        return None
    if _PROPOSE_META_CACHE is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        from rtp_llm.models_py.kernels.ppu.jit.ppu_jit_compiler import compile_and_load

        _PROPOSE_META_CACHE = compile_and_load(
            name="rtp_dsv4_dspark_propose_meta_v1",
            keys={"V": "1"},
            includes=_CUH,
            arg_defs=(
                ("prefix_src", torch.uint8),
                ("prefix_is_i64", int),
                ("raw_ids_src", torch.uint8),
                ("ids_is_i64", int),
                ("out_prefix", torch.int32),
                ("out_active", torch.uint8),
                ("out_query_ids", torch.int32),
                ("out_query_pos", torch.int64),
                ("batch_size", int),
                ("width", int),
                ("noise_token_id", int),
                ("stream", torch.cuda.Stream),
            ),
            template=_PROPOSE_META_TEMPLATE,
            compiler="hgcc",
        )
    device = prefix_lengths_src.device
    out_prefix = torch.empty((batch_size,), dtype=torch.int32, device=device)
    out_active_u8 = torch.empty((batch_size,), dtype=torch.uint8, device=device)
    out_query_ids = torch.empty((batch_size, width), dtype=torch.int32, device=device)
    out_query_pos = torch.empty((batch_size, width), dtype=torch.int64, device=device)
    stream = torch.cuda.current_stream(device)
    _PROPOSE_META_CACHE(
        prefix_lengths_src[:batch_size].view(torch.uint8),
        1 if prefix_lengths_src.dtype == torch.int64 else 0,
        input_ids.view(torch.uint8),
        1 if input_ids.dtype == torch.int64 else 0,
        out_prefix,
        out_active_u8,
        out_query_ids,
        out_query_pos,
        int(batch_size),
        int(width),
        int(noise_token_id),
        stream,
    )
    return out_prefix, out_query_ids, out_query_pos, out_active_u8.view(torch.bool)
