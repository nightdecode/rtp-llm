#pragma once

#include <stdint.h>

namespace ppu_dspark_meta_fused {

// ---------------------------------------------------------------------------
// Chain-D Segment D4: Replaces ~41 tiny ATen kernels in
// DeepSeekV4DSparkModel._global_pool_slots + _build_noncausal_indices
// with ONE zero-spill native HGGC kernel (grid=batch_size, block=128).
// ---------------------------------------------------------------------------
template <typename BtT, typename PrefT, typename ActT, typename PosT>
__global__ __launch_bounds__(128, 8)
void dspark_draft_swa_slots_and_indices_kernel(
    const PrefT* __restrict__ prefix_lengths,     // [B]
    const ActT* __restrict__ active_requests,     // [B]
    const PosT* __restrict__ query_positions,     // [B * gamma]
    const BtT* __restrict__ block_table,          // [bt_rows, bt_cols]
    int64_t* __restrict__ out_query_slots,        // [B * gamma]
    int32_t* __restrict__ out_global_indices,     // [B * gamma, topk]
    int32_t* __restrict__ out_topk_length,        // [B]
    int batch_size,
    int gamma,
    int window,
    int topk,
    int entries_per_block,
    int tokens_per_block,
    int bt_rows,
    int bt_cols,
    int bt_stride0,
    int bt_stride1) {
  const int b = blockIdx.x;
  const int tx = threadIdx.x;
  if (b >= batch_size) return;

  const int64_t pref = static_cast<int64_t>(prefix_lengths[b]);
  const bool act = (active_requests[b] != static_cast<ActT>(0));
  const int64_t win64 = static_cast<int64_t>(window);
  const int64_t committed = (pref < win64) ? pref : win64;
  const int64_t committed_start = pref - committed;
  const int64_t gamma64 = static_cast<int64_t>(gamma);
  const int64_t epb = static_cast<int64_t>(entries_per_block);
  const int64_t tpb = static_cast<int64_t>(tokens_per_block);
  const int safe_req = (b < bt_rows) ? b : ((bt_rows > 0) ? (bt_rows - 1) : 0);
  const bool req_valid = (b >= 0 && b < bt_rows && bt_cols > 0);

  auto translate_pos = [&](int64_t pos) -> int64_t {
    if (!req_valid || pos < 0) return -1;
    const int64_t blk = pos / tpb;
    if (blk < 0 || blk >= static_cast<int64_t>(bt_cols)) return -1;
    const int64_t bid = static_cast<int64_t>(
        __ldg(block_table + static_cast<int64_t>(safe_req) * bt_stride0 + blk * bt_stride1));
    if (bid <= 0) return -1;
    return bid * epb + (pos % epb);
  };

  if (tx == 0) {
    out_topk_length[b] = act ? static_cast<int32_t>(committed + gamma64) : 0;
  }

  if (tx < gamma) {
    const int64_t qpos = static_cast<int64_t>(query_positions[b * gamma + tx]);
    out_query_slots[b * gamma + tx] = translate_pos(qpos);
  }

  for (int c = tx; c < topk; c += 128) {
    const int64_t c64 = static_cast<int64_t>(c);
    int64_t pos = -1;
    if (act) {
      if (c64 < committed) {
        pos = committed_start + c64;
      } else if (c64 < committed + gamma64) {
        pos = pref + (c64 - committed);
      }
    }
    const int32_t slot = static_cast<int32_t>(translate_pos(pos));
    for (int g = 0; g < gamma; ++g) {
      out_global_indices[(static_cast<int64_t>(b) * gamma + g) * topk + c] = slot;
    }
  }
}

// ---------------------------------------------------------------------------
// Chain-D Segment D5 (Kernel 1/2): Copy up to 8 pool block tables & clear tail
// in ONE launch (replaces 2x Triton _copy_pool_block_tables_kernel).
// ---------------------------------------------------------------------------
struct PoolBtCopyDesc {
  const int32_t* src;
  int32_t* dst;
  int n_rows;
  int n_cols;
  int max_cols;
  int src_stride0;
  int dst_stride0;
  int dst_rows;
  int src_stride1;
  int dst_stride1;
};

struct PoolBtCopyPack {
  PoolBtCopyDesc items[8];
  int count;
  int bs;
};

__global__ __launch_bounds__(128, 8)
void ppu_copy_pool_block_tables_all_kernel(PoolBtCopyPack pack) {
  const int tag = blockIdx.z;
  if (tag >= pack.count) return;
  const PoolBtCopyDesc& d = pack.items[tag];
  const int r = blockIdx.x;
  if (r >= d.dst_rows) return;
  const int c = blockIdx.y * 128 + threadIdx.x;
  if (c >= d.max_cols) return;

  if (r < d.n_rows) {
    int32_t v = 0;
    if (c < d.n_cols) {
      v = __ldg(d.src + static_cast<int64_t>(r) * d.src_stride0 + static_cast<int64_t>(c) * d.src_stride1);
    }
    d.dst[static_cast<int64_t>(r) * d.dst_stride0 + static_cast<int64_t>(c) * d.dst_stride1] = v;
  } else if (r >= pack.bs) {
    d.dst[static_cast<int64_t>(r) * d.dst_stride0 + static_cast<int64_t>(c) * d.dst_stride1] = 0;
  }
}

// ---------------------------------------------------------------------------
// Chain-D Segment D5 (Kernel 2/2): Mega-fused Decode Metadata Update
// Replaces ~35 kernels in update_decode_metadata_in_place_ppu:
//   start_pos clamp + position_ids (+int64) + decode_seq_start_per_req +
//   topk_buffer_compressed fill(-1) + fused_update_decode_meta_pure +
//   _update_topk_lengths_in_place + fused_phase2b_pool_slot_mapping +
//   3x _state_slots_kernel + 2x translate_local_to_global_slots + copies!
// Zero temp allocations, zero .copy_(), 100% in-place & CUDA-Graph safe!
// ---------------------------------------------------------------------------
struct StatePoolDesc {
  const int32_t* bt_i32;
  const int64_t* bt_i64;
  int64_t* out_slots;
  int bt_stride0;
  int bt_stride1;
  int bt_cols;
  int entries;
  int tokens;
  int is_i64;
};

struct DecodeMetaMegaArgs {
  // Raw start_pos input (int32 or int64)
  const int32_t* raw_sp_i32;
  const int64_t* raw_sp_i64;
  int raw_sp_is_i64;
  int max_start;

  // Geometry
  int bs;
  int q_len;
  int window_size;
  int index_topk;
  int hca_dense_width;
  int stride_cmp_4;
  int stride_cmp_128;
  int full_width;
  int has_cmp_4;
  int has_cmp_128;

  // Phase 1 outputs
  int32_t* start_pos_out;        // [B_max]
  int64_t* decode_seq_start_out; // [B_max] optional
  int32_t* pos_ids_out;          // [B_max * q_len]
  int64_t* pos_ids_long_out;     // [B_max * q_len] optional
  int32_t* topk_buf_cmp_out;     // [B_max, q_len, K] optional
  int topk_buf_cmp_k;
  int32_t* slot_swa_out;         // [B_max * q_len]
  int32_t* topk_window_out;      // [B_max, q_len, W]
  int32_t* swa_abs_idx_out;      // [B_max, q_len, W]
  int32_t* swa_topk_len_out;     // [B_max] optional

  int32_t* cmp_len_4_out;        // [B_max] optional
  int32_t* cmp_len_pt_4_out;     // [B_max * q_len] optional
  int32_t* slot_cmp_4_out;       // [B_max * q_len] optional
  int32_t* tt_4_out;             // [B_max, q_len, W + K] optional
  int32_t* cmp_topk_len_4_out;   // [B_max] optional

  int32_t* cmp_len_128_out;      // [B_max] optional
  int32_t* cmp_len_pt_128_out;   // [B_max * q_len] optional
  int32_t* slot_cmp_128_out;     // [B_max * q_len] optional
  int32_t* tt_128_out;           // [B_max, q_len, W + H] optional
  int32_t* cmp_topk_len_128_out; // [B_max] optional

  // Phase 2b KV pool write slots + global slot translations
  const int32_t* bt_swa;
  int bt_swa_stride0;
  int bt_swa_cols;
  int swa_e;
  int swa_tpb;
  int64_t* pool_slot_swa_out;
  int32_t* swa_global_slots_out; // [B_max * q_len, W] optional

  const int32_t* bt_csa;
  int bt_csa_stride0;
  int bt_csa_cols;
  int csa_e;
  int csa_tpb;
  int64_t* pool_slot_csa_out;

  const int32_t* bt_idx;
  int bt_idx_stride0;
  int bt_idx_cols;
  int idx_e;
  int idx_tpb;
  int64_t* pool_slot_idx_out;

  const int32_t* bt_hca;
  int bt_hca_stride0;
  int bt_hca_cols;
  int hca_e;
  int hca_tpb;
  int64_t* pool_slot_hca_out;
  int32_t* hca_cmp_global_slots_out; // [B_max * q_len, H] optional

  // Compressor state pools (up to 4)
  StatePoolDesc state_pools[4];
  int num_state_pools;
};

__device__ __forceinline__ int32_t lookup_bt_slot32(
    const int32_t* __restrict__ bt,
    int r,
    int bt_stride0,
    int bt_cols,
    int tok,
    int tpb,
    int epb) {
  if (tok < 0 || bt == nullptr || bt_cols <= 0) return -1;
  const int blk = tok / tpb;
  if (blk < 0 || blk >= bt_cols) return -1;
  const int32_t bid = __ldg(bt + static_cast<int64_t>(r) * bt_stride0 + blk);
  if (bid <= 0) return -1;
  return bid * epb + (tok % epb);
}

__device__ __forceinline__ int64_t lookup_bt_write_slot64(
    const int32_t* __restrict__ bt,
    int r,
    int bt_stride0,
    int bt_cols,
    int64_t tok,
    int tpb,
    int epb,
    bool skip) {
  if (skip || bt == nullptr || bt_cols <= 0) return -1;
  int64_t blk = tok / static_cast<int64_t>(tpb);
  if (blk < 0) blk = 0;
  if (blk >= bt_cols) blk = bt_cols - 1;
  const int64_t bid = static_cast<int64_t>(__ldg(bt + static_cast<int64_t>(r) * bt_stride0 + blk));
  if (bid <= 0) return -1;
  return bid * static_cast<int64_t>(epb) + (tok % static_cast<int64_t>(epb));
}

__global__ __launch_bounds__(256, 4)
void ppu_update_decode_meta_mega_kernel(DecodeMetaMegaArgs a) {
  const int rq = blockIdx.x;
  const int total_rq = a.bs * a.q_len;
  if (rq >= total_rq) return;
  const int r = rq / a.q_len;
  const int q = rq - r * a.q_len;
  const int tx = threadIdx.x;

  int32_t sp = a.raw_sp_is_i64 ? static_cast<int32_t>(a.raw_sp_i64[r]) : a.raw_sp_i32[r];
  if (sp < 0) sp = 0;
  if (sp > a.max_start) sp = a.max_start;

  const int32_t abs_pos = sp + q;
  const int32_t abs_pos_p1 = abs_pos + 1;
  const int W = a.window_size;
  const int32_t in_ring = abs_pos % W;
  const int32_t cmp_len_4 = abs_pos_p1 / 4;
  const int32_t cmp_len_128 = abs_pos_p1 / 128;

  // Scalar metadata writes by thread 0
  if (tx == 0) {
    a.pos_ids_out[rq] = abs_pos;
    if (a.pos_ids_long_out != nullptr) a.pos_ids_long_out[rq] = static_cast<int64_t>(abs_pos);
    a.slot_swa_out[rq] = r * W + in_ring;

    if (q == 0) {
      a.start_pos_out[r] = sp;
      if (a.decode_seq_start_out != nullptr) a.decode_seq_start_out[r] = static_cast<int64_t>(sp);
      if (a.swa_topk_len_out != nullptr) {
        if (a.full_width) {
          a.swa_topk_len_out[r] = W;
        } else {
          int32_t sl = sp + a.q_len;
          if (sl < 0) sl = 0;
          if (sl > W) sl = W;
          a.swa_topk_len_out[r] = sl;
        }
      }
      if (a.has_cmp_4) {
        const int32_t cl4 = (sp + a.q_len) / 4;
        a.cmp_len_4_out[r] = cl4;
        if (a.cmp_topk_len_4_out != nullptr) {
          a.cmp_topk_len_4_out[r] = a.full_width ? a.index_topk : min(cl4, a.index_topk);
        }
      }
      if (a.has_cmp_128) {
        const int32_t cl128 = (sp + a.q_len) / 128;
        a.cmp_len_128_out[r] = cl128;
        if (a.cmp_topk_len_128_out != nullptr) {
          a.cmp_topk_len_128_out[r] = a.full_width ? a.hca_dense_width : min(cl128, a.hca_dense_width);
        }
      }
    }

    if (a.has_cmp_4) {
      a.cmp_len_pt_4_out[rq] = cmp_len_4;
      a.slot_cmp_4_out[rq] = ((abs_pos_p1 % 4) == 0) ? (r * a.stride_cmp_4 + cmp_len_4 - 1) : -1;
    }
    if (a.has_cmp_128) {
      a.cmp_len_pt_128_out[rq] = cmp_len_128;
      a.slot_cmp_128_out[rq] = ((abs_pos_p1 % 128) == 0) ? (r * a.stride_cmp_128 + cmp_len_128 - 1) : -1;
    }

    // Phase 2b KV pool write slot mappings
    if (a.pool_slot_swa_out != nullptr) {
      a.pool_slot_swa_out[rq] = lookup_bt_write_slot64(
          a.bt_swa, r, a.bt_swa_stride0, a.bt_swa_cols, abs_pos, a.swa_tpb, a.swa_e, false);
    }
    const bool skip_4 = ((abs_pos_p1 % 4) != 0) || (cmp_len_4 - 1 < 0);
    if (a.pool_slot_csa_out != nullptr) {
      a.pool_slot_csa_out[rq] = lookup_bt_write_slot64(
          a.bt_csa, r, a.bt_csa_stride0, a.bt_csa_cols, skip_4 ? 0 : (cmp_len_4 - 1), a.csa_tpb, a.csa_e, skip_4);
    }
    if (a.pool_slot_idx_out != nullptr) {
      a.pool_slot_idx_out[rq] = lookup_bt_write_slot64(
          a.bt_idx, r, a.bt_idx_stride0, a.bt_idx_cols, skip_4 ? 0 : (cmp_len_4 - 1), a.idx_tpb, a.idx_e, skip_4);
    }
    const bool skip_128 = ((abs_pos_p1 % 128) != 0) || (cmp_len_128 - 1 < 0);
    if (a.pool_slot_hca_out != nullptr) {
      a.pool_slot_hca_out[rq] = lookup_bt_write_slot64(
          a.bt_hca, r, a.bt_hca_stride0, a.bt_hca_cols, skip_128 ? 0 : (cmp_len_128 - 1), a.hca_tpb, a.hca_e, skip_128);
    }

    // Compressor state pool slot mappings (up to 4)
    const int64_t pos64 = static_cast<int64_t>(abs_pos);
    for (int p = 0; p < a.num_state_pools; ++p) {
      const StatePoolDesc& sd = a.state_pools[p];
      const int64_t col = (pos64 / static_cast<int64_t>(sd.tokens)) % static_cast<int64_t>(sd.bt_cols);
      const int64_t off = static_cast<int64_t>(r) * sd.bt_stride0 + col * sd.bt_stride1;
      const int64_t bid = sd.is_i64 ? sd.bt_i64[off] : static_cast<int64_t>(sd.bt_i32[off]);
      sd.out_slots[rq] = (bid > 0) ? (bid * static_cast<int64_t>(sd.entries) + (pos64 % static_cast<int64_t>(sd.entries))) : -1;
    }
  }

  // Vectorized window writes: topk_window_idxs, swa_abs_idx, swa_global_slots, tt_4[:,:W], tt_128[:,:W]
  const int64_t base_w = static_cast<int64_t>(rq) * W;
  const int64_t base_tt4 = static_cast<int64_t>(rq) * (W + a.index_topk);
  const int64_t base_tt128 = static_cast<int64_t>(rq) * (W + a.hca_dense_width);
  const bool is_full = (abs_pos >= W - 1);
  const int32_t win_start = (abs_pos - W + 1 > 0) ? (abs_pos - W + 1) : 0;

  for (int k = tx; k < W; k += 256) {
    const int32_t wi = is_full ? ((in_ring + 1 + k) % W) : ((k <= abs_pos) ? k : -1);
    a.topk_window_out[base_w + k] = wi;
    const int32_t cand = win_start + k;
    const int32_t swa_abs = (cand <= abs_pos) ? cand : -1;
    a.swa_abs_idx_out[base_w + k] = swa_abs;
    if (a.swa_global_slots_out != nullptr) {
      a.swa_global_slots_out[base_w + k] = lookup_bt_slot32(
          a.bt_swa, r, a.bt_swa_stride0, a.bt_swa_cols, swa_abs, a.swa_tpb, a.swa_e);
    }
    if (a.has_cmp_4 && a.tt_4_out != nullptr) {
      a.tt_4_out[base_tt4 + k] = wi;
    }
    if (a.has_cmp_128 && a.tt_128_out != nullptr) {
      a.tt_128_out[base_tt128 + k] = wi;
    }
  }

  // Fill topk_buffer_compressed and CSA dense half with -1
  if (a.topk_buf_cmp_out != nullptr && a.topk_buf_cmp_k > 0) {
    const int64_t base_tb = static_cast<int64_t>(rq) * a.topk_buf_cmp_k;
    for (int k = tx; k < a.topk_buf_cmp_k; k += 256) {
      a.topk_buf_cmp_out[base_tb + k] = -1;
    }
  }
  if (a.has_cmp_4 && a.tt_4_out != nullptr) {
    for (int k = tx; k < a.index_topk; k += 256) {
      a.tt_4_out[base_tt4 + W + k] = -1;
    }
  }

  // HCA dense half + direct global slot translation
  if (a.has_cmp_128 && a.hca_dense_width > 0) {
    const int64_t base_hg = static_cast<int64_t>(rq) * a.hca_dense_width;
    for (int h = tx; h < a.hca_dense_width; h += 256) {
      const int32_t dh = (h < cmp_len_128) ? h : -1;
      if (a.tt_128_out != nullptr) {
        a.tt_128_out[base_tt128 + W + h] = dh;
      }
      if (a.hca_cmp_global_slots_out != nullptr) {
        a.hca_cmp_global_slots_out[base_hg + h] = lookup_bt_slot32(
            a.bt_hca, r, a.bt_hca_stride0, a.bt_hca_cols, dh, a.hca_tpb, a.hca_e);
      }
    }
  }
}


// ---------------------------------------------------------------------------
// Chain-D Segment D1: Fuses ~32 tiny ATen kernels in DSparkProposerMixin.run_commit_step
// + map_context_rows (to(long), cumsum, sub, add, arange, searchsorted, clamp,
// 6x index, 2x where, 3x to(int32)) into ONE single-CTA HGGC kernel (< 2us).
// Supports int32 or int64 prefix_lengths & lengths via runtime flags.
// ---------------------------------------------------------------------------
__device__ __forceinline__ int64_t load_i32_or_i64(const void* ptr, int64_t idx, int is_i64) {
  return is_i64 ? static_cast<const int64_t*>(ptr)[idx]
                : static_cast<int64_t>(static_cast<const int32_t*>(ptr)[idx]);
}

__global__ __launch_bounds__(128, 8)
void dspark_commit_meta_fused_kernel(
    const void* __restrict__ prefix_lengths_src,   // [B] int32 or int64
    int prefix_is_i64,
    const void* __restrict__ lengths_src,          // [B] int32 or int64
    int lengths_is_i64,
    int32_t* __restrict__ out_committed_ends,      // [B] int32
    int32_t* __restrict__ out_req,                 // [row_count] int32
    int32_t* __restrict__ out_pos,                 // [row_count] int32
    int64_t* __restrict__ out_safe_pos,            // [row_count] int64 (clamp_min(pos, 0))
    int batch_size,
    int row_count) {
  const int tx = threadIdx.x;
  __shared__ int64_t s_starts[256];
  __shared__ int64_t s_lens[256];
  __shared__ int64_t s_ends[256];

  if (tx == 0) {
    int64_t acc = 0;
    for (int b = 0; b < batch_size; ++b) {
      const int64_t pref = load_i32_or_i64(prefix_lengths_src, b, prefix_is_i64);
      const int64_t len = load_i32_or_i64(lengths_src, b, lengths_is_i64);
      const int64_t end = pref + len;
      s_starts[b] = acc;
      s_lens[b] = len;
      s_ends[b] = end;
      out_committed_ends[b] = static_cast<int32_t>(end);
      acc += len;
    }
  }
  __syncthreads();

  for (int r = tx; r < row_count; r += 128) {
    // Upper-bound search matching torch.searchsorted(starts, r, right=True) - 1
    int lo = 0;
    int hi = batch_size;
    while (lo < hi) {
      const int mid = (lo + hi) >> 1;
      if (s_starts[mid] <= static_cast<int64_t>(r)) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    const int req = lo - 1;
    if (req >= 0 && req < batch_size) {
      const int64_t st = s_starts[req];
      const int64_t ln = s_lens[req];
      if (static_cast<int64_t>(r) >= st && static_cast<int64_t>(r) < st + ln) {
        const int64_t pos = s_ends[req] - ln + (static_cast<int64_t>(r) - st);
        out_req[r] = req;
        out_pos[r] = static_cast<int32_t>(pos);
        out_safe_pos[r] = (pos > 0) ? pos : 0;
        continue;
      }
    }
    out_req[r] = -1;
    out_pos[r] = -1;
    out_safe_pos[r] = 0;
  }
}

// ---------------------------------------------------------------------------
// Chain-D Segment D2: Zero-copy SWA slot mapper from positions (reads strided
// int32/int64 block_table directly without .to(int32).contiguous() copy!).
// Matches _compute_swa_slot_mapping_from_positions_kernel bit-for-bit.
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(128, 8)
void dspark_commit_swa_slots_kernel(
    const void* __restrict__ block_table,          // [num_reqs, max_blocks] int32/int64
    int bt_is_i64,
    int bt_stride0,
    int bt_stride1,
    int max_blocks_per_seq,
    const int32_t* __restrict__ req_id_per_token,  // [num_tokens]
    const int32_t* __restrict__ positions,         // [num_tokens]
    const int32_t* __restrict__ seq_lens,          // [num_reqs]
    int64_t* __restrict__ out_slots,               // [num_tokens]
    int num_tokens,
    int num_reqs,
    int pool_entries_per_block,
    int tokens_per_block,
    int ring_entries) {
  const int idx = blockIdx.x * 128 + threadIdx.x;
  if (idx >= num_tokens) return;
  const int64_t req = static_cast<int64_t>(req_id_per_token[idx]);
  const int64_t pos = static_cast<int64_t>(positions[idx]);
  if (req < 0 || req >= num_reqs || pos < 0) {
    out_slots[idx] = -1;
    return;
  }
  const int64_t seq_len = static_cast<int64_t>(seq_lens[req]);
  if (pos >= seq_len) {
    out_slots[idx] = -1;
    return;
  }
  const int64_t tpb = static_cast<int64_t>(tokens_per_block);
  const int64_t blk = pos / tpb;
  if (blk < 0 || blk >= max_blocks_per_seq) {
    out_slots[idx] = -1;
    return;
  }
  const int64_t bid = load_i32_or_i64(
      block_table, req * bt_stride0 + blk * bt_stride1, bt_is_i64);
  const int64_t block_end = (blk + 1) * tpb;
  const int64_t effective_end = (block_end < seq_len) ? block_end : seq_len;
  const int64_t ring = static_cast<int64_t>(ring_entries);
  if (bid > 0 && (pos + ring) >= effective_end) {
    out_slots[idx] = bid * static_cast<int64_t>(pool_entries_per_block) + (pos % ring);
  } else {
    out_slots[idx] = -1;
  }
}

// ---------------------------------------------------------------------------
// Chain-D Segment D3: Fuses 8 ATen kernels in DSparkProposerMixin.run_propose_step
// (prefix cast, raw_ids cast, full_like noise, col-0 copy, pos cast + arange + add,
// active_requests = prefix > 0) into ONE single-CTA HGGC kernel (< 1.8us).
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(128, 8)
void dspark_propose_meta_fused_kernel(
    const void* __restrict__ prefix_src,           // [B] int32 or int64
    int prefix_is_i64,
    const void* __restrict__ raw_ids_src,          // [B * width] int32 or int64
    int ids_is_i64,
    int32_t* __restrict__ out_prefix,              // [B] int32
    uint8_t* __restrict__ out_active,              // [B] bool (uint8)
    int32_t* __restrict__ out_query_ids,           // [B * width] int32
    int64_t* __restrict__ out_query_pos,           // [B * width] int64
    int batch_size,
    int width,
    int noise_token_id) {
  const int tx = threadIdx.x;
  const int total = batch_size * width;
  for (int b = tx; b < batch_size; b += 128) {
    const int32_t pref = static_cast<int32_t>(load_i32_or_i64(prefix_src, b, prefix_is_i64));
    out_prefix[b] = pref;
    out_active[b] = (pref > 0) ? static_cast<uint8_t>(1) : static_cast<uint8_t>(0);
  }
  for (int idx = tx; idx < total; idx += 128) {
    const int b = idx / width;
    const int col = idx % width;
    const int64_t pref = load_i32_or_i64(prefix_src, b, prefix_is_i64);
    out_query_pos[idx] = pref + static_cast<int64_t>(col);
    if (col == 0) {
      out_query_ids[idx] = static_cast<int32_t>(load_i32_or_i64(raw_ids_src, idx, ids_is_i64));
    } else {
      out_query_ids[idx] = noise_token_id;
    }
  }
}

}  // namespace ppu_dspark_meta_fused
