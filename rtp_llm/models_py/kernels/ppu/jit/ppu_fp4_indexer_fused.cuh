#pragma once

#include <stdint.h>
#include <hggc_bf16.h>

namespace ppu_fp4_indexer_fused {

__device__ __forceinline__ uint16_t bf16_to_u16(__ppu_bfloat16 b) {
  uint16_t u;
  __builtin_memcpy(&u, &b, sizeof(u));
  return u;
}

__device__ __forceinline__ uint16_t bf16_to_ordered_u16(__ppu_bfloat16 b) {
  const uint16_t u = bf16_to_u16(b);
  if ((u & 0x7FFFu) > 0x7F80u) return 0u;        // NaN -> lowest
  if ((u & 0x7FFFu) == 0u) return 0x8000u;       // -0.0 / +0.0 -> equal
  return (u & 0x8000u) ? static_cast<uint16_t>(~u) : static_cast<uint16_t>(u | 0x8000u);
}

__device__ __forceinline__ int32_t cast_to_ue8m0(float x) {
  const uint32_t u = __float_as_uint(x);
  const int32_t exp = static_cast<int32_t>((u >> 23) & 0xFFu);
  const uint32_t mant = u & 0x7FFFFFu;
  return exp + (mant != 0u ? 1 : 0);
}

__device__ __forceinline__ float inv_scale_ue8m0(int32_t exp) {
  return __uint_as_float(static_cast<uint32_t>(254 - exp) << 23);
}

__device__ __forceinline__ uint8_t quant_fp4_e2m1(float x) {
  const float ax = fminf(fabsf(x), 6.0f);
  uint8_t idx = 0;
  idx += (ax > 0.25f);
  idx += (ax > 0.75f);
  idx += (ax > 1.25f);
  idx += (ax > 1.75f);
  idx += (ax > 2.5f);
  idx += (ax > 3.5f);
  idx += (ax > 5.0f);
  if (x < 0.0f && idx != 0) idx |= 0x8u;
  return idx;
}

// Persistent 39-CU-aligned Fused Q Indexer RoPE + 128-pt Walsh-Hadamard + MXFP4 Quant
// + direct BF16 scaled_weights output (eliminating FP32->BF16 cast launch and 31/32 redundant writes).
template <typename PosT, int kFixedHeads>
__global__ __launch_bounds__(256, 8)
void fused_q_indexer_rope_hadamard_fp4_quant_bf16w_kernel(
    const __ppu_bfloat16* __restrict__ q_input,
    int8_t* __restrict__ q_fp4,
    int32_t* __restrict__ q_sf,
    const __ppu_bfloat16* __restrict__ weight,
    __ppu_bfloat16* __restrict__ weights_out,
    float weight_scale,
    const float* __restrict__ freqs_cis,
    const PosT* __restrict__ positions,
    int batch_size,
    int num_heads) {
  constexpr uint32_t kWarpsPerBlock = 8u;
  const uint32_t warp_id = threadIdx.x >> 5;
  const uint32_t lane_id = threadIdx.x & 31u;
  const bool is_rope_lane = lane_id >= 16u;
  const uint32_t total_works = static_cast<uint32_t>(batch_size) * static_cast<uint32_t>(num_heads);
  const uint32_t stride = gridDim.x * kWarpsPerBlock;
  const float kHadamardScale = rsqrtf(128.0f);

  for (uint32_t work_id = blockIdx.x * kWarpsPerBlock + warp_id;
       work_id < total_works;
       work_id += stride) {
    const uint32_t batch_id = (kFixedHeads > 0)
        ? (work_id / static_cast<uint32_t>(kFixedHeads))
        : (work_id / static_cast<uint32_t>(num_heads));
    const int32_t pos = static_cast<int32_t>(__ldg(positions + batch_id));
    const __ppu_bfloat16* input_ptr = q_input + static_cast<int64_t>(work_id) * 128;

    const uint2 raw_u2 = reinterpret_cast<const uint2*>(input_ptr)[lane_id];
    const __ppu_bfloat16* bp = reinterpret_cast<const __ppu_bfloat16*>(&raw_u2);
    float d0 = __bfloat162float(bp[0]);
    float d1 = __bfloat162float(bp[1]);
    float d2 = __bfloat162float(bp[2]);
    float d3 = __bfloat162float(bp[3]);

    if (is_rope_lane) {
      const float4 f4 = reinterpret_cast<const float4*>(
          freqs_cis + static_cast<int64_t>(pos) * 64)[lane_id - 16u];
      const float r0 = d0 * f4.x - d1 * f4.y;
      const float r1 = d0 * f4.y + d1 * f4.x;
      const float r2 = d2 * f4.z - d3 * f4.w;
      const float r3 = d2 * f4.w + d3 * f4.z;
      d0 = __bfloat162float(__float2bfloat16(r0));
      d1 = __bfloat162float(__float2bfloat16(r1));
      d2 = __bfloat162float(__float2bfloat16(r2));
      d3 = __bfloat162float(__float2bfloat16(r3));
    }

    // 128-point Walsh-Hadamard transform (4 elems/lane x 32 lanes)
    {
      const float a0 = d0, a1 = d1, a2 = d2, a3 = d3;
      d0 = a0 + a1;
      d1 = a0 - a1;
      d2 = a2 + a3;
      d3 = a2 - a3;
    }
    {
      const float a0 = d0, a1 = d1, a2 = d2, a3 = d3;
      d0 = a0 + a2;
      d1 = a1 + a3;
      d2 = a0 - a2;
      d3 = a1 - a3;
    }
#pragma unroll
    for (uint32_t mask = 1u; mask < 32u; mask <<= 1) {
      const float o0 = __shfl_xor_sync(0xFFFFFFFFu, d0, mask, 32);
      const float o1 = __shfl_xor_sync(0xFFFFFFFFu, d1, mask, 32);
      const float o2 = __shfl_xor_sync(0xFFFFFFFFu, d2, mask, 32);
      const float o3 = __shfl_xor_sync(0xFFFFFFFFu, d3, mask, 32);
      const bool hi = (lane_id & mask) != 0u;
      d0 = hi ? (o0 - d0) : (d0 + o0);
      d1 = hi ? (o1 - d1) : (d1 + o1);
      d2 = hi ? (o2 - d2) : (d2 + o2);
      d3 = hi ? (o3 - d3) : (d3 + o3);
    }
    d0 = __bfloat162float(__float2bfloat16(d0 * kHadamardScale));
    d1 = __bfloat162float(__float2bfloat16(d1 * kHadamardScale));
    d2 = __bfloat162float(__float2bfloat16(d2 * kHadamardScale));
    d3 = __bfloat162float(__float2bfloat16(d3 * kHadamardScale));

    // MXFP4 group-32 (8 lanes) max reduction + E2M1 pack
    float local_max = fmaxf(fmaxf(fabsf(d0), fabsf(d1)), fmaxf(fabsf(d2), fabsf(d3)));
    local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, 4, 8));
    local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, 2, 8));
    local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, 1, 8));
    const float scale_raw = fmaxf(1e-4f, local_max) / 6.0f;
    const uint8_t scale_ue8m0 = static_cast<uint8_t>(cast_to_ue8m0(scale_raw));
    const float inv_scale = inv_scale_ue8m0(scale_ue8m0);

    const uint8_t p0 = quant_fp4_e2m1(d0 * inv_scale) | (quant_fp4_e2m1(d1 * inv_scale) << 4);
    const uint8_t p1 = quant_fp4_e2m1(d2 * inv_scale) | (quant_fp4_e2m1(d3 * inv_scale) << 4);
    const uint16_t packed = static_cast<uint16_t>(p0) | (static_cast<uint16_t>(p1) << 8);
    uint8_t* out_row = reinterpret_cast<uint8_t*>(q_fp4) + static_cast<int64_t>(work_id) * 64;
    reinterpret_cast<uint16_t*>(out_row)[lane_id] = packed;
    if ((lane_id & 7u) == 0u) {
      reinterpret_cast<uint8_t*>(q_sf + work_id)[lane_id >> 3] = scale_ue8m0;
    }
    if (lane_id == 0u) {
      const float w_val = __bfloat162float(__ldg(weight + work_id));
      weights_out[work_id] = __float2bfloat16(w_val * weight_scale);
    }
  }
}

__device__ __forceinline__ uint32_t warp_scan_inc(uint32_t v, uint32_t lane) {
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, v, off);
    if (lane >= static_cast<uint32_t>(off)) v += n;
  }
  return v;
}

__device__ __forceinline__ int32_t translate_local_to_global_pow2(
    int32_t tok,
    const int32_t* __restrict__ req_ids,
    const int32_t* __restrict__ block_table,
    uint32_t row,
    int32_t bt_stride0,
    int32_t max_num_blocks,
    int32_t epb_shift,
    int32_t tpb_shift) {
  if (tok < 0) return -1;
  const int32_t blk = tok >> tpb_shift;
  if (blk < 0 || blk >= max_num_blocks) return -1;
  const int32_t req = __ldg(req_ids + row);
  const int32_t base = __ldg(
      block_table + static_cast<int64_t>(req) * static_cast<int64_t>(bt_stride0) + blk);
  if (base <= 0) return -1;
  const int32_t off = tok & ((1 << epb_shift) - 1);
  return (base << epb_shift) + off;
}

// Sort-Free Universal Exact BF16 Radix TopK-512 + Inline Pow2 Block-Table Translation.
// 11-bit (2048 bins, 8 KB TSM) + 5-bit (32 bins = 1 warp) exact radix + order-preserving
// chunk compaction directly into s_out[512] -> ZERO bitonic sort, ZERO 20-barrier overhead,
// ZERO Pass-2/3 output atomics, ~10.4 KB TSM, 0 stack spills!
// Supports arbitrary score_cols up to 2^31-1 (including MAX_SEQ_LEN=1M -> score_cols=262144):
//  - length <= 512      : direct emit + inline translate
//  - 512 < length <= 8192: single-read register-cached 2-chunk 11+5-bit radix (32K golden path)
//  - length > 8192      : zero-spill streaming exact 11+5-bit radix with early exit
template <bool kTranslate>
__global__ __launch_bounds__(512, 4)
void fused_topk512_bf16_universal_translate_kernel(
    const __ppu_bfloat16* __restrict__ scores,
    const int32_t* __restrict__ row_starts,
    const int32_t* __restrict__ row_ends,
    int32_t* __restrict__ out_indices,
    const int32_t* __restrict__ req_ids,
    const int32_t* __restrict__ block_table,
    int score_stride,
    int score_cols,
    int bt_stride0,
    int max_num_blocks,
    int epb_shift,
    int tpb_shift) {
  constexpr uint32_t kTopK = 512u;
  constexpr uint32_t kThreads = 512u;
  constexpr uint32_t kWarps = 16u;
  constexpr uint32_t kHiBins = 2048u;
  constexpr uint32_t kLoBins = 32u;

  const uint32_t row = blockIdx.x;
  const uint32_t tx = threadIdx.x;
  const uint32_t lane = tx & 31u;
  const uint32_t warp = tx >> 5;

  const int32_t rstart = max(0, min(row_starts[row], score_cols));
  const int32_t rend = max(rstart, min(row_ends[row], score_cols));
  const uint32_t length = static_cast<uint32_t>(rend - rstart);
  const __ppu_bfloat16* row_scores =
      scores + static_cast<int64_t>(row) * static_cast<int64_t>(score_stride) + rstart;
  int32_t* row_out = out_indices + static_cast<int64_t>(row) * kTopK;

  if (length <= kTopK) {
    const int32_t tok = (tx < length) ? (rstart + static_cast<int32_t>(tx)) : -1;
    if constexpr (kTranslate) {
      row_out[tx] = translate_local_to_global_pow2(
          tok, req_ids, block_table, row, bt_stride0, max_num_blocks, epb_shift, tpb_shift);
    } else {
      row_out[tx] = tok;
    }
    return;
  }

  __shared__ uint32_t s_hist[kHiBins];      // 8 KB (single uint4 clear per thread!)
  __shared__ uint32_t s_lo_hist[kLoBins];   // 128 B (1 full warp!)
  __shared__ uint32_t s_warp_sum[kWarps];   // 64 B
  __shared__ uint32_t s_hi_thr;
  __shared__ uint32_t s_above_hi;
  __shared__ uint32_t s_lo_thr;
  __shared__ uint32_t s_above_lo;
  __shared__ int32_t s_out[kTopK];          // 2 KB (coalesced ascending emit buffer)

  reinterpret_cast<uint4*>(s_hist)[tx] = make_uint4(0u, 0u, 0u, 0u);
  if (tx < kLoBins) s_lo_hist[tx] = 0u;
  __syncthreads();

  const uint4* row_u4 = reinterpret_cast<const uint4*>(row_scores);
  const bool aligned16 = (reinterpret_cast<uintptr_t>(row_scores) & 15u) == 0u;
  constexpr int kRegChunks = 5;  // 5 * 4096 = 20,480 CSA slots (81,920 raw tokens)
  const bool use_reg_cache = (length <= static_cast<uint32_t>(kRegChunks) * 4096u);
  uint32_t pk[kRegChunks][4];

  // Pass 1: 11-bit high radix histogram (2048 bins)
  if (use_reg_cache) {
#pragma unroll
    for (int c = 0; c < kRegChunks; ++c) {
      const uint32_t chunk_base = static_cast<uint32_t>(c) * 4096u;
      if (chunk_base >= length) break;
      if (chunk_base < length) {
        const uint32_t gbase = chunk_base + tx * 8u;
        if (gbase + 8u <= length && aligned16) {
          const uint4 v = row_u4[static_cast<uint32_t>(c) * kThreads + tx];
          const __ppu_bfloat16* bp = reinterpret_cast<const __ppu_bfloat16*>(&v);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const uint16_t k0 = bf16_to_ordered_u16(bp[2 * j]);
            const uint16_t k1 = bf16_to_ordered_u16(bp[2 * j + 1]);
            pk[c][j] = static_cast<uint32_t>(k0) | (static_cast<uint32_t>(k1) << 16);
            atomicAdd(&s_hist[k0 >> 5], 1u);
            atomicAdd(&s_hist[k1 >> 5], 1u);
          }
        } else {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const uint32_t i0 = gbase + static_cast<uint32_t>(2 * j);
            const uint32_t i1 = i0 + 1u;
            uint16_t k0 = 0u;
            uint16_t k1 = 0u;
            if (i0 < length) {
              k0 = bf16_to_ordered_u16(row_scores[i0]);
              atomicAdd(&s_hist[k0 >> 5], 1u);
            }
            if (i1 < length) {
              k1 = bf16_to_ordered_u16(row_scores[i1]);
              atomicAdd(&s_hist[k1 >> 5], 1u);
            }
            pk[c][j] = static_cast<uint32_t>(k0) | (static_cast<uint32_t>(k1) << 16);
          }
        }
      }
    }
  } else {
    for (uint32_t chunk_base = 0u; chunk_base < length; chunk_base += 4096u) {
      const uint32_t gbase = chunk_base + tx * 8u;
      if (gbase + 8u <= length && aligned16) {
        const uint4 v = row_u4[(chunk_base >> 3) + tx];
        const __ppu_bfloat16* bp = reinterpret_cast<const __ppu_bfloat16*>(&v);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const uint16_t k = bf16_to_ordered_u16(bp[j]);
          atomicAdd(&s_hist[k >> 5], 1u);
        }
      } else if (gbase < length) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const uint32_t idx = gbase + static_cast<uint32_t>(j);
          if (idx < length) {
            const uint16_t k = bf16_to_ordered_u16(row_scores[idx]);
            atomicAdd(&s_hist[k >> 5], 1u);
          }
        }
      }
    }
  }
  __syncthreads();

  // Pass 1 prefix scan over 2048 high bins (1 uint4 = 4 bins per thread)
  const uint4 h0 = reinterpret_cast<const uint4*>(s_hist)[tx];
  const uint32_t orig[4] = {h0.x, h0.y, h0.z, h0.w};
  const uint32_t tsum = orig[0] + orig[1] + orig[2] + orig[3];
  const uint32_t w_inc = warp_scan_inc(tsum, lane);
  if (lane == 31u) s_warp_sum[warp] = w_inc;
  __syncthreads();
  if (warp == 0u) {
    uint32_t ws = (lane < kWarps) ? s_warp_sum[lane] : 0u;
    ws = warp_scan_inc(ws, lane);
    if (lane < kWarps) s_warp_sum[lane] = ws;
  }
  __syncthreads();
  uint32_t pref = ((warp > 0u) ? s_warp_sum[warp - 1u] : 0u) + (w_inc - tsum);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    pref += orig[i];
    const uint32_t above = length - pref;
    if (above < kTopK && above + orig[i] >= kTopK) {
      s_hi_thr = tx * 4u + static_cast<uint32_t>(i);
      s_above_hi = above;
    }
  }
  __syncthreads();

  const uint32_t hi_thr = s_hi_thr;
  const uint32_t need_from_hi = kTopK - s_above_hi;

  // Pass 2: build 5-bit low histogram ONLY for elements in bin hi_thr (near-zero atomics!)
  if (use_reg_cache) {
#pragma unroll
    for (int c = 0; c < kRegChunks; ++c) {
      const uint32_t chunk_base = static_cast<uint32_t>(c) * 4096u;
      if (chunk_base >= length) break;
      const uint32_t gbase = chunk_base + tx * 8u;
      if (gbase < length) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t v = pk[c][j];
          const uint32_t i0 = gbase + static_cast<uint32_t>(2 * j);
          const uint32_t i1 = i0 + 1u;
          if (i0 < length) {
            const uint32_t k0 = v & 0xFFFFu;
            if ((k0 >> 5) == hi_thr) atomicAdd(&s_lo_hist[k0 & 31u], 1u);
          }
          if (i1 < length) {
            const uint32_t k1 = v >> 16;
            if ((k1 >> 5) == hi_thr) atomicAdd(&s_lo_hist[k1 & 31u], 1u);
          }
        }
      }
    }
  } else {
    for (uint32_t chunk_base = 0u; chunk_base < length; chunk_base += 4096u) {
      const uint32_t gbase = chunk_base + tx * 8u;
      if (gbase + 8u <= length && aligned16) {
        const uint4 v = row_u4[(chunk_base >> 3) + tx];
        const __ppu_bfloat16* bp = reinterpret_cast<const __ppu_bfloat16*>(&v);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const uint32_t k = bf16_to_ordered_u16(bp[j]);
          if ((k >> 5) == hi_thr) atomicAdd(&s_lo_hist[k & 31u], 1u);
        }
      } else if (gbase < length) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const uint32_t idx = gbase + static_cast<uint32_t>(j);
          if (idx < length) {
            const uint32_t k = bf16_to_ordered_u16(row_scores[idx]);
            if ((k >> 5) == hi_thr) atomicAdd(&s_lo_hist[k & 31u], 1u);
          }
        }
      }
    }
  }
  __syncthreads();

  // Exact 5-bit low radix selection across full 32-lane warp 0
  if (warp == 0u) {
    const uint32_t cl = s_lo_hist[lane];
    const uint32_t l_inc = warp_scan_inc(cl, lane);
    const uint32_t total_hi = __shfl_sync(0xFFFFFFFFu, l_inc, 31);
    const uint32_t above_lo = total_hi - l_inc;
    if (above_lo < need_from_hi && above_lo + cl >= need_from_hi) {
      s_lo_thr = lane;
      s_above_lo = above_lo;
    }
  }
  __syncthreads();

  const uint32_t full_thr = (hi_thr << 5) | s_lo_thr;
  const uint32_t need_eq = kTopK - (s_above_hi + s_above_lo);

  // Pass 3: Sort-free strictly-ascending compaction into s_out[512]
  uint32_t eq_emitted = 0u;
  uint32_t out_emitted = 0u;
  if (use_reg_cache) {
#pragma unroll
    for (int c = 0; c < kRegChunks; ++c) {
      const uint32_t chunk_base = static_cast<uint32_t>(c) * 4096u;
      if (chunk_base >= length || out_emitted >= kTopK) break;
      const uint32_t gbase = chunk_base + tx * 8u;
      uint8_t gt_mask = 0u;
      uint8_t eq_mask = 0u;
      if (gbase < length) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t v = pk[c][j];
          const uint32_t i0 = gbase + static_cast<uint32_t>(2 * j);
          const uint32_t i1 = i0 + 1u;
          if (i0 < length) {
            const uint32_t k0 = v & 0xFFFFu;
            if (k0 > full_thr) gt_mask |= static_cast<uint8_t>(1u << (2 * j));
            else if (k0 == full_thr) eq_mask |= static_cast<uint8_t>(1u << (2 * j));
          }
          if (i1 < length) {
            const uint32_t k1 = v >> 16;
            if (k1 > full_thr) gt_mask |= static_cast<uint8_t>(1u << (2 * j + 1));
            else if (k1 == full_thr) eq_mask |= static_cast<uint8_t>(1u << (2 * j + 1));
          }
        }
      }
      uint8_t sel_mask = gt_mask;
      if (need_eq > 0u && eq_emitted < need_eq) {
        const uint32_t eq_cnt = static_cast<uint32_t>(__popc(static_cast<uint32_t>(eq_mask)));
        const uint32_t w_eq = warp_scan_inc(eq_cnt, lane);
        if (lane == 31u) s_warp_sum[warp] = w_eq;
        __syncthreads();
        if (warp == 0u) {
          uint32_t ws = (lane < kWarps) ? s_warp_sum[lane] : 0u;
          ws = warp_scan_inc(ws, lane);
          if (lane < kWarps) s_warp_sum[lane] = ws;
        }
        __syncthreads();
        const uint32_t chunk_eq_total = s_warp_sum[kWarps - 1u];
        if (eq_mask != 0u) {
          uint32_t eq_pos = eq_emitted + ((warp > 0u) ? s_warp_sum[warp - 1u] : 0u) + (w_eq - eq_cnt);
#pragma unroll
          for (int b = 0; b < 8; ++b) {
            if (eq_mask & (1u << b)) {
              if (eq_pos < need_eq) sel_mask |= static_cast<uint8_t>(1u << b);
              ++eq_pos;
            }
          }
        }
        eq_emitted += chunk_eq_total;
        __syncthreads();
      }
      const uint32_t sel_cnt = static_cast<uint32_t>(__popc(static_cast<uint32_t>(sel_mask)));
      const uint32_t w_sel = warp_scan_inc(sel_cnt, lane);
      if (lane == 31u) s_warp_sum[warp] = w_sel;
      __syncthreads();
      if (warp == 0u) {
        uint32_t ws = (lane < kWarps) ? s_warp_sum[lane] : 0u;
        ws = warp_scan_inc(ws, lane);
        if (lane < kWarps) s_warp_sum[lane] = ws;
      }
      __syncthreads();
      const uint32_t chunk_out_total = s_warp_sum[kWarps - 1u];
      if (sel_mask != 0u) {
        uint32_t out_pos = out_emitted + ((warp > 0u) ? s_warp_sum[warp - 1u] : 0u) + (w_sel - sel_cnt);
#pragma unroll
        for (int b = 0; b < 8; ++b) {
          if (sel_mask & (1u << b)) {
            if (out_pos < kTopK) s_out[out_pos] = static_cast<int32_t>(gbase + static_cast<uint32_t>(b));
            ++out_pos;
          }
        }
      }
      out_emitted += chunk_out_total;
      __syncthreads();
    }
  } else {
    for (uint32_t chunk_base = 0u; chunk_base < length && out_emitted < kTopK; chunk_base += 4096u) {
      const uint32_t gbase = chunk_base + tx * 8u;
      uint8_t gt_mask = 0u;
      uint8_t eq_mask = 0u;
      if (gbase + 8u <= length && aligned16) {
        const uint4 v = row_u4[(chunk_base >> 3) + tx];
        const __ppu_bfloat16* bp = reinterpret_cast<const __ppu_bfloat16*>(&v);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const uint32_t k = bf16_to_ordered_u16(bp[j]);
          if (k > full_thr) gt_mask |= static_cast<uint8_t>(1u << j);
          else if (k == full_thr) eq_mask |= static_cast<uint8_t>(1u << j);
        }
      } else if (gbase < length) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const uint32_t idx = gbase + static_cast<uint32_t>(j);
          if (idx < length) {
            const uint32_t k = bf16_to_ordered_u16(row_scores[idx]);
            if (k > full_thr) gt_mask |= static_cast<uint8_t>(1u << j);
            else if (k == full_thr) eq_mask |= static_cast<uint8_t>(1u << j);
          }
        }
      }
      uint8_t sel_mask = gt_mask;
      if (need_eq > 0u && eq_emitted < need_eq) {
        const uint32_t eq_cnt = static_cast<uint32_t>(__popc(static_cast<uint32_t>(eq_mask)));
        const uint32_t w_eq = warp_scan_inc(eq_cnt, lane);
        if (lane == 31u) s_warp_sum[warp] = w_eq;
        __syncthreads();
        if (warp == 0u) {
          uint32_t ws = (lane < kWarps) ? s_warp_sum[lane] : 0u;
          ws = warp_scan_inc(ws, lane);
          if (lane < kWarps) s_warp_sum[lane] = ws;
        }
        __syncthreads();
        const uint32_t chunk_eq_total = s_warp_sum[kWarps - 1u];
        if (eq_mask != 0u) {
          uint32_t eq_pos = eq_emitted + ((warp > 0u) ? s_warp_sum[warp - 1u] : 0u) + (w_eq - eq_cnt);
#pragma unroll
          for (int b = 0; b < 8; ++b) {
            if (eq_mask & (1u << b)) {
              if (eq_pos < need_eq) sel_mask |= static_cast<uint8_t>(1u << b);
              ++eq_pos;
            }
          }
        }
        eq_emitted += chunk_eq_total;
        __syncthreads();
      }
      const uint32_t sel_cnt = static_cast<uint32_t>(__popc(static_cast<uint32_t>(sel_mask)));
      const uint32_t w_sel = warp_scan_inc(sel_cnt, lane);
      if (lane == 31u) s_warp_sum[warp] = w_sel;
      __syncthreads();
      if (warp == 0u) {
        uint32_t ws = (lane < kWarps) ? s_warp_sum[lane] : 0u;
        ws = warp_scan_inc(ws, lane);
        if (lane < kWarps) s_warp_sum[lane] = ws;
      }
      __syncthreads();
      const uint32_t chunk_out_total = s_warp_sum[kWarps - 1u];
      if (sel_mask != 0u) {
        uint32_t out_pos = out_emitted + ((warp > 0u) ? s_warp_sum[warp - 1u] : 0u) + (w_sel - sel_cnt);
#pragma unroll
        for (int b = 0; b < 8; ++b) {
          if (sel_mask & (1u << b)) {
            if (out_pos < kTopK) s_out[out_pos] = static_cast<int32_t>(gbase + static_cast<uint32_t>(b));
            ++out_pos;
          }
        }
      }
      out_emitted += chunk_out_total;
      __syncthreads();
    }
  }

  // Coalesced final translate & store (already strictly ascending!)
  const int32_t tok = rstart + s_out[tx];
  if constexpr (kTranslate) {
    row_out[tx] = translate_local_to_global_pow2(
        tok, req_ids, block_table, row, bt_stride0, max_num_blocks, epb_shift, tpb_shift);
  } else {
    row_out[tx] = tok;
  }
}

}  // namespace ppu_fp4_indexer_fused
