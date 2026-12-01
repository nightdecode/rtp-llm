#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda_bf16.h>

namespace {

namespace fast_topk512 {

constexpr uint32_t kTopK = 512;
constexpr uint32_t kThreads = 512;
constexpr uint32_t kWarps = kThreads / 32;
constexpr uint32_t kHiBins = 4096;  // top 12 bits of ordered BF16
constexpr uint32_t kLoBins = 16;    // low 4 bits of ordered BF16
constexpr uint32_t kMax1Pass = 16384;
constexpr uint32_t kMaxStream = 262144;
constexpr uint32_t kEqCacheCap = 2048;

SGL_DEVICE __forceinline__ uint16_t bf16_to_ordered_u16(__nv_bfloat16 b) {
  const uint16_t u = __bfloat16_as_ushort(b);
  if ((u & 0x7FFFu) > 0x7F80u) return 0u;        // NaN -> lowest
  if ((u & 0x7FFFu) == 0u) return 0x8000u;       // -0.0 / +0.0 -> equal
  return (u & 0x8000u) ? static_cast<uint16_t>(~u) : static_cast<uint16_t>(u | 0x8000u);
}

SGL_DEVICE __forceinline__ uint32_t warp_scan_inc(uint32_t v, uint32_t lane) {
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, v, off);
    if (lane >= static_cast<uint32_t>(off)) v += n;
  }
  return v;
}

template <int kChunks>
__global__ __launch_bounds__(kThreads, 4) void fast_topk512_bf16_kernel(
    const __nv_bfloat16* __restrict__ scores,
    const int32_t* __restrict__ row_starts,
    const int32_t* __restrict__ row_ends,
    int32_t* __restrict__ out_indices,
    int64_t score_stride) {
  const uint32_t row = blockIdx.x;
  const uint32_t tx = threadIdx.x;
  const uint32_t lane = tx & 31u;
  const uint32_t warp = tx >> 5;

  const int32_t rstart = row_starts[row];
  const int32_t rend = row_ends[row];
  const uint32_t length = rend > rstart ? static_cast<uint32_t>(rend - rstart) : 0u;
  const __nv_bfloat16* row_scores = scores + static_cast<int64_t>(row) * score_stride + rstart;
  int32_t* row_out = out_indices + static_cast<int64_t>(row) * kTopK;

  if (length <= kTopK) {
    row_out[tx] = (tx < length) ? static_cast<int32_t>(tx) : -1;
    return;
  }

  __shared__ uint32_t s_hist[kHiBins];      // 16 KB
  __shared__ uint32_t s_lo_hist[kLoBins];   // 64 B
  __shared__ uint32_t s_warp_sum[kWarps];   // 64 B
  __shared__ uint32_t s_hi_thr;
  __shared__ uint32_t s_above_hi;
  __shared__ uint32_t s_lo_thr;
  __shared__ uint32_t s_above_lo;
  __shared__ uint32_t s_cnt_gt;
  __shared__ uint32_t s_cnt_eq;
  __shared__ int32_t s_out[kTopK];          // 2 KB (total ~18.5 KB -> 4 CTAs/CU on M890P)

  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  reinterpret_cast<uint4*>(s_hist)[tx * 2] = z4;
  reinterpret_cast<uint4*>(s_hist)[tx * 2 + 1] = z4;
  if (tx < kLoBins) s_lo_hist[tx] = 0u;
  if (tx == 0u) {
    s_cnt_gt = 0u;
    s_cnt_eq = 0u;
  }
  __syncthreads();

  // Strictly compile-time indexed register array -> zero local-memory spill.
  uint32_t pk[kChunks][4];
  const uint4* row_u4 = reinterpret_cast<const uint4*>(row_scores);
  const bool aligned16 = (reinterpret_cast<uintptr_t>(row_scores) & 15u) == 0u;

#pragma unroll
  for (int c = 0; c < kChunks; ++c) {
    const uint32_t chunk_base = static_cast<uint32_t>(c) * 4096u;
    if (chunk_base < length) {
      const uint32_t gbase = chunk_base + tx * 8u;
      if (gbase + 8u <= length && aligned16) {
        const uint4 v = row_u4[c * kThreads + tx];
        const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint16_t k0 = bf16_to_ordered_u16(bp[2 * j]);
          const uint16_t k1 = bf16_to_ordered_u16(bp[2 * j + 1]);
          pk[c][j] = static_cast<uint32_t>(k0) | (static_cast<uint32_t>(k1) << 16);
          atomicAdd(&s_hist[k0 >> 4], 1u);
          atomicAdd(&s_hist[k1 >> 4], 1u);
        }
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t i0 = gbase + 2u * j;
          const uint32_t i1 = i0 + 1u;
          uint16_t k0 = 0u;
          uint16_t k1 = 0u;
          if (i0 < length) {
            k0 = bf16_to_ordered_u16(row_scores[i0]);
            atomicAdd(&s_hist[k0 >> 4], 1u);
          }
          if (i1 < length) {
            k1 = bf16_to_ordered_u16(row_scores[i1]);
            atomicAdd(&s_hist[k1 >> 4], 1u);
          }
          pk[c][j] = static_cast<uint32_t>(k0) | (static_cast<uint32_t>(k1) << 16);
        }
      }
    }
  }
  __syncthreads();

  // Pass 1 prefix scan over 4096 bins (8 bins/thread via 2x uint4 loads).
  const uint4 h0 = reinterpret_cast<const uint4*>(s_hist)[tx * 2];
  const uint4 h1 = reinterpret_cast<const uint4*>(s_hist)[tx * 2 + 1];
  const uint32_t orig[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
  const uint32_t tsum = orig[0] + orig[1] + orig[2] + orig[3] + orig[4] + orig[5] + orig[6] + orig[7];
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
  for (int i = 0; i < 8; ++i) {
    pref += orig[i];
    const uint32_t above = length - pref;
    if (above < kTopK && above + orig[i] >= kTopK) {
      s_hi_thr = tx * 8u + static_cast<uint32_t>(i);
      s_above_hi = above;
    }
  }
  __syncthreads();

  const uint32_t hi_thr = s_hi_thr;
  const uint32_t need_from_hi = kTopK - s_above_hi;

  // Pass 2: emit strictly-greater high bins and histogram low 4 bits of hi_thr.
#pragma unroll
  for (int c = 0; c < kChunks; ++c) {
    const uint32_t chunk_base = static_cast<uint32_t>(c) * 4096u;
    const uint32_t gbase = chunk_base + tx * 8u;
    if (gbase < length) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t v = pk[c][j];
        const uint32_t i0 = gbase + 2u * j;
        const uint32_t i1 = i0 + 1u;
        if (i0 < length) {
          const uint32_t k0 = v & 0xFFFFu;
          const uint32_t b0 = k0 >> 4;
          if (b0 > hi_thr) {
            const uint32_t pos = atomicAdd(&s_cnt_gt, 1u);
            if (pos < kTopK) s_out[pos] = static_cast<int32_t>(i0);
          } else if (b0 == hi_thr) {
            atomicAdd(&s_lo_hist[k0 & 0xFu], 1u);
          }
        }
        if (i1 < length) {
          const uint32_t k1 = v >> 16;
          const uint32_t b1 = k1 >> 4;
          if (b1 > hi_thr) {
            const uint32_t pos = atomicAdd(&s_cnt_gt, 1u);
            if (pos < kTopK) s_out[pos] = static_cast<int32_t>(i1);
          } else if (b1 == hi_thr) {
            atomicAdd(&s_lo_hist[k1 & 0xFu], 1u);
          }
        }
      }
    }
  }
  __syncthreads();

  // Exact 4-bit low radix selection inside warp 0 (16 bins).
  if (warp == 0u) {
    const uint32_t cl = (lane < kLoBins) ? s_lo_hist[lane] : 0u;
    const uint32_t l_inc = warp_scan_inc(cl, lane);
    const uint32_t total_hi = __shfl_sync(0xFFFFFFFFu, l_inc, 15);
    const uint32_t above_lo = total_hi - l_inc;
    if (lane < kLoBins && above_lo < need_from_hi && above_lo + cl >= need_from_hi) {
      s_lo_thr = lane;
      s_above_lo = above_lo;
    }
  }
  __syncthreads();

  const uint32_t full_thr = (hi_thr << 4) | s_lo_thr;
  const uint32_t base_eq_out = s_above_hi + s_above_lo;
  const uint32_t need_eq = kTopK - base_eq_out;

  // Pass 3: emit hi_thr elements strictly above or equal to exact 16-bit BF16 threshold.
#pragma unroll
  for (int c = 0; c < kChunks; ++c) {
    const uint32_t chunk_base = static_cast<uint32_t>(c) * 4096u;
    const uint32_t gbase = chunk_base + tx * 8u;
    if (gbase < length) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t v = pk[c][j];
        const uint32_t i0 = gbase + 2u * j;
        const uint32_t i1 = i0 + 1u;
        if (i0 < length) {
          const uint32_t k0 = v & 0xFFFFu;
          if ((k0 >> 4) == hi_thr) {
            if (k0 > full_thr) {
              const uint32_t pos = atomicAdd(&s_cnt_gt, 1u);
              if (pos < kTopK) s_out[pos] = static_cast<int32_t>(i0);
            } else if (k0 == full_thr) {
              const uint32_t pos = atomicAdd(&s_cnt_eq, 1u);
              if (pos < need_eq) s_out[base_eq_out + pos] = static_cast<int32_t>(i0);
            }
          }
        }
        if (i1 < length) {
          const uint32_t k1 = v >> 16;
          if ((k1 >> 4) == hi_thr) {
            if (k1 > full_thr) {
              const uint32_t pos = atomicAdd(&s_cnt_gt, 1u);
              if (pos < kTopK) s_out[pos] = static_cast<int32_t>(i1);
            } else if (k1 == full_thr) {
              const uint32_t pos = atomicAdd(&s_cnt_eq, 1u);
              if (pos < need_eq) s_out[base_eq_out + pos] = static_cast<int32_t>(i1);
            }
          }
        }
      }
    }
  }
  __syncthreads();

  // Canonical ascending bitonic sort of 512 indices (1 elem/thread, warp-shuffle for stride < 32).
  int32_t val = s_out[tx];
#pragma unroll
  for (int size = 2; size <= static_cast<int>(kTopK); size <<= 1) {
#pragma unroll
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      int32_t other;
      if (stride < 32) {
        other = __shfl_xor_sync(0xFFFFFFFFu, val, stride);
      } else {
        s_out[tx] = val;
        __syncthreads();
        other = s_out[tx ^ stride];
        __syncthreads();
      }
      const bool take_min = ((static_cast<int>(tx) & size) == 0) == ((static_cast<int>(tx) & stride) == 0);
      val = take_min ? min(val, other) : max(val, other);
    }
  }
  row_out[tx] = val;
}

// Two-pass streaming exact 12+4-bit BF16 radix TopK-512 for wide contexts (16384 < cols <= 262144,
// covering 64K..1M raw tokens at C4 compression). Same 512-thread / 18.5 KB SMEM footprint (4 CTAs/CU)
// with zero register spills; reuses s_hist[4096] after Pass 1 to cache up to 2048 hi_thr candidates
// so Pass 3 avoids a third global read in the common case, falling back cleanly for massive ties.
__global__ __launch_bounds__(kThreads, 4) void fast_topk512_bf16_streaming_kernel(
    const __nv_bfloat16* __restrict__ scores,
    const int32_t* __restrict__ row_starts,
    const int32_t* __restrict__ row_ends,
    int32_t* __restrict__ out_indices,
    int64_t score_stride) {
  const uint32_t row = blockIdx.x;
  const uint32_t tx = threadIdx.x;
  const uint32_t lane = tx & 31u;
  const uint32_t warp = tx >> 5;

  const int32_t rstart = row_starts[row];
  const int32_t rend = row_ends[row];
  const uint32_t length = rend > rstart ? static_cast<uint32_t>(rend - rstart) : 0u;
  const __nv_bfloat16* row_scores = scores + static_cast<int64_t>(row) * score_stride + rstart;
  int32_t* row_out = out_indices + static_cast<int64_t>(row) * kTopK;

  if (length <= kTopK) {
    row_out[tx] = (tx < length) ? static_cast<int32_t>(tx) : -1;
    return;
  }

  __shared__ uint32_t s_hist[kHiBins];      // 16 KB (reused after Pass 1 as 2048 idx + 2048 lo)
  __shared__ uint32_t s_lo_hist[kLoBins];   // 64 B
  __shared__ uint32_t s_warp_sum[kWarps];   // 64 B
  __shared__ uint32_t s_hi_thr;
  __shared__ uint32_t s_above_hi;
  __shared__ uint32_t s_hi_cnt;
  __shared__ uint32_t s_lo_thr;
  __shared__ uint32_t s_above_lo;
  __shared__ uint32_t s_cnt_gt;
  __shared__ uint32_t s_cnt_eq;
  __shared__ uint32_t s_eq_buf_cnt;
  __shared__ int32_t s_out[kTopK];          // 2 KB (total ~18.5 KB -> 4 CTAs/CU on M890P)

  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  reinterpret_cast<uint4*>(s_hist)[tx * 2] = z4;
  reinterpret_cast<uint4*>(s_hist)[tx * 2 + 1] = z4;
  if (tx < kLoBins) s_lo_hist[tx] = 0u;
  if (tx == 0u) {
    s_cnt_gt = 0u;
    s_cnt_eq = 0u;
    s_eq_buf_cnt = 0u;
  }
  __syncthreads();

  const uint4* row_u4 = reinterpret_cast<const uint4*>(row_scores);
  const bool aligned16 = (reinterpret_cast<uintptr_t>(row_scores) & 15u) == 0u;

  // Pass 1: streaming 12-bit histogram (zero local-memory spill for any length).
  for (uint32_t chunk_base = 0u; chunk_base < length; chunk_base += 4096u) {
    const uint32_t gbase = chunk_base + tx * 8u;
    if (gbase + 8u <= length && aligned16) {
      const uint4 v = row_u4[(chunk_base >> 3) + tx];
      const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(&v);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        atomicAdd(&s_hist[bf16_to_ordered_u16(bp[j]) >> 4], 1u);
      }
    } else if (gbase < length) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const uint32_t idx = gbase + static_cast<uint32_t>(j);
        if (idx < length) {
          atomicAdd(&s_hist[bf16_to_ordered_u16(row_scores[idx]) >> 4], 1u);
        }
      }
    }
  }
  __syncthreads();

  // Pass 1 prefix scan over 4096 bins.
  const uint4 h0 = reinterpret_cast<const uint4*>(s_hist)[tx * 2];
  const uint4 h1 = reinterpret_cast<const uint4*>(s_hist)[tx * 2 + 1];
  const uint32_t orig[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
  const uint32_t tsum = orig[0] + orig[1] + orig[2] + orig[3] + orig[4] + orig[5] + orig[6] + orig[7];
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
  for (int i = 0; i < 8; ++i) {
    pref += orig[i];
    const uint32_t above = length - pref;
    if (above < kTopK && above + orig[i] >= kTopK) {
      s_hi_thr = tx * 8u + static_cast<uint32_t>(i);
      s_above_hi = above;
      s_hi_cnt = orig[i];
    }
  }
  __syncthreads();

  const uint32_t hi_thr = s_hi_thr;
  const uint32_t need_from_hi = kTopK - s_above_hi;
  const bool cache_eq = (s_hi_cnt <= kEqCacheCap);

  // Pass 2: emit > hi_thr, build 4-bit low histogram, and cache == hi_thr candidates in s_hist.
  for (uint32_t chunk_base = 0u; chunk_base < length; chunk_base += 4096u) {
    const uint32_t gbase = chunk_base + tx * 8u;
    if (gbase + 8u <= length && aligned16) {
      const uint4 v = row_u4[(chunk_base >> 3) + tx];
      const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(&v);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const uint32_t idx = gbase + static_cast<uint32_t>(j);
        const uint32_t k = bf16_to_ordered_u16(bp[j]);
        const uint32_t b = k >> 4;
        if (b > hi_thr) {
          const uint32_t pos = atomicAdd(&s_cnt_gt, 1u);
          if (pos < kTopK) s_out[pos] = static_cast<int32_t>(idx);
        } else if (b == hi_thr) {
          const uint32_t lo = k & 0xFu;
          atomicAdd(&s_lo_hist[lo], 1u);
          if (cache_eq) {
            const uint32_t epos = atomicAdd(&s_eq_buf_cnt, 1u);
            if (epos < kEqCacheCap) {
              s_hist[epos] = idx;
              s_hist[kEqCacheCap + epos] = lo;
            }
          }
        }
      }
    } else if (gbase < length) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const uint32_t idx = gbase + static_cast<uint32_t>(j);
        if (idx < length) {
          const uint32_t k = bf16_to_ordered_u16(row_scores[idx]);
          const uint32_t b = k >> 4;
          if (b > hi_thr) {
            const uint32_t pos = atomicAdd(&s_cnt_gt, 1u);
            if (pos < kTopK) s_out[pos] = static_cast<int32_t>(idx);
          } else if (b == hi_thr) {
            const uint32_t lo = k & 0xFu;
            atomicAdd(&s_lo_hist[lo], 1u);
            if (cache_eq) {
              const uint32_t epos = atomicAdd(&s_eq_buf_cnt, 1u);
              if (epos < kEqCacheCap) {
                s_hist[epos] = idx;
                s_hist[kEqCacheCap + epos] = lo;
              }
            }
          }
        }
      }
    }
  }
  __syncthreads();

  if (warp == 0u) {
    const uint32_t cl = (lane < kLoBins) ? s_lo_hist[lane] : 0u;
    const uint32_t l_inc = warp_scan_inc(cl, lane);
    const uint32_t total_hi = __shfl_sync(0xFFFFFFFFu, l_inc, 15);
    const uint32_t above_lo = total_hi - l_inc;
    if (lane < kLoBins && above_lo < need_from_hi && above_lo + cl >= need_from_hi) {
      s_lo_thr = lane;
      s_above_lo = above_lo;
    }
  }
  __syncthreads();

  const uint32_t lo_thr = s_lo_thr;
  const uint32_t full_thr = (hi_thr << 4) | lo_thr;
  const uint32_t base_eq_out = s_above_hi + s_above_lo;
  const uint32_t need_eq = kTopK - base_eq_out;

  if (cache_eq) {
    const uint32_t n_eq = s_eq_buf_cnt;
    for (uint32_t p = tx; p < n_eq; p += kThreads) {
      const uint32_t idx = s_hist[p];
      const uint32_t lo = s_hist[kEqCacheCap + p];
      if (lo > lo_thr) {
        const uint32_t pos = atomicAdd(&s_cnt_gt, 1u);
        if (pos < kTopK) s_out[pos] = static_cast<int32_t>(idx);
      } else if (lo == lo_thr) {
        const uint32_t pos = atomicAdd(&s_cnt_eq, 1u);
        if (pos < need_eq) s_out[base_eq_out + pos] = static_cast<int32_t>(idx);
      }
    }
  } else {
    for (uint32_t chunk_base = 0u; chunk_base < length; chunk_base += 4096u) {
      const uint32_t gbase = chunk_base + tx * 8u;
      if (gbase + 8u <= length && aligned16) {
        const uint4 v = row_u4[(chunk_base >> 3) + tx];
        const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(&v);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const uint32_t idx = gbase + static_cast<uint32_t>(j);
          const uint32_t k = bf16_to_ordered_u16(bp[j]);
          if ((k >> 4) == hi_thr) {
            if (k > full_thr) {
              const uint32_t pos = atomicAdd(&s_cnt_gt, 1u);
              if (pos < kTopK) s_out[pos] = static_cast<int32_t>(idx);
            } else if (k == full_thr) {
              const uint32_t pos = atomicAdd(&s_cnt_eq, 1u);
              if (pos < need_eq) s_out[base_eq_out + pos] = static_cast<int32_t>(idx);
            }
          }
        }
      } else if (gbase < length) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const uint32_t idx = gbase + static_cast<uint32_t>(j);
          if (idx < length) {
            const uint32_t k = bf16_to_ordered_u16(row_scores[idx]);
            if ((k >> 4) == hi_thr) {
              if (k > full_thr) {
                const uint32_t pos = atomicAdd(&s_cnt_gt, 1u);
                if (pos < kTopK) s_out[pos] = static_cast<int32_t>(idx);
              } else if (k == full_thr) {
                const uint32_t pos = atomicAdd(&s_cnt_eq, 1u);
                if (pos < need_eq) s_out[base_eq_out + pos] = static_cast<int32_t>(idx);
              }
            }
          }
        }
      }
    }
  }
  __syncthreads();

  int32_t val = s_out[tx];
#pragma unroll
  for (int size = 2; size <= static_cast<int>(kTopK); size <<= 1) {
#pragma unroll
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      int32_t other;
      if (stride < 32) {
        other = __shfl_xor_sync(0xFFFFFFFFu, val, stride);
      } else {
        s_out[tx] = val;
        __syncthreads();
        other = s_out[tx ^ stride];
        __syncthreads();
      }
      const bool take_min = ((static_cast<int>(tx) & size) == 0) == ((static_cast<int>(tx) & stride) == 0);
      val = take_min ? min(val, other) : max(val, other);
    }
  }
  row_out[tx] = val;
}

}  // namespace fast_topk512

struct FastTopKDecodeBF16Kernel {
  static void transform(
      const tvm::ffi::TensorView scores,
      const tvm::ffi::TensorView row_starts,
      const tvm::ffi::TensorView row_ends,
      const tvm::ffi::TensorView out_indices) {
    using namespace host;
    auto B = SymbolicSize{"batch_size"};
    auto S = SymbolicSize{"score_stride"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();

    TensorMatcher({B, -1}).with_strides({S, 1}).with_dtype<bf16_t>().with_device(device_).verify(scores);
    TensorMatcher({B}).with_dtype<int32_t>().with_device(device_).verify(row_starts);
    TensorMatcher({B}).with_dtype<int32_t>().with_device(device_).verify(row_ends);
    TensorMatcher({B, fast_topk512::kTopK}).with_dtype<int32_t>().with_device(device_).verify(out_indices);

    const uint32_t batch_size = static_cast<uint32_t>(B.unwrap());
    if (!batch_size) return;
    const int64_t score_cols = scores.size(1);
    const int64_t score_stride = S.unwrap();
    RuntimeCheck(score_cols <= fast_topk512::kMaxStream, "FastTopKDecodeBF16Kernel supports at most 262144 columns");

    const auto* scores_ptr = static_cast<const __nv_bfloat16*>(scores.data_ptr());
    const auto* starts_ptr = static_cast<const int32_t*>(row_starts.data_ptr());
    const auto* ends_ptr = static_cast<const int32_t*>(row_ends.data_ptr());
    auto* out_ptr = static_cast<int32_t*>(out_indices.data_ptr());

    if (score_cols <= 4096) {
      LaunchKernel(batch_size, fast_topk512::kThreads, device_.unwrap())(
          fast_topk512::fast_topk512_bf16_kernel<1>, scores_ptr, starts_ptr, ends_ptr, out_ptr, score_stride);
    } else if (score_cols <= 8192) {
      LaunchKernel(batch_size, fast_topk512::kThreads, device_.unwrap())(
          fast_topk512::fast_topk512_bf16_kernel<2>, scores_ptr, starts_ptr, ends_ptr, out_ptr, score_stride);
    } else if (score_cols <= 12288) {
      LaunchKernel(batch_size, fast_topk512::kThreads, device_.unwrap())(
          fast_topk512::fast_topk512_bf16_kernel<3>, scores_ptr, starts_ptr, ends_ptr, out_ptr, score_stride);
    } else if (score_cols <= fast_topk512::kMax1Pass) {
      LaunchKernel(batch_size, fast_topk512::kThreads, device_.unwrap())(
          fast_topk512::fast_topk512_bf16_kernel<4>, scores_ptr, starts_ptr, ends_ptr, out_ptr, score_stride);
    } else {
      LaunchKernel(batch_size, fast_topk512::kThreads, device_.unwrap())(
          fast_topk512::fast_topk512_bf16_streaming_kernel, scores_ptr, starts_ptr, ends_ptr, out_ptr, score_stride);
    }
  }
};

}  // namespace
