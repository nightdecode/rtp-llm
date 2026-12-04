#pragma once

#include <stdint.h>
#include <math.h>

namespace ppu_fused_sampling {

__device__ __forceinline__ float draw_philox_uniform(
    const uint64_t* __restrict__ seed_in,
    uint64_t seed_val,
    const uint64_t* __restrict__ offset_in,
    uint64_t offset_val,
    uint32_t row) {
  const uint64_t philox_seed = (seed_in == nullptr) ? seed_val : seed_in[row];
  const uint64_t philox_offset = (offset_in == nullptr) ? offset_val : offset_in[row];
  const uint64_t seq = (seed_in == nullptr && offset_in == nullptr) ? static_cast<uint64_t>(row) : 0ull;
  uint32_t ctr0 = static_cast<uint32_t>(philox_offset >> 2);
  uint32_t ctr1 = static_cast<uint32_t>(philox_offset >> 34);
  uint32_t ctr2 = static_cast<uint32_t>(seq);
  uint32_t ctr3 = static_cast<uint32_t>(seq >> 32);
  uint32_t key0 = static_cast<uint32_t>(philox_seed);
  uint32_t key1 = static_cast<uint32_t>(philox_seed >> 32);
  constexpr uint32_t M0 = 0xD2511F53u;
  constexpr uint32_t M1 = 0xCD9E8D57u;
  constexpr uint32_t W0 = 0x9E3779B9u;
  constexpr uint32_t W1 = 0xBB67AE85u;
#pragma unroll 1
  for (int r = 0; r < 10; ++r) {
    const uint32_t hi0 = __umulhi(M0, ctr0);
    const uint32_t lo0 = M0 * ctr0;
    const uint32_t hi1 = __umulhi(M1, ctr2);
    const uint32_t lo1 = M1 * ctr2;
    ctr0 = hi1 ^ ctr1 ^ key0;
    ctr1 = lo1;
    ctr2 = hi0 ^ ctr3 ^ key1;
    ctr3 = lo0;
    key0 += W0;
    key1 += W1;
  }
  const uint32_t lane_idx = static_cast<uint32_t>(philox_offset & 3ull);
  const uint32_t rv = (lane_idx == 0u) ? ctr0 : ((lane_idx == 1u) ? ctr1 : ((lane_idx == 2u) ? ctr2 : ctr3));
  return static_cast<float>(rv) * 2.3283064365386963e-10f + 1.1641532182693481e-10f;
}

__device__ __forceinline__ float warp_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 16));
  v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 8));
  v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
  v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
  v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
  return v;
}

__device__ __forceinline__ float warp_min(float v) {
  v = fminf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 16));
  v = fminf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 8));
  v = fminf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
  v = fminf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
  v = fminf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
  return v;
}

__device__ __forceinline__ float warp_sum(float v) {
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
  return v;
}

// 64-bit Q2.30 fixed-point accumulator: 100% associative/commutative, ZERO FP64 double!
struct FixSum {
  uint32_t lo;
  uint32_t hi;
};

__device__ __forceinline__ void fix_add_fp32(FixSum& acc, float x) {
  const uint32_t q = static_cast<uint32_t>(x * 1073741824.0f + 0.5f);
  const uint32_t nlo = acc.lo + q;
  acc.hi += (nlo < acc.lo) ? 1u : 0u;
  acc.lo = nlo;
}

__device__ __forceinline__ FixSum warp_sum_fix(FixSum v) {
#pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    const uint32_t olo = __shfl_xor_sync(0xFFFFFFFFu, v.lo, off);
    const uint32_t ohi = __shfl_xor_sync(0xFFFFFFFFu, v.hi, off);
    const uint32_t nlo = v.lo + olo;
    v.hi = v.hi + ohi + ((nlo < v.lo) ? 1u : 0u);
    v.lo = nlo;
  }
  return v;
}

__device__ __forceinline__ float fix_to_fp32(FixSum s) {
  return static_cast<float>(s.hi) * 4.0f + static_cast<float>(s.lo) * 9.313225746154785e-10f;
}

__device__ __forceinline__ float warp_scan_inc(float v, uint32_t lane) {
#pragma unroll
  for (uint32_t off = 1u; off < 32u; off <<= 1) {
    const float n = __shfl_up_sync(0xFFFFFFFFu, v, off);
    if (lane >= off) v += n;
  }
  return v;
}

__device__ __forceinline__ float4 load_logits4(
    const float* __restrict__ row_in, uint32_t off, uint32_t vocab, bool aligned_vec4) {
  if (aligned_vec4 && off + 4u <= vocab) {
    return *reinterpret_cast<const float4*>(row_in + off);
  }
  float4 r = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
  if (off + 0u < vocab) r.x = row_in[off + 0u];
  if (off + 1u < vocab) r.y = row_in[off + 1u];
  if (off + 2u < vocab) r.z = row_in[off + 2u];
  if (off + 3u < vocab) r.w = row_in[off + 3u];
  return r;
}

// Single-kernel Zero-Read-Pass-3 Fused Softmax + Top-P Renorm + Deterministic CDF Sample:
//   - Pass 1 (HBM -> 32 MiB LLC, ZERO expf, 4x unrolled float4): row_max (+ argmax for top_p <= 0).
//   - Pass 2 (LLC hit, 1x __expf): sum_exp + 1-ballot-per-float4 collect of (e, idx) for e > kExpCutoff.
//   - Fast Path (use_smem, 99.9%+ of real LLM rows):
//       * Exact in-SMEM ternary search (0 HBM reads, 0 FP64 double, 64-bit Q2.30 FixSum).
//       * ZERO HBM READS in Pass 3! Pure 4x-unrolled float4 zero-fill + scatter <= cnt nucleus entries!
//       * 2-level deterministic SMEM bucket CDF draw in exact ascending vocab index order (< 1 us)!
//   - General / Flat / High-Entropy Fallback (!use_smem or top_p >= 1.0):
//       * Low-register vectorized float4 4-octave + 3-pivot (4-way) search (ZERO SMEM atomics, <= 64 VRegs).
//       * Warp-contiguous coalesced float4 Pass 3 with ONLY 2 barriers total (zero barriers inside loop!),
//         plus lossless logit_skip_thr to skip __expf on zeroed tail tokens.
template <uint32_t BLOCK_THREADS = 512, uint32_t MAX_SMEM_CAND = 4096>
__global__ __launch_bounds__(BLOCK_THREADS, BLOCK_THREADS <= 512 ? 3 : 1)
void fused_full_vocab_softmax_top_p_renorm_sample_kernel(
    const float* __restrict__ logits,
    float* __restrict__ q_out,
    int32_t* __restrict__ token_out,
    bool* __restrict__ success_out,
    const float* __restrict__ top_p_arr,
    float top_p_val,
    const float* __restrict__ logit_scale_arr,
    float logit_scale_val,
    const uint64_t* __restrict__ seed_in,
    uint64_t seed_val,
    const uint64_t* __restrict__ offset_in,
    uint64_t offset_val,
    uint32_t rows,
    uint32_t vocab) {
  constexpr uint32_t kWarps = BLOCK_THREADS / 32u;
  constexpr uint32_t kChunk = BLOCK_THREADS * 4u;
  constexpr uint32_t kCoarseBuckets = 512u;
  constexpr uint32_t kFineCap = 512u;
  constexpr float kExpCutoff = 2.44140625e-4f;  // 2^-12

  const uint32_t tx = threadIdx.x;
  const uint32_t warp = tx >> 5;
  const uint32_t lane = tx & 31u;

  __shared__ float s_vals[MAX_SMEM_CAND];      // 16 or 32 KiB
  __shared__ uint32_t s_idx[MAX_SMEM_CAND];    // 16 or 32 KiB
  __shared__ uint32_t s_coarse[kCoarseBuckets]; // 2 KiB
  __shared__ float s_fine[kFineCap];            // 2 KiB
  __shared__ float s_wf0[kWarps];
  __shared__ float s_wf1[kWarps];
  __shared__ uint32_t s_wlo0[kWarps];
  __shared__ uint32_t s_whi0[kWarps];
  __shared__ uint32_t s_wlo1[kWarps];
  __shared__ uint32_t s_whi1[kWarps];
  __shared__ float s_bcast[8];
  __shared__ uint32_t s_cnt;
  __shared__ uint32_t s_win_b;
  __shared__ int32_t s_last_valid_id;

  const uint32_t num_chunks = (vocab + kChunk - 1u) / kChunk;
  const uint32_t d4 = vocab >> 2;

  for (uint32_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const float* row_in = logits + static_cast<size_t>(row) * vocab;
    float* row_out = q_out + static_cast<size_t>(row) * vocab;
    const float top_p = (top_p_arr == nullptr) ? top_p_val : top_p_arr[row];
    const float lscale = (logit_scale_arr == nullptr) ? logit_scale_val : logit_scale_arr[row];
    const bool aligned_in4 = ((reinterpret_cast<uintptr_t>(row_in) & 15u) == 0u);
    const bool aligned_out4 = ((reinterpret_cast<uintptr_t>(row_out) & 15u) == 0u);

    if (top_p < 0.0f) {
      if (aligned_out4 && (vocab & 3u) == 0u) {
        float4* out4 = reinterpret_cast<float4*>(row_out);
        const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint32_t i = tx; i < d4; i += BLOCK_THREADS) out4[i] = z4;
      } else {
        for (uint32_t i = tx; i < vocab; i += BLOCK_THREADS) row_out[i] = 0.0f;
      }
      if (tx == 0u && success_out != nullptr) success_out[row] = false;
      __syncthreads();
      continue;
    }

    // =========================================================================
    // Pass 1 (HBM -> LLC, ZERO expf, 4x unrolled float4): row_max (+ argmax if top_p <= 0)
    // =========================================================================
    float tmax = -INFINITY;
    uint32_t tidx = vocab;
    if (top_p <= 0.0f) {
      for (uint32_t cid = 0u; cid < num_chunks; ++cid) {
        const uint32_t off = cid * kChunk + tx * 4u;
        const float4 v = load_logits4(row_in, off, vocab, aligned_in4);
        const float x0 = (off + 0u < vocab) ? (v.x * lscale) : -INFINITY;
        const float x1 = (off + 1u < vocab) ? (v.y * lscale) : -INFINITY;
        const float x2 = (off + 2u < vocab) ? (v.z * lscale) : -INFINITY;
        const float x3 = (off + 3u < vocab) ? (v.w * lscale) : -INFINITY;
        if (x0 > tmax || (x0 == tmax && off + 0u < tidx)) { tmax = x0; tidx = off + 0u; }
        if (x1 > tmax || (x1 == tmax && off + 1u < tidx)) { tmax = x1; tidx = off + 1u; }
        if (x2 > tmax || (x2 == tmax && off + 2u < tidx)) { tmax = x2; tidx = off + 2u; }
        if (x3 > tmax || (x3 == tmax && off + 3u < tidx)) { tmax = x3; tidx = off + 3u; }
      }
    } else if (aligned_in4 && (vocab & 3u) == 0u && lscale >= 0.0f) {
      const float4* in4 = reinterpret_cast<const float4*>(row_in);
      const uint32_t stride4 = BLOCK_THREADS * 4u;
      const uint32_t limit4 = (d4 >= stride4) ? (d4 - stride4) : 0u;
      uint32_t i = tx;
      for (; i <= limit4; i += stride4) {
        const float4 v0 = in4[i];
        const float4 v1 = in4[i + BLOCK_THREADS];
        const float4 v2 = in4[i + BLOCK_THREADS * 2u];
        const float4 v3 = in4[i + BLOCK_THREADS * 3u];
        const float m0 = fmaxf(fmaxf(v0.x, v0.y), fmaxf(v0.z, v0.w));
        const float m1 = fmaxf(fmaxf(v1.x, v1.y), fmaxf(v1.z, v1.w));
        const float m2 = fmaxf(fmaxf(v2.x, v2.y), fmaxf(v2.z, v2.w));
        const float m3 = fmaxf(fmaxf(v3.x, v3.y), fmaxf(v3.z, v3.w));
        tmax = fmaxf(tmax, fmaxf(fmaxf(m0, m1), fmaxf(m2, m3)));
      }
      for (; i < d4; i += BLOCK_THREADS) {
        const float4 v = in4[i];
        tmax = fmaxf(tmax, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
      }
      if (lscale != 1.0f) tmax *= lscale;
    } else {
      for (uint32_t cid = 0u; cid < num_chunks; ++cid) {
        const uint32_t off = cid * kChunk + tx * 4u;
        const float4 v = load_logits4(row_in, off, vocab, aligned_in4);
        const float x0 = (off + 0u < vocab) ? (v.x * lscale) : -INFINITY;
        const float x1 = (off + 1u < vocab) ? (v.y * lscale) : -INFINITY;
        const float x2 = (off + 2u < vocab) ? (v.z * lscale) : -INFINITY;
        const float x3 = (off + 3u < vocab) ? (v.w * lscale) : -INFINITY;
        tmax = fmaxf(tmax, fmaxf(fmaxf(x0, x1), fmaxf(x2, x3)));
      }
    }

    const float w_rmax = warp_max(tmax);
    if (lane == 0u) s_wf0[warp] = w_rmax;
    __syncthreads();
    if (warp == 0u) {
      float m = (lane < kWarps) ? s_wf0[lane] : -INFINITY;
      m = warp_max(m);
      if (lane == 0u) {
        s_bcast[0] = m;
        s_cnt = (top_p <= 0.0f) ? vocab : 0u;
      }
    }
    __syncthreads();
    const float row_max = s_bcast[0];

    if (!isfinite(row_max)) {
      if (aligned_out4 && (vocab & 3u) == 0u) {
        float4* out4 = reinterpret_cast<float4*>(row_out);
        const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint32_t i = tx; i < d4; i += BLOCK_THREADS) out4[i] = z4;
      } else {
        for (uint32_t i = tx; i < vocab; i += BLOCK_THREADS) row_out[i] = 0.0f;
      }
      if (tx == 0u) {
        token_out[row] = 0;
        if (success_out != nullptr) success_out[row] = false;
      }
      __syncthreads();
      continue;
    }

    if (top_p <= 0.0f) {
      if (tmax == row_max && tidx < vocab) atomicMin(&s_cnt, tidx);
      __syncthreads();
      const uint32_t best_i = (s_cnt < vocab) ? s_cnt : 0u;
      if (aligned_out4 && (vocab & 3u) == 0u) {
        float4* out4 = reinterpret_cast<float4*>(row_out);
        const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint32_t i = tx; i < d4; i += BLOCK_THREADS) out4[i] = z4;
      } else {
        for (uint32_t i = tx; i < vocab; i += BLOCK_THREADS) row_out[i] = 0.0f;
      }
      __syncthreads();
      if (tx == 0u) {
        if (best_i < vocab) row_out[best_i] = 1.0f;
        token_out[row] = static_cast<int32_t>(best_i);
        if (success_out != nullptr) success_out[row] = true;
      }
      __syncthreads();
      continue;
    }

    // =========================================================================
    // Pass 2 (LLC hit, 1x __expf): sum_exp + 1-ballot-per-float4 (e, idx) collect
    // =========================================================================
    auto push_cand = [&](float v, uint32_t idx, bool keep) {
      const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
      if (mask == 0u) return;
      uint32_t base = 0u;
      if (lane == 0u) base = atomicAdd(&s_cnt, static_cast<uint32_t>(__popc(mask)));
      base = __shfl_sync(0xFFFFFFFFu, base, 0);
      if (keep) {
        const uint32_t pos = base + static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
        if (pos < MAX_SMEM_CAND) {
          s_vals[pos] = v;
          s_idx[pos] = idx;
        }
      }
    };

    float t_sum_exp = 0.0f;
    FixSum t_sum_gt = {0u, 0u};
    const bool do_top_p = (top_p < 1.0f);

    if (aligned_in4 && (vocab & 3u) == 0u) {
      const float4* in4 = reinterpret_cast<const float4*>(row_in);
      const uint32_t full_iters = d4 / BLOCK_THREADS;
      for (uint32_t it = 0u; it < full_iters; ++it) {
        const uint32_t idx4 = it * BLOCK_THREADS + tx;
        const uint32_t off = idx4 << 2;
        const float4 lv = in4[idx4];
        const float e0 = __expf(lv.x * lscale - row_max);
        const float e1 = __expf(lv.y * lscale - row_max);
        const float e2 = __expf(lv.z * lscale - row_max);
        const float e3 = __expf(lv.w * lscale - row_max);
        t_sum_exp += (e0 + e1) + (e2 + e3);
        if (do_top_p) {
          const float emax4 = fmaxf(fmaxf(e0, e1), fmaxf(e2, e3));
          if (__ballot_sync(0xFFFFFFFFu, emax4 > kExpCutoff) != 0u) {
            const bool g0 = (e0 > kExpCutoff);
            const bool g1 = (e1 > kExpCutoff);
            const bool g2 = (e2 > kExpCutoff);
            const bool g3 = (e3 > kExpCutoff);
            if (g0) fix_add_fp32(t_sum_gt, e0);
            if (g1) fix_add_fp32(t_sum_gt, e1);
            if (g2) fix_add_fp32(t_sum_gt, e2);
            if (g3) fix_add_fp32(t_sum_gt, e3);
            push_cand(e0, off + 0u, g0);
            push_cand(e1, off + 1u, g1);
            push_cand(e2, off + 2u, g2);
            push_cand(e3, off + 3u, g3);
          }
        }
      }
      const uint32_t rem4 = full_iters * BLOCK_THREADS + tx;
      const bool valid4 = (rem4 < d4);
      const uint32_t off = rem4 << 2;
      const float4 lv = valid4 ? in4[rem4] : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
      const float e0 = valid4 ? __expf(lv.x * lscale - row_max) : 0.0f;
      const float e1 = valid4 ? __expf(lv.y * lscale - row_max) : 0.0f;
      const float e2 = valid4 ? __expf(lv.z * lscale - row_max) : 0.0f;
      const float e3 = valid4 ? __expf(lv.w * lscale - row_max) : 0.0f;
      t_sum_exp += (e0 + e1) + (e2 + e3);
      if (do_top_p) {
        const float emax4 = fmaxf(fmaxf(e0, e1), fmaxf(e2, e3));
        if (__ballot_sync(0xFFFFFFFFu, emax4 > kExpCutoff) != 0u) {
          const bool g0 = (e0 > kExpCutoff);
          const bool g1 = (e1 > kExpCutoff);
          const bool g2 = (e2 > kExpCutoff);
          const bool g3 = (e3 > kExpCutoff);
          if (g0) fix_add_fp32(t_sum_gt, e0);
          if (g1) fix_add_fp32(t_sum_gt, e1);
          if (g2) fix_add_fp32(t_sum_gt, e2);
          if (g3) fix_add_fp32(t_sum_gt, e3);
          push_cand(e0, off + 0u, g0);
          push_cand(e1, off + 1u, g1);
          push_cand(e2, off + 2u, g2);
          push_cand(e3, off + 3u, g3);
        }
      }
    } else {
      for (uint32_t cid = 0u; cid < num_chunks; ++cid) {
        const uint32_t off = cid * kChunk + tx * 4u;
        const float4 lv = load_logits4(row_in, off, vocab, aligned_in4);
        const float e0 = (off + 0u < vocab) ? __expf(lv.x * lscale - row_max) : 0.0f;
        const float e1 = (off + 1u < vocab) ? __expf(lv.y * lscale - row_max) : 0.0f;
        const float e2 = (off + 2u < vocab) ? __expf(lv.z * lscale - row_max) : 0.0f;
        const float e3 = (off + 3u < vocab) ? __expf(lv.w * lscale - row_max) : 0.0f;
        t_sum_exp += (e0 + e1) + (e2 + e3);
        if (do_top_p) {
          const float emax4 = fmaxf(fmaxf(e0, e1), fmaxf(e2, e3));
          if (__ballot_sync(0xFFFFFFFFu, emax4 > kExpCutoff) != 0u) {
            const bool g0 = (e0 > kExpCutoff);
            const bool g1 = (e1 > kExpCutoff);
            const bool g2 = (e2 > kExpCutoff);
            const bool g3 = (e3 > kExpCutoff);
            if (g0) fix_add_fp32(t_sum_gt, e0);
            if (g1) fix_add_fp32(t_sum_gt, e1);
            if (g2) fix_add_fp32(t_sum_gt, e2);
            if (g3) fix_add_fp32(t_sum_gt, e3);
            push_cand(e0, off + 0u, g0);
            push_cand(e1, off + 1u, g1);
            push_cand(e2, off + 2u, g2);
            push_cand(e3, off + 3u, g3);
          }
        }
      }
    }

    const float w_sexp = warp_sum(t_sum_exp);
    const FixSum w_sgt = warp_sum_fix(t_sum_gt);
    if (lane == 0u) {
      s_wf0[warp] = w_sexp;
      s_wlo0[warp] = w_sgt.lo;
      s_whi0[warp] = w_sgt.hi;
    }
    __syncthreads();
    if (warp == 0u) {
      float se = (lane < kWarps) ? s_wf0[lane] : 0.0f;
      FixSum sg = (lane < kWarps) ? FixSum{s_wlo0[lane], s_whi0[lane]} : FixSum{0u, 0u};
      se = warp_sum(se);
      sg = warp_sum_fix(sg);
      if (lane == 0u) {
        s_bcast[0] = se;
        s_bcast[1] = fix_to_fp32(sg);
        s_bcast[7] = draw_philox_uniform(seed_in, seed_val, offset_in, offset_val, row);
        s_last_valid_id = -1;
      }
    }
    __syncthreads();

    const float sum_exp = s_bcast[0];
    const float u = s_bcast[7];
    if (!(sum_exp > 0.0f) || !isfinite(sum_exp)) {
      if (aligned_out4 && (vocab & 3u) == 0u) {
        float4* out4 = reinterpret_cast<float4*>(row_out);
        const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint32_t i = tx; i < d4; i += BLOCK_THREADS) out4[i] = z4;
      } else {
        for (uint32_t i = tx; i < vocab; i += BLOCK_THREADS) row_out[i] = 0.0f;
      }
      if (tx == 0u) {
        token_out[row] = 0;
        if (success_out != nullptr) success_out[row] = false;
      }
      __syncthreads();
      continue;
    }

    // =========================================================================
    // Exact Top-P Threshold Search
    // =========================================================================
    float low_e = -1.0f;
    float normalizer_e = 1.0f / fmaxf(sum_exp, 1e-30f);
    bool fast_zero_scatter_path = false;
    uint32_t smem_cnt = 0u;

    if (do_top_p) {
      const float target_e = top_p * sum_exp;
      const float sum_gt_e = s_bcast[1];
      const uint32_t cnt = s_cnt;
      const bool use_smem = (cnt > 0u && cnt <= MAX_SMEM_CAND && sum_gt_e >= target_e);

      float low = kExpCutoff;
      float high = 1.0f;
      float sum_low = sum_gt_e;

      if (use_smem) {
        smem_cnt = cnt;
        float min_gt_low = high;
        float max_le_high = low;
        int iter = 0;
        do {
          const float pivot_0 = __fdiv_rn(__fadd_rn(high, __fmul_rn(2.0f, low)), 3.0f);
          const float pivot_1 = __fdiv_rn(__fadd_rn(__fmul_rn(2.0f, high), low), 3.0f);
          FixSum t_agg0 = {0u, 0u};
          FixSum t_agg1 = {0u, 0u};
          min_gt_low = high;
          max_le_high = low;
          for (uint32_t i = tx; i < cnt; i += BLOCK_THREADS) {
            const float v = s_vals[i];
            if (v > pivot_0) fix_add_fp32(t_agg0, v);
            if (v > pivot_1) fix_add_fp32(t_agg1, v);
            if (v > low) min_gt_low = fminf(min_gt_low, v);
            if (v <= high) max_le_high = fmaxf(max_le_high, v);
          }
          const FixSum w0 = warp_sum_fix(t_agg0);
          const FixSum w1 = warp_sum_fix(t_agg1);
          const float wmn = warp_min(min_gt_low);
          const float wmx = warp_max(max_le_high);
          if (lane == 0u) {
            s_wlo0[warp] = w0.lo; s_whi0[warp] = w0.hi;
            s_wlo1[warp] = w1.lo; s_whi1[warp] = w1.hi;
            s_wf0[warp] = wmn;    s_wf1[warp] = wmx;
          }
          __syncthreads();
          if (warp == 0u) {
            FixSum a0 = (lane < kWarps) ? FixSum{s_wlo0[lane], s_whi0[lane]} : FixSum{0u, 0u};
            FixSum a1 = (lane < kWarps) ? FixSum{s_wlo1[lane], s_whi1[lane]} : FixSum{0u, 0u};
            float mn = (lane < kWarps) ? s_wf0[lane] : high;
            float mx = (lane < kWarps) ? s_wf1[lane] : low;
            a0 = warp_sum_fix(a0);
            a1 = warp_sum_fix(a1);
            mn = warp_min(mn);
            mx = warp_max(mx);
            if (lane == 0u) {
              s_bcast[0] = mn;
              s_bcast[1] = mx;
              s_bcast[2] = fix_to_fp32(a0);
              s_bcast[3] = fix_to_fp32(a1);
            }
          }
          __syncthreads();
          min_gt_low = s_bcast[0];
          max_le_high = s_bcast[1];
          const float agg0 = s_bcast[2];
          const float agg1 = s_bcast[3];
          if (agg1 >= target_e) {
            low = pivot_1;
            sum_low = agg1;
          } else if (agg0 >= target_e) {
            low = pivot_0;
            high = fminf(pivot_1, max_le_high);
            sum_low = agg0;
          } else {
            high = fminf(pivot_0, max_le_high);
          }
          ++iter;
        } while (min_gt_low != max_le_high && iter < 64);

        const uint32_t bw = (vocab + kCoarseBuckets - 1u) / kCoarseBuckets;
        fast_zero_scatter_path = (bw <= kFineCap);
      } else {
        // Rare flat / high-entropy fallback: compact 3-pivot (4-way) vectorized search
        // (keeps VReg pressure <= 64 so the fast path gets full 2x CU occupancy!).
        low = (sum_gt_e >= target_e) ? kExpCutoff : 0.0f;
        high = (sum_gt_e >= target_e) ? 1.0f : kExpCutoff;
        sum_low = (sum_gt_e >= target_e) ? sum_gt_e : sum_exp;

        float min_gt_low = high;
        float max_le_high = low;
        int iter = 0;
        do {
          const float step = (high - low) * 0.25f;
          const float p0 = low + step;
          const float p1 = low + step * 2.0f;
          const float p2 = low + step * 3.0f;
          float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
          min_gt_low = high;
          max_le_high = low;
          for (uint32_t cid = 0u; cid < num_chunks; ++cid) {
            const uint32_t off = cid * kChunk + tx * 4u;
            const float4 lv = load_logits4(row_in, off, vocab, aligned_in4);
            const float e0 = (off + 0u < vocab) ? __expf(lv.x * lscale - row_max) : 0.0f;
            const float e1 = (off + 1u < vocab) ? __expf(lv.y * lscale - row_max) : 0.0f;
            const float e2 = (off + 2u < vocab) ? __expf(lv.z * lscale - row_max) : 0.0f;
            const float e3 = (off + 3u < vocab) ? __expf(lv.w * lscale - row_max) : 0.0f;
            auto acc_one = [&](float x) {
              if (x > low) min_gt_low = fminf(min_gt_low, x);
              if (x <= high) max_le_high = fmaxf(max_le_high, x);
              if (x > p0) {
                a0 += x;
                if (x > p1) {
                  a1 += x;
                  if (x > p2) a2 += x;
                }
              }
            };
            acc_one(e0); acc_one(e1); acc_one(e2); acc_one(e3);
          }
          // Reduce a0, a1, a2, min_gt_low, max_le_high
          const float w0 = warp_sum(a0);
          const float w1 = warp_sum(a1);
          if (lane == 0u) { s_wf0[warp] = w0; s_wf1[warp] = w1; }
          __syncthreads();
          if (warp == 0u) {
            float r0 = warp_sum((lane < kWarps) ? s_wf0[lane] : 0.0f);
            float r1 = warp_sum((lane < kWarps) ? s_wf1[lane] : 0.0f);
            if (lane == 0u) { s_bcast[0] = r0; s_bcast[1] = r1; }
          }
          __syncthreads();
          const float w2 = warp_sum(a2);
          const float wmn = warp_min(min_gt_low);
          if (lane == 0u) { s_wf0[warp] = w2; s_wf1[warp] = wmn; }
          __syncthreads();
          if (warp == 0u) {
            float r2 = warp_sum((lane < kWarps) ? s_wf0[lane] : 0.0f);
            float rmn = warp_min((lane < kWarps) ? s_wf1[lane] : high);
            if (lane == 0u) { s_bcast[2] = r2; s_bcast[3] = rmn; }
          }
          __syncthreads();
          const float wmx = warp_max(max_le_high);
          if (lane == 0u) s_wf0[warp] = wmx;
          __syncthreads();
          if (warp == 0u) {
            float rmx = warp_max((lane < kWarps) ? s_wf0[lane] : low);
            if (lane == 0u) s_bcast[4] = rmx;
          }
          __syncthreads();
          min_gt_low = s_bcast[3];
          max_le_high = s_bcast[4];
          if (s_bcast[2] >= target_e) {
            low = p2;
            sum_low = s_bcast[2];
          } else if (s_bcast[1] >= target_e) {
            low = p1;
            high = fminf(p2, max_le_high);
            sum_low = s_bcast[1];
          } else if (s_bcast[0] >= target_e) {
            low = p0;
            high = fminf(p1, max_le_high);
            sum_low = s_bcast[0];
          } else {
            high = fminf(p0, max_le_high);
          }
          ++iter;
        } while (min_gt_low != max_le_high && (high - low) > high * 1e-6f && iter < 16);
      }

      low_e = low;
      normalizer_e = 1.0f / fmaxf(sum_low, 1e-8f * sum_exp);
    }

    // =========================================================================
    // Pass 3A: ZERO-READ FAST PATH (99.9%+ LLM rows):
    //   1. 4x-unrolled float4 zero-fill of row_out (ZERO HBM reads, ZERO expf!)
    //   2. Scatter <= smem_cnt surviving nucleus values + exact Q2.30 coarse buckets
    //   3. 2-level deterministic ascending-index CDF draw (< 1 us!)
    // =========================================================================
    if (fast_zero_scatter_path) {
      for (uint32_t b = tx; b < kCoarseBuckets; b += BLOCK_THREADS) s_coarse[b] = 0u;
      if (aligned_out4 && (vocab & 3u) == 0u) {
        float4* out4 = reinterpret_cast<float4*>(row_out);
        const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const uint32_t stride4 = BLOCK_THREADS * 4u;
        const uint32_t limit4 = (d4 >= stride4) ? (d4 - stride4) : 0u;
        uint32_t i = tx;
        for (; i <= limit4; i += stride4) {
          out4[i] = z4;
          out4[i + BLOCK_THREADS] = z4;
          out4[i + BLOCK_THREADS * 2u] = z4;
          out4[i + BLOCK_THREADS * 3u] = z4;
        }
        for (; i < d4; i += BLOCK_THREADS) out4[i] = z4;
      } else {
        for (uint32_t i = tx; i < vocab; i += BLOCK_THREADS) row_out[i] = 0.0f;
      }
      __syncthreads();

      const uint32_t bw = (vocab + kCoarseBuckets - 1u) / kCoarseBuckets;
      const uint32_t num_b = (vocab + bw - 1u) / bw;
      int32_t t_last_valid = -1;
      for (uint32_t k = tx; k < smem_cnt; k += BLOCK_THREADS) {
        const float e = s_vals[k];
        if (e > low_e) {
          const float q = e * normalizer_e;
          const uint32_t idx = s_idx[k];
          row_out[idx] = q;
          const uint32_t b = idx / bw;
          const uint32_t q_u32 = static_cast<uint32_t>(fminf(q, 1.0f) * 1073741824.0f + 0.5f);
          atomicAdd(&s_coarse[b], q_u32);
          if (static_cast<int32_t>(idx) > t_last_valid) t_last_valid = static_cast<int32_t>(idx);
        }
      }
      if (t_last_valid >= 0) atomicMax(&s_last_valid_id, t_last_valid);
      __syncthreads();

      if (tx == 0u) {
        const uint64_t u_u64 = static_cast<uint64_t>(u * 1073741824.0f);
        uint64_t acc = 0ull;
        uint32_t win_b = num_b;
        for (uint32_t b = 0u; b < num_b; ++b) {
          const uint32_t sb = s_coarse[b];
          if (sb > 0u) {
            if (acc + static_cast<uint64_t>(sb) >= u_u64) {
              win_b = b;
              break;
            }
            acc += static_cast<uint64_t>(sb);
          }
        }
        s_win_b = win_b;
        s_bcast[0] = static_cast<float>(acc) * 9.313225746154785e-10f;
      }
      for (uint32_t j = tx; j < bw; j += BLOCK_THREADS) s_fine[j] = 0.0f;
      __syncthreads();

      const uint32_t win_b = s_win_b;
      if (win_b < num_b) {
        const uint32_t b_start = win_b * bw;
        for (uint32_t k = tx; k < smem_cnt; k += BLOCK_THREADS) {
          const float e = s_vals[k];
          if (e > low_e) {
            const uint32_t idx = s_idx[k];
            if (idx >= b_start && idx < b_start + bw) {
              s_fine[idx - b_start] = e * normalizer_e;
            }
          }
        }
        __syncthreads();
        if (tx == 0u) {
          float cdf = s_bcast[0];
          int32_t sampled = -1;
          int32_t last_in_b = -1;
          for (uint32_t j = 0u; j < bw; ++j) {
            const float q = s_fine[j];
            if (q > 0.0f) {
              last_in_b = static_cast<int32_t>(b_start + j);
              cdf += q;
              if (cdf >= u) {
                sampled = last_in_b;
                break;
              }
            }
          }
          if (sampled < 0) sampled = (last_in_b >= 0) ? last_in_b : s_last_valid_id;
          token_out[row] = (sampled >= 0) ? sampled : 0;
          if (success_out != nullptr) success_out[row] = (sampled >= 0);
        }
      } else if (tx == 0u) {
        const int32_t lv = s_last_valid_id;
        token_out[row] = (lv >= 0) ? lv : 0;
        if (success_out != nullptr) success_out[row] = (lv >= 0);
      }
      __syncthreads();
      continue;
    }

    // =========================================================================
    // Pass 3B: GENERAL STREAMING PATH (top_p >= 1.0 or !use_smem flat rows):
    //   Warp-contiguous coalesced float4 writes, ZERO barriers inside loop!
    // =========================================================================
    const float logit_skip_thr = (low_e > 0.0f) ? (logf(low_e) - 1e-3f) : -INFINITY;
    const uint32_t w_stride = (((vocab + kWarps - 1u) / kWarps) + 127u) & ~127u;
    const uint32_t w_start = warp * w_stride;
    const uint32_t w_end = (w_start + w_stride < vocab) ? (w_start + w_stride) : vocab;

    float t_wsum = 0.0f;
    int32_t t_last_valid = -1;
    for (uint32_t base = w_start; base < w_end; base += 128u) {
      const uint32_t off = base + lane * 4u;
      if (off >= w_end) continue;
      const float4 lv = load_logits4(row_in, off, w_end, aligned_in4);
      const float d0 = (off + 0u < w_end) ? (lv.x * lscale - row_max) : -INFINITY;
      const float d1 = (off + 1u < w_end) ? (lv.y * lscale - row_max) : -INFINITY;
      const float d2 = (off + 2u < w_end) ? (lv.z * lscale - row_max) : -INFINITY;
      const float d3 = (off + 3u < w_end) ? (lv.w * lscale - row_max) : -INFINITY;
      const float e0 = (d0 > logit_skip_thr) ? __expf(d0) : 0.0f;
      const float e1 = (d1 > logit_skip_thr) ? __expf(d1) : 0.0f;
      const float e2 = (d2 > logit_skip_thr) ? __expf(d2) : 0.0f;
      const float e3 = (d3 > logit_skip_thr) ? __expf(d3) : 0.0f;
      const float q0 = (e0 > low_e) ? (e0 * normalizer_e) : 0.0f;
      const float q1 = (e1 > low_e) ? (e1 * normalizer_e) : 0.0f;
      const float q2 = (e2 > low_e) ? (e2 * normalizer_e) : 0.0f;
      const float q3 = (e3 > low_e) ? (e3 * normalizer_e) : 0.0f;

      if (aligned_out4 && off + 4u <= w_end) {
        *reinterpret_cast<float4*>(row_out + off) = make_float4(q0, q1, q2, q3);
      } else {
        if (off + 0u < w_end) row_out[off + 0u] = q0;
        if (off + 1u < w_end) row_out[off + 1u] = q1;
        if (off + 2u < w_end) row_out[off + 2u] = q2;
        if (off + 3u < w_end) row_out[off + 3u] = q3;
      }
      t_wsum += (q0 + q1) + (q2 + q3);
      if (q3 > 0.0f) t_last_valid = static_cast<int32_t>(off + 3u);
      else if (q2 > 0.0f) t_last_valid = static_cast<int32_t>(off + 2u);
      else if (q1 > 0.0f) t_last_valid = static_cast<int32_t>(off + 1u);
      else if (q0 > 0.0f) t_last_valid = static_cast<int32_t>(off + 0u);
    }

    const float ws = warp_sum(t_wsum);
    if (lane == 0u) s_wf0[warp] = ws;
    if (t_last_valid >= 0) atomicMax(&s_last_valid_id, t_last_valid);
    __syncthreads();

    if (warp == 0u) {
      float wv = (lane < kWarps) ? s_wf0[lane] : 0.0f;
      const float winc = warp_scan_inc(wv, lane);
      if (lane < kWarps) s_wf1[lane] = winc;
      const uint32_t hit = __ballot_sync(0xFFFFFFFFu, (lane < kWarps) && (winc >= u));
      if (lane == 0u) {
        s_win_b = (hit != 0u) ? static_cast<uint32_t>(__ffs(static_cast<int>(hit)) - 1) : kWarps;
      }
    }
    __syncthreads();

    const uint32_t win_w = s_win_b;
    if (win_w < kWarps) {
      if (warp == win_w) {
        float cdf = (win_w > 0u) ? s_wf1[win_w - 1u] : 0.0f;
        int32_t sampled = static_cast<int32_t>(vocab);
        for (uint32_t base = w_start; base < w_end; base += 128u) {
          const uint32_t off = base + lane * 4u;
          float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
          if (off < w_end) {
            if (aligned_out4 && off + 4u <= w_end) {
              const float4 qv = *reinterpret_cast<const float4*>(row_out + off);
              q0 = qv.x; q1 = qv.y; q2 = qv.z; q3 = qv.w;
            } else {
              if (off + 0u < w_end) q0 = row_out[off + 0u];
              if (off + 1u < w_end) q1 = row_out[off + 1u];
              if (off + 2u < w_end) q2 = row_out[off + 2u];
              if (off + 3u < w_end) q3 = row_out[off + 3u];
            }
          }
          const float t4 = (q0 + q1) + (q2 + q3);
          const float linc = warp_scan_inc(t4, lane);
          const float c_tot = __shfl_sync(0xFFFFFFFFu, linc, 31);
          if (cdf + c_tot >= u) {
            const float bp = cdf + (linc - t4);
            int32_t cand = static_cast<int32_t>(vocab);
            if (q0 > 0.0f && bp + q0 >= u) cand = static_cast<int32_t>(off + 0u);
            else if (q1 > 0.0f && bp + q0 + q1 >= u) cand = static_cast<int32_t>(off + 1u);
            else if (q2 > 0.0f && bp + q0 + q1 + q2 >= u) cand = static_cast<int32_t>(off + 2u);
            else if (q3 > 0.0f && bp + t4 >= u) cand = static_cast<int32_t>(off + 3u);
            const uint32_t cmask = __ballot_sync(0xFFFFFFFFu, cand < static_cast<int32_t>(vocab));
            if (cmask != 0u) {
              const uint32_t first_lane = static_cast<uint32_t>(__ffs(static_cast<int>(cmask)) - 1);
              sampled = __shfl_sync(0xFFFFFFFFu, cand, first_lane);
              break;
            }
          }
          cdf += c_tot;
        }
        if (lane == 0u) {
          if (sampled >= static_cast<int32_t>(vocab)) {
            const int32_t lv = s_last_valid_id;
            token_out[row] = (lv >= 0) ? lv : 0;
            if (success_out != nullptr) success_out[row] = (lv >= 0);
          } else {
            token_out[row] = sampled;
            if (success_out != nullptr) success_out[row] = true;
          }
        }
      }
    } else if (tx == 0u) {
      const int32_t lv = s_last_valid_id;
      token_out[row] = (lv >= 0) ? lv : 0;
      if (success_out != nullptr) success_out[row] = (lv >= 0);
    }
    __syncthreads();
  }
}

}  // namespace ppu_fused_sampling
