#pragma once

#include <stdint.h>
#include <math.h>

namespace ppu_dspark_markov_fused {

__device__ __forceinline__ float warp_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 16));
  v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 8));
  v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
  v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
  v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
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

__device__ __forceinline__ float warp_scan_inc(float v, int lane) {
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const float n = __shfl_up_sync(0xFFFFFFFFu, v, off);
    if (lane >= off) v += n;
  }
  return v;
}

// Fuses 4 launches per DSpARK Markov stochastic step into ONE 39-CU-saturated kernel:
//   stage2 (row LSE) + softmax_chunk_cdf + sample_from_chunks + d2t_map + tokens_out write!
// Grid = (batch, kSplits) where kSplits spreads work across ~39-48 CUs (256 threads/CTA).
// Each CTA computes (row_max, row_inv_sum) from tiny L2-resident part_max/part_sum[num_blocks],
// streams its slice of 1024-element chunks with float4 vectorization, writes chunk_sum,
// and the last CTA to finish row b via atomicAdd(&row_done[b], 1) samples tok, applies d2t_map,
// writes prev_next[b] & tokens_out[b, step], and resets row_done[b] = 0 (graph-replay safe).
template <bool HAS_D2T, typename D2tT>
__global__ __launch_bounds__(256, 8)
void dspark_markov_lse_softmax_sample_d2t_kernel(
    const float* __restrict__ part_max,     // [B, stride_part_b]
    const float* __restrict__ part_sum,     // [B, stride_part_b]
    float* __restrict__ buf,                // [B, stride_buf_b] in-place logits -> probs
    float* __restrict__ chunk_sum,          // [B, stride_chunk_b]
    const float* __restrict__ u_step,       // [B]
    const D2tT* __restrict__ d2t_map,       // [V_draft] or nullptr
    int64_t* __restrict__ prev_out,         // [B] int64 for next step
    int32_t* __restrict__ tokens_out,       // [B, propose_step] int32
    int32_t* __restrict__ row_done,         // [B] zero-initialized atomic counter
    int vocab,
    int num_blocks,
    int num_chunks,
    int stride_part_b,
    int stride_buf_b,
    int stride_chunk_b,
    int propose_step,
    int step_idx) {
  constexpr int kThreads = 256;
  constexpr int kWarps = 8;
  constexpr int kChunk = 1024;
  const int b = blockIdx.x;
  const int split = blockIdx.y;
  const int num_splits = gridDim.y;
  const int tx = threadIdx.x;
  const int warp = tx >> 5;
  const int lane = tx & 31;

  __shared__ float s_w[kWarps];
  __shared__ float s_rmax;
  __shared__ float s_rinv;
  __shared__ int s_last;

  // 1. Reduce row LSE from part_max / part_sum [num_blocks] (~505 floats, L2-hot)
  const float* pm = part_max + static_cast<int64_t>(b) * stride_part_b;
  const float* ps = part_sum + static_cast<int64_t>(b) * stride_part_b;
  float tmax = -INFINITY;
  for (int i = tx; i < num_blocks; i += kThreads) {
    tmax = fmaxf(tmax, __ldg(pm + i));
  }
  tmax = warp_max(tmax);
  if (lane == 0) s_w[warp] = tmax;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < kWarps) ? s_w[lane] : -INFINITY;
    v = warp_max(v);
    if (lane == 0) s_rmax = (v == -INFINITY) ? 0.0f : v;
  }
  __syncthreads();
  const float rmax = s_rmax;

  float tsum = 0.0f;
  for (int i = tx; i < num_blocks; i += kThreads) {
    const float m = __ldg(pm + i);
    if (m > -INFINITY) {
      tsum += __ldg(ps + i) * expf(m - rmax);
    }
  }
  tsum = warp_sum(tsum);
  if (lane == 0) s_w[warp] = tsum;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < kWarps) ? s_w[lane] : 0.0f;
    v = warp_sum(v);
    if (lane == 0) s_rinv = 1.0f / fmaxf(v, 1.0e-30f);
  }
  __syncthreads();
  const float rinv = s_rinv;

  // 2. Transform this split's 1024-element chunks in-place (float4 vectorized) & store chunk_sum
  float* row_buf = buf + static_cast<int64_t>(b) * stride_buf_b;
  float* row_csum = chunk_sum + static_cast<int64_t>(b) * stride_chunk_b;
  const bool aligned16 = (reinterpret_cast<uintptr_t>(row_buf) & 15u) == 0u;

  const int c_start = (split * num_chunks) / num_splits;
  const int c_end = ((split + 1) * num_chunks) / num_splits;
  for (int cid = c_start; cid < c_end; ++cid) {
    const int base = cid * kChunk;
    const int off = base + tx * 4;
    float lsum = 0.0f;
    if (aligned16 && off + 4 <= vocab) {
      const float4 x4 = *reinterpret_cast<const float4*>(row_buf + off);
      float4 p4;
      p4.x = expf(x4.x - rmax) * rinv;
      p4.y = expf(x4.y - rmax) * rinv;
      p4.z = expf(x4.z - rmax) * rinv;
      p4.w = expf(x4.w - rmax) * rinv;
      *reinterpret_cast<float4*>(row_buf + off) = p4;
      lsum = (p4.x + p4.y) + (p4.z + p4.w);
    } else if (off < vocab) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int idx = off + j;
        if (idx < vocab) {
          const float p = expf(row_buf[idx] - rmax) * rinv;
          row_buf[idx] = p;
          lsum += p;
        }
      }
    }
    lsum = warp_sum(lsum);
    if (lane == 0) s_w[warp] = lsum;
    __syncthreads();
    if (warp == 0) {
      float v = (lane < kWarps) ? s_w[lane] : 0.0f;
      v = warp_sum(v);
      if (lane == 0) row_csum[cid] = v;
    }
    __syncthreads();
  }

  // 3. Last finishing split for row b samples token & applies d2t_map
  __threadfence();
  if (tx == 0) {
    const int done = atomicAdd(row_done + b, 1) + 1;
    s_last = (done == num_splits) ? 1 : 0;
  }
  __syncthreads();
  if (!s_last) return;

  // Scan chunk_sum[0..num_chunks-1] (num_chunks <= 256 for V <= 262144; handle general via block scan)
  volatile const float* v_csum = row_csum;
  float cval = (tx < num_chunks) ? v_csum[tx] : 0.0f;
  float w_inc = warp_scan_inc(cval, lane);
  if (lane == 31) s_w[warp] = w_inc;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < kWarps) ? s_w[lane] : 0.0f;
    v = warp_scan_inc(v, lane);
    if (lane < kWarps) s_w[lane] = v;
  }
  __syncthreads();
  const float total_mass = s_w[kWarps - 1];
  const float ccdf_inc = ((warp > 0) ? s_w[warp - 1] : 0.0f) + w_inc;
  const float ccdf_exc = ccdf_inc - cval;
  const float u_raw = u_step[b];
  const float u = fminf(u_raw, 0.99999988f) * total_mass;

  // Find winning chunk (exact match to sum(ccdf < u), clamped to num_chunks - 1)
  __shared__ int s_win_c;
  __shared__ float s_prev_cdf;
  if (tx == 0) {
    s_win_c = num_chunks - 1;
    s_prev_cdf = 0.0f;
  }
  __syncthreads();
  const int lt_chunk = (tx < num_chunks && ccdf_inc < u) ? 1 : 0;
  const int w_lt = __popc(__ballot_sync(0xFFFFFFFFu, lt_chunk));
  __shared__ int s_wlt[kWarps];
  if (lane == 0) s_wlt[warp] = w_lt;
  __syncthreads();
  if (tx == 0) {
    int win = 0;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) win += s_wlt[w];
    if (win >= num_chunks) win = num_chunks - 1;
    s_win_c = win;
  }
  __syncthreads();
  const int win_c = s_win_c;
  if (tx == win_c) s_prev_cdf = ccdf_exc;
  __syncthreads();
  const float rem = fmaxf(u - s_prev_cdf, 0.0f);

  // Scan the 1024-element winning chunk (4 consecutive elements per thread -> 256 threads)
  const int cbase = win_c * kChunk;
  const int eoff = cbase + tx * 4;
  float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
  volatile const float* v_buf = row_buf;
  if (eoff + 0 < vocab) p0 = v_buf[eoff + 0];
  if (eoff + 1 < vocab) p1 = v_buf[eoff + 1];
  if (eoff + 2 < vocab) p2 = v_buf[eoff + 2];
  if (eoff + 3 < vocab) p3 = v_buf[eoff + 3];
  const float t4 = (p0 + p1) + (p2 + p3);
  const float wt_inc = warp_scan_inc(t4, lane);
  if (lane == 31) s_w[warp] = wt_inc;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < kWarps) ? s_w[lane] : 0.0f;
    v = warp_scan_inc(v, lane);
    if (lane < kWarps) s_w[lane] = v;
  }
  __syncthreads();
  const float pref = ((warp > 0) ? s_w[warp - 1] : 0.0f) + (wt_inc - t4);
  int cnt = 0;
  if (eoff + 0 < vocab && pref + p0 < rem) ++cnt;
  if (eoff + 1 < vocab && pref + p0 + p1 < rem) ++cnt;
  if (eoff + 2 < vocab && pref + p0 + p1 + p2 < rem) ++cnt;
  if (eoff + 3 < vocab && pref + t4 < rem) ++cnt;
  // Warp sum of cnt
  int csum_w = cnt;
  csum_w += __shfl_xor_sync(0xFFFFFFFFu, csum_w, 16);
  csum_w += __shfl_xor_sync(0xFFFFFFFFu, csum_w, 8);
  csum_w += __shfl_xor_sync(0xFFFFFFFFu, csum_w, 4);
  csum_w += __shfl_xor_sync(0xFFFFFFFFu, csum_w, 2);
  csum_w += __shfl_xor_sync(0xFFFFFFFFu, csum_w, 1);
  if (lane == 0) s_wlt[warp] = csum_w;
  __syncthreads();

  if (tx == 0) {
    int rel = 0;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) rel += s_wlt[w];
    int tok = cbase + rel;
    if (tok >= vocab) tok = vocab - 1;
    int64_t mapped = static_cast<int64_t>(tok);
    if constexpr (HAS_D2T) {
      mapped = static_cast<int64_t>(d2t_map[tok]);
    }
    prev_out[b] = mapped;
    tokens_out[b * propose_step + step_idx] = static_cast<int32_t>(mapped);
    row_done[b] = 0;  // Ready for next step & CUDA Graph replay!
  }
}


// ---------------------------------------------------------------------------
// Chain-E Part 1 (v2): Native HGGC tc02 BF16 MMA + TIX .rt bypass + coalesced
// 128-byte float4 epilogue for DSpARK Markov Stage 1 (B <= 16, K_DIM % 32 == 0).
// - Streams 66.2 MB markov_w2 via 128-bit ppu.ld.global.rt.v4.u32 into per-warp
//   s_B[8][16][20] (ZERO shuffles, ZERO LLC eviction so out_step stays LLC-hot!).
// - Reuses the same TSM union as s_C[16][132] (~18.8 KiB total TSM <= 24 KiB)
//   so 1 warp per row reads prop & writes out in full 128B-coalesced float4 bursts
//   with fast warp-max + __expf online softmax reduction!
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint4 ld_global_rt_u4(const void* ptr) {
  uint4 v;
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
  asm volatile("ppu.ld.global.rt.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
#else
  v = *reinterpret_cast<const uint4*>(ptr);
#endif
  return v;
}

__device__ __forceinline__ void tc02_mma_m16n16k16_bf16(
    float (&d)[8],
    const uint32_t (&a)[4],
    const uint32_t (&b)[4]) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
  asm volatile(
      "ppu.tc02.mma.sync.aligned.m16n16k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, "
      "{%16,%17,%18,%19,%20,%21,%22,%23};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]),
        "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]),
        "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]),
        "f"(d[4]), "f"(d[5]), "f"(d[6]), "f"(d[7]));
#else
  (void)d; (void)a; (void)b;
#endif
}

__device__ __forceinline__ void online_softmax_merge(float& m_a, float& s_a, float m_b, float s_b) {
  if (m_b == -INFINITY) return;
  if (m_a == -INFINITY) {
    m_a = m_b;
    s_a = s_b;
    return;
  }
  if (m_b > m_a) {
    s_a = s_a * __expf(m_a - m_b) + s_b;
    m_a = m_b;
  } else {
    s_a += s_b * __expf(m_b - m_a);
  }
}

template <int K_DIM>
__global__ __launch_bounds__(256, 4)
void dspark_markov_tc02_stage1_kernel(
    const int64_t* __restrict__ prev_tokens,  // [B]
    const uint16_t* __restrict__ w1,          // [W1_V, stride_w1_v] bf16 as u16
    const uint16_t* __restrict__ w2,          // [V, stride_w2_v] bf16 as u16
    const float* __restrict__ prop,           // [B, stride_prop_b]
    const float* __restrict__ inv_temp,       // [B]
    float* __restrict__ out,                  // [B, stride_out_b]
    float* __restrict__ part_max,             // [B, stride_part_b]
    float* __restrict__ part_sum,             // [B, stride_part_b]
    int vocab,
    int w1_vocab,
    int batch,
    int stride_w1_v,
    int stride_w2_v,
    int stride_prop_b,
    int stride_out_b,
    int stride_part_b) {
  static_assert(K_DIM % 32 == 0 && K_DIM <= 256);
  constexpr int kWarps = 8;
  constexpr int kHalfK = K_DIM / 2;
  constexpr int kSmAStride = kHalfK + 4;   // 132 u32 = 528B (bank & 4-group conflict free)
  constexpr int kSmBStride = 20;           // 16 u32 active + 4 pad = 80B/row (1280B/warp)
  constexpr int kSmCStride = 132;          // 128 f32 active + 4 pad = 528B/row

  const int tx = threadIdx.x;
  const int warp = tx >> 5;
  const int lane = tx & 31;
  const int t_row = lane >> 2;             // 0..7
  const int t_col = lane & 3;              // 0..3

  __shared__ uint32_t s_A[16][kSmAStride];
  __shared__ int64_t s_tok[16];
  __shared__ float s_inv_t[16];
  __shared__ union {
    uint32_t s_B[kWarps][16][kSmBStride];
    float s_C[16][kSmCStride];
  } smem;

  // 1. Gather A = w1[prev_tokens[0..B-1], 0..K_DIM-1] ONCE per CTA into TSM (~8.4 KiB)
  if (tx < 16) {
    if (tx < batch) {
      const int64_t t = prev_tokens[tx];
      s_tok[tx] = (t >= 0 && t < w1_vocab) ? t : -1;
      s_inv_t[tx] = inv_temp[tx];
    } else {
      s_tok[tx] = -1;
      s_inv_t[tx] = 1.0f;
    }
  }
  __syncthreads();

  constexpr int kU4PerRow = K_DIM / 8;
  constexpr int kTotU4 = 16 * kU4PerRow;
  for (int idx = tx; idx < kTotU4; idx += 256) {
    const int m = idx / kU4PerRow;
    const int u = idx % kU4PerRow;
    const int64_t tok = s_tok[m];
    uint4 v = {0u, 0u, 0u, 0u};
    if (tok >= 0) {
      v = *reinterpret_cast<const uint4*>(w1 + tok * stride_w1_v + u * 8);
    }
    uint32_t* dst = &s_A[m][u * 4];
    dst[0] = v.x;
    dst[1] = v.y;
    dst[2] = v.z;
    dst[3] = v.w;
  }
  __syncthreads();

  const int m0 = t_row;
  const int m1 = t_row + 8;
  const int c_off0 = warp * 16 + t_col * 2;
  const int c_off1 = c_off0 + 8;

  // Warp w owns rows w (0..7) and w+8 (8..15) in the coalesced 128-col epilogue!
  const int row_a = warp;
  const int row_b = warp + 8;
  const bool has_a = (row_a < batch);
  const bool has_b = (row_b < batch);
  const float inv_ta = s_inv_t[row_a];
  const float inv_tb = s_inv_t[row_b];
  float rmax_a = -INFINITY, rsum_a = 0.0f;
  float rmax_b = -INFINITY, rsum_b = 0.0f;

  // 2. Persistent CTA-tile loop: 128 contiguous vocab cols per iteration
  const int num_cta_tiles = (vocab + 127) >> 7;
  for (int cta_tile = blockIdx.x; cta_tile < num_cta_tiles; cta_tile += gridDim.x) {
    const int n_cta = cta_tile << 7;
    const int n_base = n_cta + (warp << 4);
    const int n_row0 = n_base + t_row;
    const int n_row1 = n_base + t_row + 8;
    const bool valid_n0 = (n_row0 < vocab);
    const bool valid_n1 = (n_row1 < vocab);
    const uint16_t* w2_r0 = w2 + static_cast<int64_t>(n_row0) * stride_w2_v;
    const uint16_t* w2_r1 = w2 + static_cast<int64_t>(n_row1) * stride_w2_v;

    float d[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    uint4 u0_cur = valid_n0 ? ld_global_rt_u4(w2_r0 + t_col * 8) : make_uint4(0, 0, 0, 0);
    uint4 u1_cur = valid_n1 ? ld_global_rt_u4(w2_r1 + t_col * 8) : make_uint4(0, 0, 0, 0);

#pragma unroll
    for (int k_blk = 0; k_blk < K_DIM; k_blk += 32) {
      // Store current 16x32 BF16 tile into per-warp s_B (0 bank conflict, 0 shuffles!)
      uint32_t* sb0 = &smem.s_B[warp][t_row][t_col * 4];
      sb0[0] = u0_cur.x; sb0[1] = u0_cur.y; sb0[2] = u0_cur.z; sb0[3] = u0_cur.w;
      uint32_t* sb1 = &smem.s_B[warp][t_row + 8][t_col * 4];
      sb1[0] = u1_cur.x; sb1[1] = u1_cur.y; sb1[2] = u1_cur.z; sb1[3] = u1_cur.w;

      // Issue next .rt 128-bit HBM prefetch BEFORE MMAs to hide latency!
      uint4 u0_nxt = {0u, 0u, 0u, 0u};
      uint4 u1_nxt = {0u, 0u, 0u, 0u};
      if (k_blk + 32 < K_DIM) {
        u0_nxt = valid_n0 ? ld_global_rt_u4(w2_r0 + k_blk + 32 + t_col * 8) : make_uint4(0, 0, 0, 0);
        u1_nxt = valid_n1 ? ld_global_rt_u4(w2_r1 + k_blk + 32 + t_col * 8) : make_uint4(0, 0, 0, 0);
      }
      __syncwarp();

      // MMA #1: k = k_blk .. k_blk + 15
      {
        const int ku = k_blk >> 1;
        uint32_t a[4];
        a[0] = s_A[m0][ku + t_col];
        a[1] = s_A[m1][ku + t_col];
        a[2] = s_A[m0][ku + 4 + t_col];
        a[3] = s_A[m1][ku + 4 + t_col];
        uint32_t b[4];
        b[0] = smem.s_B[warp][t_row][t_col];
        b[1] = smem.s_B[warp][t_row][4 + t_col];
        b[2] = smem.s_B[warp][t_row + 8][t_col];
        b[3] = smem.s_B[warp][t_row + 8][4 + t_col];
        tc02_mma_m16n16k16_bf16(d, a, b);
      }

      // MMA #2: k = k_blk + 16 .. k_blk + 31
      {
        const int ku = (k_blk + 16) >> 1;
        uint32_t a[4];
        a[0] = s_A[m0][ku + t_col];
        a[1] = s_A[m1][ku + t_col];
        a[2] = s_A[m0][ku + 4 + t_col];
        a[3] = s_A[m1][ku + 4 + t_col];
        uint32_t b[4];
        b[0] = smem.s_B[warp][t_row][8 + t_col];
        b[1] = smem.s_B[warp][t_row][12 + t_col];
        b[2] = smem.s_B[warp][t_row + 8][8 + t_col];
        b[3] = smem.s_B[warp][t_row + 8][12 + t_col];
        tc02_mma_m16n16k16_bf16(d, a, b);
      }
      __syncwarp();

      u0_cur = u0_nxt;
      u1_cur = u1_nxt;
    }

    // 3. Switch union s_B -> s_C and write 16x128 accumulators into TSM
    __syncthreads();
    smem.s_C[m0][c_off0]     = d[0];
    smem.s_C[m0][c_off0 + 1] = d[1];
    smem.s_C[m1][c_off0]     = d[2];
    smem.s_C[m1][c_off0 + 1] = d[3];
    smem.s_C[m0][c_off1]     = d[4];
    smem.s_C[m0][c_off1 + 1] = d[5];
    smem.s_C[m1][c_off1]     = d[6];
    smem.s_C[m1][c_off1 + 1] = d[7];
    __syncthreads();

    // 4. 100% 128-byte coalesced float4 epilogue: warp w processes 128 cols of row w (and row w+8)
    const int col4 = n_cta + lane * 4;
    const bool full_tile = (n_cta + 128 <= vocab);

    auto epilogue_row = [&](int r, float inv_t, float& rmax, float& rsum) {
      const float* pr = prop + static_cast<int64_t>(r) * stride_prop_b;
      float* ou = out + static_cast<int64_t>(r) * stride_out_b;
      const float4 acc4 = *reinterpret_cast<const float4*>(&smem.s_C[r][lane * 4]);
      float s0 = -INFINITY, s1 = -INFINITY, s2 = -INFINITY, s3 = -INFINITY;
      if (full_tile) {
        const float4 p4 = *reinterpret_cast<const float4*>(pr + col4);
        s0 = (acc4.x + p4.x) * inv_t;
        s1 = (acc4.y + p4.y) * inv_t;
        s2 = (acc4.z + p4.z) * inv_t;
        s3 = (acc4.w + p4.w) * inv_t;
        *reinterpret_cast<float4*>(ou + col4) = make_float4(s0, s1, s2, s3);
      } else {
        if (col4 + 0 < vocab) { s0 = (acc4.x + pr[col4 + 0]) * inv_t; ou[col4 + 0] = s0; }
        if (col4 + 1 < vocab) { s1 = (acc4.y + pr[col4 + 1]) * inv_t; ou[col4 + 1] = s1; }
        if (col4 + 2 < vocab) { s2 = (acc4.z + pr[col4 + 2]) * inv_t; ou[col4 + 2] = s2; }
        if (col4 + 3 < vocab) { s3 = (acc4.w + pr[col4 + 3]) * inv_t; ou[col4 + 3] = s3; }
      }
      float tmax = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
      tmax = warp_max(tmax);
      float tsum = 0.0f;
      if (tmax > -INFINITY) {
        if (s0 > -INFINITY) tsum += __expf(s0 - tmax);
        if (s1 > -INFINITY) tsum += __expf(s1 - tmax);
        if (s2 > -INFINITY) tsum += __expf(s2 - tmax);
        if (s3 > -INFINITY) tsum += __expf(s3 - tmax);
        tsum = warp_sum(tsum);
        online_softmax_merge(rmax, rsum, tmax, tsum);
      }
    };

    if (has_a) epilogue_row(row_a, inv_ta, rmax_a, rsum_a);
    if (has_b) epilogue_row(row_b, inv_tb, rmax_b, rsum_b);

    // Protect union s_C -> s_B reuse on next iteration
    __syncthreads();
  }

  // 5. Store per-CTA partial stats directly (no extra cross-warp reduction!)
  if (lane == 0) {
    if (has_a) {
      part_max[static_cast<int64_t>(row_a) * stride_part_b + blockIdx.x] = rmax_a;
      part_sum[static_cast<int64_t>(row_a) * stride_part_b + blockIdx.x] = rsum_a;
    }
    if (has_b) {
      part_max[static_cast<int64_t>(row_b) * stride_part_b + blockIdx.x] = rmax_b;
      part_sum[static_cast<int64_t>(row_b) * stride_part_b + blockIdx.x] = rsum_b;
    }
  }
}

}  // namespace ppu_dspark_markov_fused
