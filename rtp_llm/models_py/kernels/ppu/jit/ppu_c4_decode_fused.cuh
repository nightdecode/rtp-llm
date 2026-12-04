#pragma once

#include <float.h>
#include <math.h>
#include <stdint.h>

namespace ppu_c4_decode_fused {

__device__ __forceinline__ int32_t read_meta_i32(const void* ptr, int64_t idx, bool is_i64) {
  if (is_i64) {
    return static_cast<int32_t>(static_cast<const int64_t*>(ptr)[idx]);
  }
  return static_cast<const int32_t*>(ptr)[idx];
}

__device__ __forceinline__ float warp_sum(float v) {
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
  return v;
}

__device__ __forceinline__ float subwarp8_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
  v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
  v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
  return v;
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

__device__ __forceinline__ void c4_write_512_warp(float* __restrict__ dst, const float* __restrict__ src, int lane) {
  const float4* src4 = reinterpret_cast<const float4*>(src);
  float4* dst4 = reinterpret_cast<float4*>(dst);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    dst4[i * 32 + lane] = src4[i * 32 + lane];
  }
}

// Register-lean 2-pass exact match for c4_reduce<C4Trait<128>, float, float, true>
// + norm_rope_store_indexer_fp4<float, CompressDecode, 6, false, true>.
__device__ __forceinline__ void c4_reduce_norm_rope_fp4_store_warp(
    const float* __restrict__ state,
    const float* __restrict__ ape,
    const float* __restrict__ weight,
    const float* __restrict__ freqs_cis,
    uint8_t* __restrict__ kvcache,
    float eps,
    int32_t seq,
    int32_t page0,
    int32_t page1,
    int32_t out_loc,
    int lane) {
  if (out_loc < 0) return;
  const bool should_overlap = (seq > 4);
  const float* p0_base = state + static_cast<int64_t>(page0) * 2048;
  const float* p1_base = state + static_cast<int64_t>(page1) * 2048;

  // Pass 1: compute biased scores[4][8] and per-channel max_v[4] (~36 VRegs, 0 spill).
  float score_f[4][8];
  float max_v[4];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float4 b4 = *reinterpret_cast<const float4*>(ape + j * 128 + lane * 4);
    float4 s4;
    if (j < 4) {
      if (should_overlap) {
        s4 = *reinterpret_cast<const float4*>(p0_base + j * 512 + 256 + lane * 4);
      } else {
        s4 = make_float4(-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX);
      }
    } else {
      s4 = *reinterpret_cast<const float4*>(p1_base + (j - 4) * 512 + 128 + 256 + lane * 4);
    }
    const float v0 = s4.x + b4.x;
    const float v1 = s4.y + b4.y;
    const float v2 = s4.z + b4.z;
    const float v3 = s4.w + b4.w;
    score_f[0][j] = v0;
    score_f[1][j] = v1;
    score_f[2][j] = v2;
    score_f[3][j] = v3;
    if (j == 0) {
      max_v[0] = v0;
      max_v[1] = v1;
      max_v[2] = v2;
      max_v[3] = v3;
    } else {
      max_v[0] = fmaxf(max_v[0], v0);
      max_v[1] = fmaxf(max_v[1], v1);
      max_v[2] = fmaxf(max_v[2], v2);
      max_v[3] = fmaxf(max_v[3], v3);
    }
  }

  // Pass 2: weighted sum using exact __expf and __fdividef (matches kExplicitFastMath=true).
  float sum_prod[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float sum_exp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    float4 kv4;
    if (j < 4) {
      if (should_overlap) {
        kv4 = *reinterpret_cast<const float4*>(p0_base + j * 512 + lane * 4);
      } else {
        kv4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      }
    } else {
      kv4 = *reinterpret_cast<const float4*>(p1_base + (j - 4) * 512 + 128 + lane * 4);
    }
    const float e0 = __expf(score_f[0][j] - max_v[0]);
    const float e1 = __expf(score_f[1][j] - max_v[1]);
    const float e2 = __expf(score_f[2][j] - max_v[2]);
    const float e3 = __expf(score_f[3][j] - max_v[3]);
    sum_prod[0] += kv4.x * e0;
    sum_exp[0] += e0;
    sum_prod[1] += kv4.y * e1;
    sum_exp[1] += e1;
    sum_prod[2] += kv4.z * e2;
    sum_exp[2] += e2;
    sum_prod[3] += kv4.w * e3;
    sum_exp[3] += e3;
  }

  float data[4];
  data[0] = __fdividef(sum_prod[0], sum_exp[0]);
  data[1] = __fdividef(sum_prod[1], sum_exp[1]);
  data[2] = __fdividef(sum_prod[2], sum_exp[2]);
  data[3] = __fdividef(sum_prod[3], sum_exp[3]);

  // Part 1: RMSNorm over 128 dims
  const float4 w4 = *reinterpret_cast<const float4*>(weight + lane * 4);
  float ssq = data[0] * data[0] + data[1] * data[1] + data[2] * data[2] + data[3] * data[3];
  ssq = warp_sum(ssq);
  const float nf = rsqrtf(ssq * (1.0f / 128.0f) + eps);
  data[0] = data[0] * nf * w4.x;
  data[1] = data[1] * nf * w4.y;
  data[2] = data[2] * nf * w4.z;
  data[3] = data[3] * nf * w4.w;

  // Part 2: RoPE on upper half (lanes 16..31)
  if (lane >= 16) {
    const int32_t position = seq - 4;
    const float4 freq = *reinterpret_cast<const float4*>(
        freqs_cis + static_cast<int64_t>(position) * 64 + (lane - 16) * 4);
    const float xr = data[0], xi = data[1], yr = data[2], yi = data[3];
    data[0] = xr * freq.x - xi * freq.y;
    data[1] = xr * freq.y + xi * freq.x;
    data[2] = yr * freq.z - yi * freq.w;
    data[3] = yr * freq.w + yi * freq.z;
  }

  // Part 3: 128-point Walsh-Hadamard transform
  {
    const float a0 = data[0], a1 = data[1], a2 = data[2], a3 = data[3];
    data[0] = a0 + a1;
    data[1] = a0 - a1;
    data[2] = a2 + a3;
    data[3] = a2 - a3;
  }
  {
    const float a0 = data[0], a1 = data[1], a2 = data[2], a3 = data[3];
    data[0] = a0 + a2;
    data[1] = a1 + a3;
    data[2] = a0 - a2;
    data[3] = a1 - a3;
  }
#pragma unroll
  for (uint32_t mask = 1; mask < 32; mask <<= 1) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float other = __shfl_xor_sync(0xFFFFFFFFu, data[i], mask);
      data[i] = (lane & mask) ? (other - data[i]) : (data[i] + other);
    }
  }
  const float kHScale = rsqrtf(128.0f);
  data[0] *= kHScale;
  data[1] *= kHScale;
  data[2] *= kHScale;
  data[3] *= kHScale;

  // Part 4: Per-32-channel (8-lane subwarp) UE8M0 + FP4 E2M1 store (kPageBits=6 -> 4352B/page)
  float lmax = fmaxf(fmaxf(fabsf(data[0]), fabsf(data[1])), fmaxf(fabsf(data[2]), fabsf(data[3])));
  lmax = subwarp8_max(lmax);
  const float scale_raw = fmaxf(1e-4f, lmax) / 6.0f;
  const uint32_t bits = __float_as_uint(scale_raw);
  const int32_t exp_ue8m0 = static_cast<int32_t>((bits >> 23) & 0xFFu) + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
  const float inv_scale = __uint_as_float(static_cast<uint32_t>(254 - exp_ue8m0) << 23);

  const uint8_t p0 = quant_fp4_e2m1(data[0] * inv_scale) | (quant_fp4_e2m1(data[1] * inv_scale) << 4);
  const uint8_t p1 = quant_fp4_e2m1(data[2] * inv_scale) | (quant_fp4_e2m1(data[3] * inv_scale) << 4);
  const uint16_t packed = static_cast<uint16_t>(p0) | (static_cast<uint16_t>(p1) << 8);

  const int32_t page = out_loc >> 6;
  const int32_t offset = out_loc & 63;
  uint8_t* page_ptr = kvcache + static_cast<int64_t>(page) * 4352;
  reinterpret_cast<uint16_t*>(page_ptr + offset * 64)[lane] = packed;
  if ((lane & 7) == 0) {
    (page_ptr + 4096 + offset * 4)[lane >> 3] = static_cast<uint8_t>(exp_ue8m0);
  }
}

// Native HGGC parallel replacement for c4_decode_queries_store:
//   - Grid = batch_size CTAs (1 CTA per request -> 4x more CUs vs div_ceil(bs, 4)!)
//   - Block = num_queries * 32 threads (1 warp per speculative query -> 6x intra-CTA parallelism!)
//   - Phase 1: all num_queries warps execute 128-bit float4 c4_write_decode in parallel.
//   - __threadfence_block() + __syncthreads(): L1-coherent inside the CU!
//   - Phase 2: all firing warps ((pos + 1) % 4 == 0) execute register-lean c4_reduce +
//     RMSNorm + RoPE + Hadamard + FP4 store in parallel!
//   - Automatically falls back to warp-0 serial loop if state_entries < num_queries + 8
//     or any two valid write slots alias (100% ring-wrap safe for tiny synthetic rings).
__global__ __launch_bounds__(256, 4)
void ppu_c4_decode_queries_store_kernel(
    float* __restrict__ state,
    const float* __restrict__ kv_input,
    const float* __restrict__ ape,
    const float* __restrict__ weight,
    const float* __restrict__ freqs_cis,
    const void* __restrict__ positions,
    const void* __restrict__ requests,
    const void* __restrict__ state_slots,
    const void* __restrict__ kv_slots,
    const void* __restrict__ block_table,
    uint8_t* __restrict__ kvcache,
    float eps,
    int batch_size,
    int num_queries,
    int64_t block_stride,
    int64_t input_stride_q,
    int64_t input_stride_b,
    int max_blocks,
    int state_entries,
    int state_tokens,
    int int64_mask) {
  const int row = blockIdx.x;
  if (row >= batch_size) return;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  if (warp >= num_queries) return;

  const bool pos_i64 = (int64_mask & 1) != 0;
  const bool req_i64 = (int64_mask & 2) != 0;
  const bool ws_i64 = (int64_mask & 4) != 0;
  const bool kv_i64 = (int64_mask & 8) != 0;
  const bool bt_i64 = (int64_mask & 16) != 0;

  __shared__ int32_t s_pos[8];
  __shared__ int32_t s_write[8];
  __shared__ int s_serial_fallback;

  const int64_t my_token = static_cast<int64_t>(row) * num_queries + warp;
  const int32_t my_pos = read_meta_i32(positions, my_token, pos_i64);
  const int32_t my_write = read_meta_i32(state_slots, my_token, ws_i64);
  if (lane == 0) {
    s_pos[warp] = my_pos;
    s_write[warp] = my_write;
  }
  __syncthreads();

  if (warp == 0 && lane == 0) {
    int need_serial = (state_entries < num_queries + 8) ? 1 : 0;
    if (!need_serial) {
      for (int i = 0; i < num_queries; ++i) {
        if (s_pos[i] < 0 || s_write[i] < 0) continue;
        for (int j = i + 1; j < num_queries; ++j) {
          if (s_pos[j] < 0 || s_write[j] < 0) continue;
          if (s_write[i] == s_write[j]) {
            need_serial = 1;
            break;
          }
        }
        if (need_serial) break;
      }
    }
    s_serial_fallback = need_serial;
  }
  __syncthreads();

  if (s_serial_fallback) {
    if (warp != 0) return;
    for (int q = 0; q < num_queries; ++q) {
      const int32_t pos = s_pos[q];
      const int32_t write = s_write[q];
      if (pos < 0 || write < 0) continue;
      const int64_t token = static_cast<int64_t>(row) * num_queries + q;
      const float* inp = kv_input + static_cast<int64_t>(q) * input_stride_q
                       + static_cast<int64_t>(row) * input_stride_b;
      c4_write_512_warp(state + static_cast<int64_t>(write) * 512, inp, lane);
      __syncwarp();
      const int32_t seq = pos + 1;
      if ((seq & 3) == 0) {
        const int32_t req = read_meta_i32(requests, token, req_i64);
        int32_t pages[2] = {0, 0};
#pragma unroll
        for (int part = 0; part < 2; ++part) {
          const int32_t window = seq - 8 + part * 4;
          if (window >= 0) {
            const int32_t block = (window / state_tokens) % max_blocks;
            const int32_t phys = read_meta_i32(
                block_table, static_cast<int64_t>(req) * block_stride + block, bt_i64);
            pages[part] = phys * (state_entries / 4) + (window % state_entries) / 4;
          }
        }
        const int32_t slot = read_meta_i32(kv_slots, token, kv_i64);
        c4_reduce_norm_rope_fp4_store_warp(
            state, ape, weight, freqs_cis, kvcache, eps, seq, pages[0], pages[1], slot, lane);
      }
      __syncwarp();
    }
    return;
  }

  // Fast parallel path:
  // Phase 1: all num_queries warps write their 512-float state slots concurrently,
  // while firing warps overlap requests/block_table/kv_slots metadata resolution!
  int32_t fire_seq = 0;
  int32_t fire_p0 = 0, fire_p1 = 0, fire_slot = -1;
  if (my_pos >= 0 && my_write >= 0) {
    const float* inp = kv_input + static_cast<int64_t>(warp) * input_stride_q
                     + static_cast<int64_t>(row) * input_stride_b;
    c4_write_512_warp(state + static_cast<int64_t>(my_write) * 512, inp, lane);
    const int32_t seq = my_pos + 1;
    if ((seq & 3) == 0) {
      fire_seq = seq;
      const int32_t req = read_meta_i32(requests, my_token, req_i64);
      fire_slot = read_meta_i32(kv_slots, my_token, kv_i64);
      const int32_t w0 = seq - 8;
      const int32_t w1 = seq - 4;
      if (w0 >= 0) {
        const int32_t blk0 = (w0 / state_tokens) % max_blocks;
        const int32_t phys0 = read_meta_i32(
            block_table, static_cast<int64_t>(req) * block_stride + blk0, bt_i64);
        fire_p0 = phys0 * (state_entries / 4) + (w0 % state_entries) / 4;
      }
      if (w1 >= 0) {
        const int32_t blk1 = (w1 / state_tokens) % max_blocks;
        const int32_t phys1 = read_meta_i32(
            block_table, static_cast<int64_t>(req) * block_stride + blk1, bt_i64);
        fire_p1 = phys1 * (state_entries / 4) + (w1 % state_entries) / 4;
      }
    }
  }
  __syncthreads();

  // Phase 2: all firing queries compress + norm + rope + Hadamard + FP4 store in parallel!
  if (fire_seq > 0 && fire_slot >= 0) {
    c4_reduce_norm_rope_fp4_store_warp(
        state, ape, weight, freqs_cis, kvcache, eps, fire_seq, fire_p0, fire_p1, fire_slot, lane);
  }
}

}  // namespace ppu_c4_decode_fused
