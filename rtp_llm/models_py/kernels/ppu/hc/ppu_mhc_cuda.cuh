#pragma once

#ifdef USE_HGGC
#include <hggc_bf16.h>
#include <hggc_fp8.h>
#include <hggc_runtime.h>
#include <math.h>
#include <stdint.h>
#else
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#endif

namespace ppu_mhc_cuda {

#ifdef USE_HGGC
using __nv_bfloat16 = __ppu_bfloat16;
using __nv_bfloat162 = __ppu_bfloat162;
#endif

__device__ __forceinline__ float warp_reduce_sum(float v) {
    v += __shfl_xor_sync(0xffffffff, v, 16);
    v += __shfl_xor_sync(0xffffffff, v, 8);
    v += __shfl_xor_sync(0xffffffff, v, 4);
    v += __shfl_xor_sync(0xffffffff, v, 2);
    v += __shfl_xor_sync(0xffffffff, v, 1);
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 1));
    return v;
}

__device__ __forceinline__ uint32_t pack_fp8x4(float a, float b, float c, float d) {
#ifdef USE_HGGC
    __hg_fp8x2_storage_t lo =
        __hg_cvt_float2_to_fp8x2(make_float2(a, b), __HG_SATFINITE, __HG_E4M3);
    __hg_fp8x2_storage_t hi =
        __hg_cvt_float2_to_fp8x2(make_float2(c, d), __HG_SATFINITE, __HG_E4M3);
#else
    __nv_fp8x2_storage_t lo =
        __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
    __nv_fp8x2_storage_t hi =
        __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
#endif
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

// Split-CTA mHC pre-norm + RMSNorm + per-128 E4M3 quantization for M890P decode.
// For each token t in [0, M):
//   - Even CTA (is_sink): reduces partials/squares and runs IEEE expf Sinkhorn
//     + post_mix sigmoid independently without blocking the residual readout.
//   - Odd CTA (!is_sink): computes pre_mix, reads residual[t, 0..3, 4096] once
//     into BF16 registers, runs RMSNorm, writes BF16 layer_in, and quantizes
//     per-128-channel E4M3 payload + FP32 scale in registers.
template <int WARPS, bool COL_SCALES, bool UE8M0, bool INTERLEAVE, bool EMIT_ROW_FP8 = false>
__global__ void splitcta_pre_norm_quant_ieee(
    const float* __restrict__ partials,          // [num_splits, M, 24]
    const float* __restrict__ squares,           // [num_splits, M]
    const float* __restrict__ mhc_scale,         // [3]
    const float* __restrict__ mhc_base,          // [24]
    const __nv_bfloat16* __restrict__ residual,  // [M, 4, 4096]
    const __nv_bfloat16* __restrict__ norm_w,    // [4096]
    float* __restrict__ post_mix,                // [M, 4]
    float* __restrict__ comb_mix,                // [M, 16]
    __nv_bfloat16* __restrict__ layer_in,        // [M, 4096]
    uint8_t* __restrict__ qout,                  // [M, 4096]
    float* __restrict__ qscale,                  // [32, M] or [M, 32]
    int M,
    int num_splits,
    int sinkhorn_iters,
    float rms_eps,
    float hc_eps,
    float norm_eps,
    uint8_t* __restrict__ row_qout = nullptr,    // [M, 4096] E4M3 (used iff EMIT_ROW_FP8)
    float* __restrict__ row_qscale = nullptr     // [M] FP32 (used iff EMIT_ROW_FP8)
) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const bool is_sink = INTERLEAVE ? ((bid & 1) == 0) : (bid < M);
    const int t = INTERLEAVE ? (bid >> 1) : (is_sink ? bid : (bid - M));
    if (t >= M) return;

    if (is_sink) {
        __shared__ float s_m[20];
        __shared__ float s_sq;
        constexpr int SUB = (WARPS >= 8) ? 8 : 4;
        const bool active_sink = tid < 21 * SUB;
        const int o = tid / SUB;
        const int sub = tid % SUB;
        float acc = 0.0f;
        if (active_sink) {
            if (o < 20) {
                for (int s = sub; s < num_splits; s += SUB) {
                    acc += partials[((int64_t)s * M + t) * 24 + (o + 4)];
                }
            } else {
                for (int s = sub; s < num_splits; s += SUB) {
                    acc += squares[(int64_t)s * M + t];
                }
            }
        }
        // Keep full-warp shuffle converged across all 32 lanes (Volta+ SIMT safe).
        if constexpr (SUB == 8) {
            acc += __shfl_xor_sync(0xffffffff, acc, 4);
        }
        acc += __shfl_xor_sync(0xffffffff, acc, 2);
        acc += __shfl_xor_sync(0xffffffff, acc, 1);
        if (active_sink && sub == 0) {
            if (o < 20) {
                s_m[o] = acc;
            } else {
                s_sq = acc;
            }
        }
        __syncthreads();
        if (warp == 0) {
            const float inv_rms = rsqrtf(s_sq / 16384.0f + rms_eps);
            if (lane < 4) {
                const float logit =
                    s_m[lane] * inv_rms * mhc_scale[1] + mhc_base[lane + 4];
                post_mix[(int64_t)t * 4 + lane] = (1.0f / (1.0f + expf(-logit))) * 2.0f;
            }
            float cm = (lane < 16)
                           ? (s_m[lane + 4] * inv_rms * mhc_scale[2] + mhc_base[lane + 8])
                           : 0.0f;
            float rmax = cm;
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffff, rmax, 2));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffff, rmax, 1));
            cm = expf(cm - rmax);
            float rsum = cm;
            rsum += __shfl_xor_sync(0xffffffff, rsum, 2);
            rsum += __shfl_xor_sync(0xffffffff, rsum, 1);
            cm = cm / rsum + hc_eps;
            float csum = cm;
            csum += __shfl_xor_sync(0xffffffff, csum, 8);
            csum += __shfl_xor_sync(0xffffffff, csum, 4);
            cm = cm / (csum + hc_eps);
#pragma unroll 4
            for (int it = 1; it < sinkhorn_iters; ++it) {
                rsum = cm;
                rsum += __shfl_xor_sync(0xffffffff, rsum, 2);
                rsum += __shfl_xor_sync(0xffffffff, rsum, 1);
                cm = cm / (rsum + hc_eps);
                csum = cm;
                csum += __shfl_xor_sync(0xffffffff, csum, 8);
                csum += __shfl_xor_sync(0xffffffff, csum, 4);
                cm = cm / (csum + hc_eps);
            }
            if (lane < 16) {
                comb_mix[(int64_t)t * 16 + lane] = cm;
            }
        }
        return;
    }

    __shared__ float s_pre[4];
    __shared__ float s_wsum[WARPS];
    __shared__ float s_rmax[WARPS];
    const bool active_pre = tid < 5 * 16;
    const int out_idx = tid >> 4;
    const int sub = tid & 15;
    float acc = 0.0f;
    if (active_pre) {
        if (out_idx < 4) {
            for (int s = sub; s < num_splits; s += 16) {
                acc += partials[((int64_t)s * M + t) * 24 + out_idx];
            }
        } else {
            for (int s = sub; s < num_splits; s += 16) {
                acc += squares[(int64_t)s * M + t];
            }
        }
    }
    // Keep full-warp shuffle converged across all 32 lanes (Volta+ SIMT safe).
    acc += __shfl_xor_sync(0xffffffff, acc, 8);
    acc += __shfl_xor_sync(0xffffffff, acc, 4);
    acc += __shfl_xor_sync(0xffffffff, acc, 2);
    acc += __shfl_xor_sync(0xffffffff, acc, 1);
    if (active_pre && sub == 0) {
        if (out_idx < 4) {
            s_pre[out_idx] = acc;
        } else {
            s_wsum[0] = acc;
        }
    }
    __syncthreads();

    const float inv_rms = rsqrtf(s_wsum[0] / 16384.0f + rms_eps);
    const float p0 =
        (1.0f / (1.0f + expf(-(s_pre[0] * inv_rms * mhc_scale[0] + mhc_base[0])))) + hc_eps;
    const float p1 =
        (1.0f / (1.0f + expf(-(s_pre[1] * inv_rms * mhc_scale[0] + mhc_base[1])))) + hc_eps;
    const float p2 =
        (1.0f / (1.0f + expf(-(s_pre[2] * inv_rms * mhc_scale[0] + mhc_base[2])))) + hc_eps;
    const float p3 =
        (1.0f / (1.0f + expf(-(s_pre[3] * inv_rms * mhc_scale[0] + mhc_base[3])))) + hc_eps;

    constexpr int GROUPS_PER_WARP = 32 / WARPS;
    __nv_bfloat162 y_reg[GROUPS_PER_WARP][2];
    const __nv_bfloat16* rbase = residual + (int64_t)t * 16384;
    float sumsq = 0.0f;
#pragma unroll
    for (int gi = 0; gi < GROUPS_PER_WARP; ++gi) {
        const int col = (warp * GROUPS_PER_WARP + gi) * 128 + lane * 4;
        const uint2 v0 = *reinterpret_cast<const uint2*>(rbase + 0 * 4096 + col);
        const uint2 v1 = *reinterpret_cast<const uint2*>(rbase + 1 * 4096 + col);
        const uint2 v2 = *reinterpret_cast<const uint2*>(rbase + 2 * 4096 + col);
        const uint2 v3 = *reinterpret_cast<const uint2*>(rbase + 3 * 4096 + col);
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v2);
        const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&v3);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float2 f0 = __bfloat1622float2(b0[j]);
            const float2 f1 = __bfloat1622float2(b1[j]);
            const float2 f2 = __bfloat1622float2(b2[j]);
            const float2 f3 = __bfloat1622float2(b3[j]);
            // Start from +0.0f to match TileLang T.clear(ol) signed-zero semantics.
            const __nv_bfloat162 r = __floats2bfloat162_rn(
                fmaf(p3, f3.x, fmaf(p2, f2.x, fmaf(p1, f1.x, fmaf(p0, f0.x, 0.0f)))),
                fmaf(p3, f3.y, fmaf(p2, f2.y, fmaf(p1, f1.y, fmaf(p0, f0.y, 0.0f)))));
            y_reg[gi][j] = r;
            const float2 rf = __bfloat1622float2(r);
            sumsq = fmaf(rf.x, rf.x, fmaf(rf.y, rf.y, sumsq));
        }
    }
    sumsq = warp_reduce_sum(sumsq);
    if (lane == 0) {
        s_wsum[warp] = sumsq;
    }
    __syncthreads();

    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) {
        tot += s_wsum[w];
    }
    const float inv_norm_rms = rsqrtf(tot / 4096.0f + norm_eps);
    float row_lmax = 0.0f;

#pragma unroll
    for (int gi = 0; gi < GROUPS_PER_WARP; ++gi) {
        const int g = warp * GROUPS_PER_WARP + gi;
        const int c0 = g * 128 + lane * 4;
        const uint2 wv = *reinterpret_cast<const uint2*>(norm_w + c0);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float vals[4];
        uint2 lay_v;
        __nv_bfloat162* lb = reinterpret_cast<__nv_bfloat162*>(&lay_v);
        float lmax = 0.0f;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float2 yf = __bfloat1622float2(y_reg[gi][j]);
            const float2 wf = __bfloat1622float2(wb[j]);
            const __nv_bfloat162 nb = __floats2bfloat162_rn(
                yf.x * inv_norm_rms * wf.x, yf.y * inv_norm_rms * wf.y);
            lb[j] = nb;
            if constexpr (EMIT_ROW_FP8) {
                y_reg[gi][j] = nb;
            }
            const float2 nf = __bfloat1622float2(nb);
            vals[j * 2] = nf.x;
            vals[j * 2 + 1] = nf.y;
            lmax = fmaxf(lmax, fmaxf(fabsf(nf.x), fabsf(nf.y)));
        }
        *reinterpret_cast<uint2*>(layer_in + (int64_t)t * 4096 + c0) = lay_v;
        if constexpr (EMIT_ROW_FP8) {
            row_lmax = fmaxf(row_lmax, lmax);
        }

        const float gmax = fmaxf(warp_reduce_max(lmax), 1e-4f);
        float gscale = __fmul_rn(gmax, 1.0f / 448.0f);
        float inv_s;
        if constexpr (UE8M0) {
            const uint32_t bits = __float_as_uint(gscale);
            gscale = __uint_as_float((bits + 0x007FFFFFu) & 0x7F800000u);
            inv_s = __fdiv_rn(1.0f, gscale);
        } else {
            inv_s = __fdiv_rn(448.0f, gmax);
        }
        if (lane == 0) {
            if constexpr (COL_SCALES) {
                qscale[(int64_t)g * M + t] = gscale;
            } else {
                qscale[(int64_t)t * 32 + g] = gscale;
            }
        }
        const uint32_t q4 = pack_fp8x4(
            fminf(fmaxf(vals[0] * inv_s, -448.0f), 448.0f),
            fminf(fmaxf(vals[1] * inv_s, -448.0f), 448.0f),
            fminf(fmaxf(vals[2] * inv_s, -448.0f), 448.0f),
            fminf(fmaxf(vals[3] * inv_s, -448.0f), 448.0f));
        *reinterpret_cast<uint32_t*>(qout + (int64_t)t * 4096 + c0) = q4;
    }

    if constexpr (EMIT_ROW_FP8) {
        // Dual-quant epilogue: emit per-token E4M3 + FP32 scale directly into
        // gc-moe symmetric workspace from live normalized BF16 registers (0 HBM reads).
        const float wmax = warp_reduce_max(row_lmax);
        if (lane == 0) {
            s_rmax[warp] = wmax;
        }
        __syncthreads();
        float rmax = 1.0e-10f;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            rmax = fmaxf(rmax, s_rmax[w]);
        }
        const float rscale = __fmul_rn(rmax, 1.0f / 448.0f);
        const float inv_rs = __fmul_rn(448.0f, __frcp_rn(rmax));
        if (tid == 0) {
            row_qscale[t] = rscale;
        }
#pragma unroll
        for (int gi = 0; gi < GROUPS_PER_WARP; ++gi) {
            const int g = warp * GROUPS_PER_WARP + gi;
            const int c0 = g * 128 + lane * 4;
            const float2 f0 = __bfloat1622float2(y_reg[gi][0]);
            const float2 f1 = __bfloat1622float2(y_reg[gi][1]);
            const uint32_t rq4 = pack_fp8x4(
                fminf(fmaxf(f0.x * inv_rs, -448.0f), 448.0f),
                fminf(fmaxf(f0.y * inv_rs, -448.0f), 448.0f),
                fminf(fmaxf(f1.x * inv_rs, -448.0f), 448.0f),
                fminf(fmaxf(f1.y * inv_rs, -448.0f), 448.0f));
            *reinterpret_cast<uint32_t*>(row_qout + (int64_t)t * 4096 + c0) = rq4;
        }
    }
}

// 128-bit uint4 vectorized HC post residual update (bit-exact with _hc_post_sum).
// Safe for in-place res_out == res_in: each thread loads all 4 residual lanes
// for its disjoint 8 BF16 columns before storing the 4 output lanes.
template <bool FUSE_SUM>
__global__ void fast_hc_post_sum_uint4(
    const __nv_bfloat16* __restrict__ routed,
    const __nv_bfloat16* __restrict__ shared_in,
    const __nv_bfloat16* __restrict__ res_in,
    const float* __restrict__ post,
    const float* __restrict__ comb,
    __nv_bfloat16* __restrict__ res_out,
    int M
) {
    const int t = blockIdx.x;
    if (t >= M) return;
    const int col_base = blockIdx.y * 512;
    const int tid = threadIdx.x;
    if (tid >= 64) return;

    const float p0 = post[(int64_t)t * 4 + 0];
    const float p1 = post[(int64_t)t * 4 + 1];
    const float p2 = post[(int64_t)t * 4 + 2];
    const float p3 = post[(int64_t)t * 4 + 3];
    const float c00 = comb[(int64_t)t * 16 + 0];
    const float c01 = comb[(int64_t)t * 16 + 1];
    const float c02 = comb[(int64_t)t * 16 + 2];
    const float c03 = comb[(int64_t)t * 16 + 3];
    const float c10 = comb[(int64_t)t * 16 + 4];
    const float c11 = comb[(int64_t)t * 16 + 5];
    const float c12 = comb[(int64_t)t * 16 + 6];
    const float c13 = comb[(int64_t)t * 16 + 7];
    const float c20 = comb[(int64_t)t * 16 + 8];
    const float c21 = comb[(int64_t)t * 16 + 9];
    const float c22 = comb[(int64_t)t * 16 + 10];
    const float c23 = comb[(int64_t)t * 16 + 11];
    const float c30 = comb[(int64_t)t * 16 + 12];
    const float c31 = comb[(int64_t)t * 16 + 13];
    const float c32 = comb[(int64_t)t * 16 + 14];
    const float c33 = comb[(int64_t)t * 16 + 15];

    const int col = col_base + tid * 8;
    const uint4 rv = *reinterpret_cast<const uint4*>(routed + (int64_t)t * 4096 + col);
    uint4 sv;
    if constexpr (FUSE_SUM) {
        sv = *reinterpret_cast<const uint4*>(shared_in + (int64_t)t * 4096 + col);
    }
    const __nv_bfloat16* rbase = res_in + (int64_t)t * 16384 + col;
    const uint4 i0 = *reinterpret_cast<const uint4*>(rbase + 0 * 4096);
    const uint4 i1 = *reinterpret_cast<const uint4*>(rbase + 1 * 4096);
    const uint4 i2 = *reinterpret_cast<const uint4*>(rbase + 2 * 4096);
    const uint4 i3 = *reinterpret_cast<const uint4*>(rbase + 3 * 4096);

    const __nv_bfloat162* rb = reinterpret_cast<const __nv_bfloat162*>(&rv);
    const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&sv);
    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&i0);
    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&i1);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&i2);
    const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&i3);

    uint4 o0v, o1v, o2v, o3v;
    __nv_bfloat162* ob0 = reinterpret_cast<__nv_bfloat162*>(&o0v);
    __nv_bfloat162* ob1 = reinterpret_cast<__nv_bfloat162*>(&o1v);
    __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(&o2v);
    __nv_bfloat162* ob3 = reinterpret_cast<__nv_bfloat162*>(&o3v);

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 rf = __bfloat1622float2(rb[j]);
        if constexpr (FUSE_SUM) {
            const float2 sf = __bfloat1622float2(sb[j]);
            rf = __bfloat1622float2(__floats2bfloat162_rn(rf.x + sf.x, rf.y + sf.y));
        }
        const float2 f0 = __bfloat1622float2(b0[j]);
        const float2 f1 = __bfloat1622float2(b1[j]);
        const float2 f2 = __bfloat1622float2(b2[j]);
        const float2 f3 = __bfloat1622float2(b3[j]);
        ob0[j] = __floats2bfloat162_rn(
            fmaf(c30, f3.x, fmaf(c20, f2.x, fmaf(c10, f1.x, fmaf(p0, rf.x, c00 * f0.x)))),
            fmaf(c30, f3.y, fmaf(c20, f2.y, fmaf(c10, f1.y, fmaf(p0, rf.y, c00 * f0.y)))));
        ob1[j] = __floats2bfloat162_rn(
            fmaf(c31, f3.x, fmaf(c21, f2.x, fmaf(c11, f1.x, fmaf(p1, rf.x, c01 * f0.x)))),
            fmaf(c31, f3.y, fmaf(c21, f2.y, fmaf(c11, f1.y, fmaf(p1, rf.y, c01 * f0.y)))));
        ob2[j] = __floats2bfloat162_rn(
            fmaf(c32, f3.x, fmaf(c22, f2.x, fmaf(c12, f1.x, fmaf(p2, rf.x, c02 * f0.x)))),
            fmaf(c32, f3.y, fmaf(c22, f2.y, fmaf(c12, f1.y, fmaf(p2, rf.y, c02 * f0.y)))));
        ob3[j] = __floats2bfloat162_rn(
            fmaf(c33, f3.x, fmaf(c23, f2.x, fmaf(c13, f1.x, fmaf(p3, rf.x, c03 * f0.x)))),
            fmaf(c33, f3.y, fmaf(c23, f2.y, fmaf(c13, f1.y, fmaf(p3, rf.y, c03 * f0.y)))));
    }

    __nv_bfloat16* obase = res_out + (int64_t)t * 16384 + col;
    *reinterpret_cast<uint4*>(obase + 0 * 4096) = o0v;
    *reinterpret_cast<uint4*>(obase + 1 * 4096) = o1v;
    *reinterpret_cast<uint4*>(obase + 2 * 4096) = o2v;
    *reinterpret_cast<uint4*>(obase + 3 * 4096) = o3v;
}

}  // namespace ppu_mhc_cuda

// ---------------------------------------------------------------------------
// Chain-I (cand_002): 39-CU Persistent Fused HC Head Reduce + Optional Final RMSNorm
// Silicon-verified 7.53x (bs=8) / 8.33x (bs=16), cos=0.9999962, 0 stack/spills.
// ---------------------------------------------------------------------------
namespace ppu_mhc_cuda {

template <bool APPLY_NORM>
__global__ __launch_bounds__(256, 8)
void fused_hc_head_rmsnorm_bf16(
    const float* __restrict__ mixes_pad,     // [M, n_stride] (first 4 cols valid)
    const float* __restrict__ sqr_sum,       // [M]
    const float* __restrict__ scale4,        // [4]
    const float* __restrict__ base4,         // [4]
    const __nv_bfloat16* __restrict__ x,     // [M, 4, 4096]
    const __nv_bfloat16* __restrict__ norm_w,// [4096] (used iff APPLY_NORM)
    __nv_bfloat16* __restrict__ out,         // [M, 4096]
    int M,
    int n_stride,
    float rms_eps,
    float hc_eps,
    float norm_eps
) {
    constexpr int WARPS = 8;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_wsum[WARPS];

    const float sc0 = scale4[0], sc1 = scale4[1], sc2 = scale4[2], sc3 = scale4[3];
    const float b0_val = base4[0], b1_val = base4[1], b2_val = base4[2], b3_val = base4[3];

    for (int t = blockIdx.x; t < M; t += gridDim.x) {
        const float inv_rms = rsqrtf(sqr_sum[t] / 16384.0f + rms_eps);
        const float* mrow = mixes_pad + (int64_t)t * n_stride;
        const float p0 = 1.0f / (1.0f + expf(-(mrow[0] * inv_rms * sc0 + b0_val))) + hc_eps;
        const float p1 = 1.0f / (1.0f + expf(-(mrow[1] * inv_rms * sc1 + b1_val))) + hc_eps;
        const float p2 = 1.0f / (1.0f + expf(-(mrow[2] * inv_rms * sc2 + b2_val))) + hc_eps;
        const float p3 = 1.0f / (1.0f + expf(-(mrow[3] * inv_rms * sc3 + b3_val))) + hc_eps;

        const __nv_bfloat16* xbase = x + (int64_t)t * 16384;

        if constexpr (!APPLY_NORM) {
#pragma unroll
            for (int gi = 0; gi < 2; ++gi) {
                const int col = (warp * 2 + gi) * 256 + lane * 8;
                const uint4 v0 = *reinterpret_cast<const uint4*>(xbase + 0 * 4096 + col);
                const uint4 v1 = *reinterpret_cast<const uint4*>(xbase + 1 * 4096 + col);
                const uint4 v2 = *reinterpret_cast<const uint4*>(xbase + 2 * 4096 + col);
                const uint4 v3 = *reinterpret_cast<const uint4*>(xbase + 3 * 4096 + col);
                const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
                const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
                const __nv_bfloat162* xb2 = reinterpret_cast<const __nv_bfloat162*>(&v2);
                const __nv_bfloat162* xb3 = reinterpret_cast<const __nv_bfloat162*>(&v3);
                uint4 ov;
                __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f0 = __bfloat1622float2(xb0[j]);
                    const float2 f1 = __bfloat1622float2(xb1[j]);
                    const float2 f2 = __bfloat1622float2(xb2[j]);
                    const float2 f3 = __bfloat1622float2(xb3[j]);
                    ob[j] = __floats2bfloat162_rn(
                        fmaf(p3, f3.x, fmaf(p2, f2.x, fmaf(p1, f1.x, p0 * f0.x))),
                        fmaf(p3, f3.y, fmaf(p2, f2.y, fmaf(p1, f1.y, p0 * f0.y))));
                }
                *reinterpret_cast<uint4*>(out + (int64_t)t * 4096 + col) = ov;
            }
        } else {
            __nv_bfloat162 y_reg[2][4];
            float sumsq = 0.0f;
#pragma unroll
            for (int gi = 0; gi < 2; ++gi) {
                const int col = (warp * 2 + gi) * 256 + lane * 8;
                const uint4 v0 = *reinterpret_cast<const uint4*>(xbase + 0 * 4096 + col);
                const uint4 v1 = *reinterpret_cast<const uint4*>(xbase + 1 * 4096 + col);
                const uint4 v2 = *reinterpret_cast<const uint4*>(xbase + 2 * 4096 + col);
                const uint4 v3 = *reinterpret_cast<const uint4*>(xbase + 3 * 4096 + col);
                const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
                const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
                const __nv_bfloat162* xb2 = reinterpret_cast<const __nv_bfloat162*>(&v2);
                const __nv_bfloat162* xb3 = reinterpret_cast<const __nv_bfloat162*>(&v3);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f0 = __bfloat1622float2(xb0[j]);
                    const float2 f1 = __bfloat1622float2(xb1[j]);
                    const float2 f2 = __bfloat1622float2(xb2[j]);
                    const float2 f3 = __bfloat1622float2(xb3[j]);
                    const __nv_bfloat162 r = __floats2bfloat162_rn(
                        fmaf(p3, f3.x, fmaf(p2, f2.x, fmaf(p1, f1.x, p0 * f0.x))),
                        fmaf(p3, f3.y, fmaf(p2, f2.y, fmaf(p1, f1.y, p0 * f0.y))));
                    y_reg[gi][j] = r;
                    const float2 rf = __bfloat1622float2(r);
                    sumsq = fmaf(rf.x, rf.x, fmaf(rf.y, rf.y, sumsq));
                }
            }
            sumsq = warp_reduce_sum(sumsq);
            if (lane == 0) s_wsum[warp] = sumsq;
            __syncthreads();
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < WARPS; ++w) tot += s_wsum[w];
            const float inv_n = rsqrtf(tot / 4096.0f + norm_eps);
            __syncthreads();

#pragma unroll
            for (int gi = 0; gi < 2; ++gi) {
                const int col = (warp * 2 + gi) * 256 + lane * 8;
                const uint4 wv = *reinterpret_cast<const uint4*>(norm_w + col);
                const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
                uint4 ov;
                __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 yf = __bfloat1622float2(y_reg[gi][j]);
                    const float2 wf = __bfloat1622float2(wb[j]);
                    ob[j] = __floats2bfloat162_rn(yf.x * inv_n * wf.x, yf.y * inv_n * wf.y);
                }
                *reinterpret_cast<uint4*>(out + (int64_t)t * 4096 + col) = ov;
            }
        }
    }
}

}  // namespace ppu_mhc_cuda
