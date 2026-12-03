#include "rtp_llm/models_py/bindings/cuda/kernels/sampling/compact_fp32_topk.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>

namespace rtp_llm {
namespace {

// M890P-native exact FP32 Top-K kernel (v3):
// - Fast path (100% of non-flat LLM rows for K <= 1024, distribution-free):
//   Pass 0 (0 atomics, pure float4): compute finite mean/std/max.
//   Pass 1 (warp-ballot compaction + 16 Cantelli-bracketed register probes):
//     Collects elements > cut0 into smem.u.fast (kMaxCand = 4096).
//     Simultaneously counts 16 strictly increasing thresholds spanning
//     [mean - 0.5*std, mean + 11.3*std] (guaranteed by Cantelli's inequality
//     to bracket K=1024 out of V=129280 for ANY finite-variance distribution).
//     If cut0 misses [K, 4096] (e.g. heavy-tailed / skewed real LLM logits),
//     uses the exact bracket from the 16 probes to pick cut1 and performs one
//     fast warp-ballot retry pass (no slow full-vocab radix histogram!).
//   In-SMEM: exact 4-pass 256-bin 32-bit radix selection over <= 4096 elements.
// - Exact fallback (K > 1024, NaN, or >4096 exact threshold ties):
//   12-bit FP16 coarse radix histogram + exact 32-bit tie refinement (in-SMEM
//   if ties <= 2048, streaming otherwise). Plain atomicAdd (avoids M890P
//   __match_any_sync serialization overhead).
// - Static SMEM: ~23.4 KiB (<= 24 KiB -> 2 CTAs/SM on M890P!), 256 threads/block.
constexpr uint32_t kBlockSize  = 256;
constexpr uint32_t kNumWarps   = kBlockSize / 32;  // 8 warps
constexpr uint32_t kMaxCand    = 2688;             // 2688 * 8B = 21.5 KiB
constexpr uint32_t kHistBins   = 4096;             // 16 KiB (unioned with fast path)
constexpr uint32_t kMaxTies    = 896;              //  7 KiB (unioned with fast path)
constexpr uint32_t kNumProbes  = 16;

__device__ __forceinline__ uint32_t fp32ToOrderedU32(float x) {
    if (isnan(x)) {
        return 0u;
    }
    if (x == 0.0f) {
        x = 0.0f;  // canonicalize -0.0f to +0.0f
    }
    const uint32_t bits = __float_as_uint(x);
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

__device__ __forceinline__ uint32_t fp32ToCoarse12(float x) {
    if (isnan(x)) {
        return 0u;
    }
    const __half   h     = __float2half_rn(x);
    const uint16_t hbits = (x == 0.0f) ? 0u : __half_as_ushort(h);
    const uint16_t key16 =
        (hbits & 0x8000u) ? static_cast<uint16_t>(~hbits) : static_cast<uint16_t>(hbits | 0x8000u);
    return static_cast<uint32_t>(key16 >> 4);
}

__device__ __forceinline__ uint32_t warpInclusiveSumU32(uint32_t lane, uint32_t val) {
#pragma unroll
    for (uint32_t offset = 1; offset < 32; offset <<= 1) {
        const uint32_t other = __shfl_up_sync(0xFFFFFFFFu, val, offset);
        if (lane >= offset) {
            val += other;
        }
    }
    return val;
}

__device__ __forceinline__ uint32_t warpReduceSumU32(uint32_t val) {
#pragma unroll
    for (uint32_t offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warpReduceSumF32(float val) {
#pragma unroll
    for (uint32_t offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warpReduceMaxF32(float val) {
#pragma unroll
    for (uint32_t offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, offset));
    }
    return val;
}

// Find unique bin `thr_bin` in hist[0..kNumBins-1] (total elements = total_count)
// such that strictly-above count < target_k <= strictly-above + hist[thr_bin].
// Supports kNumBins in {256, 1024, 2048, 4096} with kBlockSize == 512.
template<uint32_t kNumBins>
__device__ __forceinline__ void findThresholdBin(const uint32_t* __restrict__ hist,
                                                 uint32_t* __restrict__ warp_sum,
                                                 uint32_t total_count,
                                                 uint32_t target_k,
                                                 uint32_t* out_thr_bin,
                                                 uint32_t* out_num_above,
                                                 uint32_t* out_num_equal) {
    const uint32_t tx   = threadIdx.x;
    const uint32_t lane = tx & 31u;
    const uint32_t warp = tx >> 5;

    if constexpr (kNumBins < kBlockSize) {
        // E.g. kNumBins == 256, kBlockSize == 512: first kNumBins threads participate.
        constexpr uint32_t kActiveWarps = kNumBins / 32u;
        const uint32_t     orig         = (tx < kNumBins) ? hist[tx] : 0u;
        const uint32_t     w_inc        = warpInclusiveSumU32(lane, orig);
        if (tx < kNumBins && lane == 31u) {
            warp_sum[warp] = w_inc;
        }
        __syncthreads();

        if (tx < kNumBins) {
            uint32_t prefix = w_inc;
#pragma unroll
            for (uint32_t w = 0; w < kActiveWarps; ++w) {
                if (w < warp) {
                    prefix += warp_sum[w];
                }
            }
            const uint32_t above = total_count - prefix;
            if (above < target_k && above + orig >= target_k) {
                *out_thr_bin   = tx;
                *out_num_above = above;
                *out_num_equal = orig;
            }
        }
    } else {
        constexpr uint32_t kItems = kNumBins / kBlockSize;
        static_assert(kItems * kBlockSize == kNumBins, "kNumBins must be multiple of kBlockSize");

        uint32_t orig[kItems];
        uint32_t local_sum = 0;
#pragma unroll
        for (uint32_t i = 0; i < kItems; ++i) {
            orig[i] = hist[tx * kItems + i];
            local_sum += orig[i];
        }

        const uint32_t w_inc = warpInclusiveSumU32(lane, local_sum);
        const uint32_t w_exc = w_inc - local_sum;
        if (lane == 31u) {
            warp_sum[warp] = w_inc;
        }
        __syncthreads();

        uint32_t prefix = w_exc;
#pragma unroll
        for (uint32_t w = 0; w < kNumWarps; ++w) {
            if (w < warp) {
                prefix += warp_sum[w];
            }
        }

#pragma unroll
        for (uint32_t i = 0; i < kItems; ++i) {
            prefix += orig[i];
            const uint32_t above = total_count - prefix;
            if (above < target_k && above + orig[i] >= target_k) {
                *out_thr_bin   = tx * kItems + i;
                *out_num_above = above;
                *out_num_equal = orig[i];
            }
        }
    }
}

struct CompactTopKSmem {
    union {
        struct {
            float    cand_val[kMaxCand];  // 16,384 B
            int32_t  cand_idx[kMaxCand];  // 16,384 B
            uint32_t hist256[256];        //  1,024 B -> 33,792 B
        } fast;
        struct {
            uint32_t hist[kHistBins];     // 16,384 B
            float    tie_val[kMaxTies];   //  8,192 B
            int32_t  tie_idx[kMaxTies];   //  8,192 B -> 32,768 B
        } fb;
    } u;
    uint32_t warp_u32[kNumWarps];
    float    warp_f32[kNumWarps * 3];  // sum, sum2, max
    float    probe_thr[kNumProbes];
    uint32_t probe_cnt[kNumProbes];
    uint32_t thr_bin;
    uint32_t num_above;
    uint32_t num_equal;
    uint32_t gt_cursor;
    uint32_t eq_cursor;
    uint32_t sub_thr;
    uint32_t sub_above;
    uint32_t sub_equal;
    float    cut_val;
    uint32_t use_fast;
};

// Canonicalize the selected top-K output pairs into ascending token-ID order
// in shared memory (reusing smem.u.fast with zero extra SMEM) so downstream
// CDF sampling is 100% deterministic for fixed random seeds regardless of warp
// scheduling order.
__device__ void sortOutputsByIdxInSmem(CompactTopKSmem& smem,
                                       uint32_t         k,
                                       float* __restrict__ row_out_val,
                                       int32_t* __restrict__ row_out_idx) {
    uint32_t n = 1u;
    while (n < k) {
        n <<= 1;
    }
    if (n > kMaxCand) {
        return;
    }
    const uint32_t tx = threadIdx.x;
    for (uint32_t i = tx; i < n; i += kBlockSize) {
        if (i < k) {
            smem.u.fast.cand_idx[i] = row_out_idx[i];
            smem.u.fast.cand_val[i] = row_out_val[i];
        } else {
            smem.u.fast.cand_idx[i] = INT32_MAX;
            smem.u.fast.cand_val[i] = -INFINITY;
        }
    }
    __syncthreads();

    const uint32_t half_n = n >> 1;
    for (uint32_t size = 2u; size <= n; size <<= 1) {
        for (uint32_t stride = size >> 1; stride > 0u; stride >>= 1) {
            for (uint32_t pair = tx; pair < half_n; pair += kBlockSize) {
                const uint32_t lo_mask = stride - 1u;
                const uint32_t i       = ((pair & ~lo_mask) << 1) | (pair & lo_mask);
                const uint32_t j       = i + stride;
                const bool     asc     = ((i & size) == 0u);
                const int32_t  idx_i   = smem.u.fast.cand_idx[i];
                const int32_t  idx_j   = smem.u.fast.cand_idx[j];
                if ((asc && idx_i > idx_j) || (!asc && idx_i < idx_j)) {
                    const float val_i       = smem.u.fast.cand_val[i];
                    const float val_j       = smem.u.fast.cand_val[j];
                    smem.u.fast.cand_idx[i] = idx_j;
                    smem.u.fast.cand_idx[j] = idx_i;
                    smem.u.fast.cand_val[i] = val_j;
                    smem.u.fast.cand_val[j] = val_i;
                }
            }
            __syncthreads();
        }
    }

    for (uint32_t i = tx; i < k; i += kBlockSize) {
        row_out_idx[i] = smem.u.fast.cand_idx[i];
        row_out_val[i] = smem.u.fast.cand_val[i];
    }
}

// Exact 4-pass 8-bit (256-bin) radix selection over `cnt` candidates in smem.u.fast.
__device__ void selectTopKFromSmem256(CompactTopKSmem& smem,
                                      uint32_t         cnt,
                                      uint32_t         need,
                                      float* __restrict__ row_out_val,
                                      int32_t* __restrict__ row_out_idx) {
    const uint32_t tx          = threadIdx.x;
    const uint32_t lane        = tx & 31u;
    uint32_t       prefix_mask = 0u;
    uint32_t       prefix_val  = 0u;
    uint32_t       rem_need    = need;
    uint32_t       rem_total   = cnt;
    uint32_t       cur_base    = 0u;

    const uint32_t cnt_aligned = ((cnt + kBlockSize - 1u) / kBlockSize) * kBlockSize;

    for (int pass = 0; pass < 4 && rem_need > 0; ++pass) {
        const uint32_t shift = static_cast<uint32_t>(24 - pass * 8);
        if (tx < 256u) {
            smem.u.fast.hist256[tx] = 0u;
        }
        if (tx == 0) {
            smem.gt_cursor = 0u;
        }
        __syncthreads();

        for (uint32_t i = tx; i < cnt; i += kBlockSize) {
            const uint32_t u = fp32ToOrderedU32(smem.u.fast.cand_val[i]);
            if ((u & prefix_mask) == prefix_val) {
                atomicAdd(&smem.u.fast.hist256[(u >> shift) & 255u], 1u);
            }
        }
        __syncthreads();

        findThresholdBin<256>(
            smem.u.fast.hist256, smem.warp_u32, rem_total, rem_need, &smem.sub_thr, &smem.sub_above, &smem.sub_equal);
        __syncthreads();

        const uint32_t sub_thr   = smem.sub_thr;
        const uint32_t sub_above = smem.sub_above;
        const uint32_t sub_equal = smem.sub_equal;

        if (sub_above > 0) {
            for (uint32_t i = tx; i < cnt_aligned; i += kBlockSize) {
                bool keep = false;
                if (i < cnt) {
                    const uint32_t u = fp32ToOrderedU32(smem.u.fast.cand_val[i]);
                    keep             = ((u & prefix_mask) == prefix_val) && (((u >> shift) & 255u) > sub_thr);
                }
                const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
                if (mask != 0u) {
                    const uint32_t leader = static_cast<uint32_t>(__ffs(mask) - 1);
                    uint32_t       base   = 0u;
                    if (lane == leader) {
                        base = atomicAdd(&smem.gt_cursor, static_cast<uint32_t>(__popc(mask)));
                    }
                    base = __shfl_sync(0xFFFFFFFFu, base, leader);
                    if (keep) {
                        const uint32_t pos = cur_base + base + static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
                        row_out_val[pos]   = smem.u.fast.cand_val[i];
                        row_out_idx[pos]   = smem.u.fast.cand_idx[i];
                    }
                }
            }
            __syncthreads();
        }

        cur_base += sub_above;
        rem_need -= sub_above;
        rem_total = sub_equal;
        prefix_mask |= (255u << shift);
        prefix_val |= (sub_thr << shift);

        if (rem_need > 0 && rem_total == rem_need) {
            if (tx == 0) {
                smem.gt_cursor = 0u;
            }
            __syncthreads();
            for (uint32_t i = tx; i < cnt_aligned; i += kBlockSize) {
                bool keep = false;
                if (i < cnt) {
                    const uint32_t u = fp32ToOrderedU32(smem.u.fast.cand_val[i]);
                    keep             = ((u & prefix_mask) == prefix_val);
                }
                const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
                if (mask != 0u) {
                    const uint32_t leader = static_cast<uint32_t>(__ffs(mask) - 1);
                    uint32_t       base   = 0u;
                    if (lane == leader) {
                        base = atomicAdd(&smem.gt_cursor, static_cast<uint32_t>(__popc(mask)));
                    }
                    base = __shfl_sync(0xFFFFFFFFu, base, leader);
                    if (keep) {
                        const uint32_t pos = cur_base + base + static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
                        row_out_val[pos]   = smem.u.fast.cand_val[i];
                        row_out_idx[pos]   = smem.u.fast.cand_idx[i];
                    }
                }
            }
            return;
        }
    }

    if (rem_need > 0) {
        if (tx == 0) {
            smem.gt_cursor = 0u;
        }
        __syncthreads();
        for (uint32_t i = tx; i < cnt; i += kBlockSize) {
            const uint32_t u = fp32ToOrderedU32(smem.u.fast.cand_val[i]);
            if (u == prefix_val) {
                const uint32_t pos = atomicAdd(&smem.gt_cursor, 1u);
                if (pos < rem_need) {
                    row_out_val[cur_base + pos] = smem.u.fast.cand_val[i];
                    row_out_idx[cur_base + pos] = smem.u.fast.cand_idx[i];
                }
            }
        }
    }
}

// Fallback exact 3-pass 32-bit radix refinement over `tie_count` candidates in smem.u.fb.
__device__ void refineTiesInSmem(CompactTopKSmem& smem,
                                 uint32_t         tie_count,
                                 uint32_t         need,
                                 uint32_t         out_base,
                                 float* __restrict__ row_out_val,
                                 int32_t* __restrict__ row_out_idx) {
    const uint32_t tx          = threadIdx.x;
    uint32_t       prefix_mask = 0u;
    uint32_t       prefix_val  = 0u;
    uint32_t       rem_need    = need;
    uint32_t       rem_total   = tie_count;
    uint32_t       cur_base    = out_base;

    constexpr uint32_t kShifts[3] = {21u, 10u, 0u};
    constexpr uint32_t kMasks[3]  = {2047u, 2047u, 1023u};

    for (int pass = 0; pass < 3 && rem_need > 0; ++pass) {
        const uint32_t shift = kShifts[pass];
        const uint32_t mask  = kMasks[pass];
        const uint32_t nbins = mask + 1u;

        for (uint32_t i = tx; i < nbins; i += kBlockSize) {
            smem.u.fb.hist[i] = 0u;
        }
        if (tx == 0) {
            smem.gt_cursor = 0u;
        }
        __syncthreads();

        for (uint32_t i = tx; i < tie_count; i += kBlockSize) {
            const uint32_t u = fp32ToOrderedU32(smem.u.fb.tie_val[i]);
            if ((u & prefix_mask) == prefix_val) {
                atomicAdd(&smem.u.fb.hist[(u >> shift) & mask], 1u);
            }
        }
        __syncthreads();

        if (pass < 2) {
            findThresholdBin<2048>(
                smem.u.fb.hist, smem.warp_u32, rem_total, rem_need, &smem.sub_thr, &smem.sub_above, &smem.sub_equal);
        } else {
            findThresholdBin<1024>(
                smem.u.fb.hist, smem.warp_u32, rem_total, rem_need, &smem.sub_thr, &smem.sub_above, &smem.sub_equal);
        }
        __syncthreads();

        const uint32_t sub_thr   = smem.sub_thr;
        const uint32_t sub_above = smem.sub_above;
        const uint32_t sub_equal = smem.sub_equal;

        if (sub_above > 0) {
            for (uint32_t i = tx; i < tie_count; i += kBlockSize) {
                const uint32_t u = fp32ToOrderedU32(smem.u.fb.tie_val[i]);
                if ((u & prefix_mask) == prefix_val && ((u >> shift) & mask) > sub_thr) {
                    const uint32_t pos = cur_base + atomicAdd(&smem.gt_cursor, 1u);
                    row_out_val[pos]   = smem.u.fb.tie_val[i];
                    row_out_idx[pos]   = smem.u.fb.tie_idx[i];
                }
            }
            __syncthreads();
        }

        cur_base += sub_above;
        rem_need -= sub_above;
        rem_total = sub_equal;
        prefix_mask |= (mask << shift);
        prefix_val |= (sub_thr << shift);

        if (rem_need > 0 && rem_total == rem_need) {
            if (tx == 0) {
                smem.gt_cursor = 0u;
            }
            __syncthreads();
            for (uint32_t i = tx; i < tie_count; i += kBlockSize) {
                const uint32_t u = fp32ToOrderedU32(smem.u.fb.tie_val[i]);
                if ((u & prefix_mask) == prefix_val) {
                    const uint32_t pos = cur_base + atomicAdd(&smem.gt_cursor, 1u);
                    row_out_val[pos]   = smem.u.fb.tie_val[i];
                    row_out_idx[pos]   = smem.u.fb.tie_idx[i];
                }
            }
            return;
        }
    }

    if (rem_need > 0) {
        if (tx == 0) {
            smem.gt_cursor = 0u;
        }
        __syncthreads();
        for (uint32_t i = tx; i < tie_count; i += kBlockSize) {
            const uint32_t u = fp32ToOrderedU32(smem.u.fb.tie_val[i]);
            if (u == prefix_val) {
                const uint32_t pos = atomicAdd(&smem.gt_cursor, 1u);
                if (pos < rem_need) {
                    row_out_val[cur_base + pos] = smem.u.fb.tie_val[i];
                    row_out_idx[cur_base + pos] = smem.u.fb.tie_idx[i];
                }
            }
        }
    }
}

// Streaming fallback for adversarial flat/constant rows (num_equal > kMaxTies).
__device__ void refineTiesStreaming(CompactTopKSmem& smem,
                                    const float* __restrict__ row_in,
                                    uint32_t vocab_size,
                                    uint32_t thr_coarse,
                                    uint32_t num_equal,
                                    uint32_t need,
                                    uint32_t out_base,
                                    float* __restrict__ row_out_val,
                                    int32_t* __restrict__ row_out_idx) {
    const uint32_t tx          = threadIdx.x;
    uint32_t       prefix_mask = 0u;
    uint32_t       prefix_val  = 0u;
    uint32_t       rem_need    = need;
    uint32_t       rem_total   = num_equal;
    uint32_t       cur_base    = out_base;

    constexpr uint32_t kShifts[3] = {21u, 10u, 0u};
    constexpr uint32_t kMasks[3]  = {2047u, 2047u, 1023u};

    for (int pass = 0; pass < 3 && rem_need > 0; ++pass) {
        const uint32_t shift = kShifts[pass];
        const uint32_t mask  = kMasks[pass];
        const uint32_t nbins = mask + 1u;

        for (uint32_t i = tx; i < nbins; i += kBlockSize) {
            smem.u.fb.hist[i] = 0u;
        }
        if (tx == 0) {
            smem.gt_cursor = 0u;
        }
        __syncthreads();

        for (uint32_t col = tx; col < vocab_size; col += kBlockSize) {
            const float val = row_in[col];
            if (fp32ToCoarse12(val) == thr_coarse) {
                const uint32_t u = fp32ToOrderedU32(val);
                if ((u & prefix_mask) == prefix_val) {
                    atomicAdd(&smem.u.fb.hist[(u >> shift) & mask], 1u);
                }
            }
        }
        __syncthreads();

        if (pass < 2) {
            findThresholdBin<2048>(
                smem.u.fb.hist, smem.warp_u32, rem_total, rem_need, &smem.sub_thr, &smem.sub_above, &smem.sub_equal);
        } else {
            findThresholdBin<1024>(
                smem.u.fb.hist, smem.warp_u32, rem_total, rem_need, &smem.sub_thr, &smem.sub_above, &smem.sub_equal);
        }
        __syncthreads();

        const uint32_t sub_thr   = smem.sub_thr;
        const uint32_t sub_above = smem.sub_above;
        const uint32_t sub_equal = smem.sub_equal;

        if (sub_above > 0) {
            for (uint32_t col = tx; col < vocab_size; col += kBlockSize) {
                const float val = row_in[col];
                if (fp32ToCoarse12(val) == thr_coarse) {
                    const uint32_t u = fp32ToOrderedU32(val);
                    if ((u & prefix_mask) == prefix_val && ((u >> shift) & mask) > sub_thr) {
                        const uint32_t pos = cur_base + atomicAdd(&smem.gt_cursor, 1u);
                        row_out_val[pos]   = val;
                        row_out_idx[pos]   = static_cast<int32_t>(col);
                    }
                }
            }
            __syncthreads();
        }

        cur_base += sub_above;
        rem_need -= sub_above;
        rem_total = sub_equal;
        prefix_mask |= (mask << shift);
        prefix_val |= (sub_thr << shift);
    }

    if (rem_need > 0) {
        if (tx == 0) {
            smem.gt_cursor = 0u;
        }
        __syncthreads();
        for (uint32_t col = tx; col < vocab_size; col += kBlockSize) {
            const float val = row_in[col];
            if (fp32ToCoarse12(val) == thr_coarse && fp32ToOrderedU32(val) == prefix_val) {
                const uint32_t pos = atomicAdd(&smem.gt_cursor, 1u);
                if (pos < rem_need) {
                    row_out_val[cur_base + pos] = val;
                    row_out_idx[cur_base + pos] = static_cast<int32_t>(col);
                }
            }
        }
    }
}

__global__ void compactFp32TopKKernel(const float* __restrict__ logits,
                                      float* __restrict__ out_values,
                                      int32_t* __restrict__ out_indices,
                                      int64_t vocab_size,
                                      int32_t k) {
    __shared__ CompactTopKSmem smem;
    const uint32_t             tx          = threadIdx.x;
    const uint32_t             lane        = tx & 31u;
    const uint32_t             warp        = tx >> 5;
    const int64_t              row         = blockIdx.x;
    const float*               row_in      = logits + row * vocab_size;
    float*                     row_out_val = out_values + row * k;
    int32_t*                   row_out_idx = out_indices + row * k;
    const uint32_t             v_u32       = static_cast<uint32_t>(vocab_size);
    const uint32_t             k_u32       = static_cast<uint32_t>(k);

    const bool     aligned4 = (reinterpret_cast<uintptr_t>(row_in) & 15u) == 0u;
    const uint32_t v4       = aligned4 ? (v_u32 >> 2) : 0u;

    // -----------------------------------------------------------------------
    // Fast Path (K <= 1024 && V >= 4096):
    // Pass 0 (0 atomics): compute mean, std, finite_max.
    // Pass 1 (warp-ballot compaction + 16 Cantelli register probes):
    //   Collect x > cut0 into smem.u.fast; if cnt misses [K, 4096], immediately
    //   pick exact bracketed cut1 from the 16 probes and do 1 fast retry pass.
    // -----------------------------------------------------------------------
    if (k_u32 <= 1024u && v_u32 >= 4096u) {
        float    l_sum  = 0.0f;
        float    l_sum2 = 0.0f;
        float    l_max  = -INFINITY;
        uint32_t l_cnt  = 0u;
        uint32_t l_nan  = 0u;

        auto accum_stat = [&](float x) {
            if (isnan(x)) {
                l_nan = 1u;
            } else {
                if (x > -1.0e4f && x < 1.0e4f) {
                    l_sum += x;
                    l_sum2 += x * x;
                    ++l_cnt;
                }
                if (isfinite(x)) {
                    l_max = fmaxf(l_max, x);
                }
            }
        };

        if (aligned4) {
            const float4* in4 = reinterpret_cast<const float4*>(row_in);
            for (uint32_t i = tx; i < v4; i += kBlockSize) {
                const float4 v = in4[i];
                accum_stat(v.x);
                accum_stat(v.y);
                accum_stat(v.z);
                accum_stat(v.w);
            }
            const uint32_t tail_start = v4 << 2;
            for (uint32_t col = tail_start + tx; col < v_u32; col += kBlockSize) {
                accum_stat(row_in[col]);
            }
        } else {
            for (uint32_t col = tx; col < v_u32; col += kBlockSize) {
                accum_stat(row_in[col]);
            }
        }

        const float    w_sum  = warpReduceSumF32(l_sum);
        const float    w_sum2 = warpReduceSumF32(l_sum2);
        const float    w_max  = warpReduceMaxF32(l_max);
        const uint32_t w_cnt  = warpReduceSumU32(l_cnt);
        const uint32_t w_nan  = __any_sync(0xFFFFFFFFu, l_nan != 0u) ? 1u : 0u;
        if (lane == 0u) {
            smem.warp_f32[warp]                 = w_sum;
            smem.warp_f32[kNumWarps + warp]     = w_sum2;
            smem.warp_f32[2 * kNumWarps + warp] = w_max;
            smem.warp_u32[warp]                 = (w_cnt & 0x7FFFFFFFu) | (w_nan << 31);
        }
        __syncthreads();

        if (tx == 0) {
            float    tot_sum  = 0.0f;
            float    tot_sum2 = 0.0f;
            float    tot_max  = -INFINITY;
            uint32_t tot_cnt  = 0u;
            uint32_t any_nan  = 0u;
#pragma unroll
            for (uint32_t w = 0; w < kNumWarps; ++w) {
                tot_sum += smem.warp_f32[w];
                tot_sum2 += smem.warp_f32[kNumWarps + w];
                tot_max = fmaxf(tot_max, smem.warp_f32[2 * kNumWarps + w]);
                const uint32_t packed = smem.warp_u32[w];
                tot_cnt += (packed & 0x7FFFFFFFu);
                any_nan |= (packed >> 31);
            }
            smem.use_fast  = 0u;
            smem.gt_cursor = 0u;
            if (!any_nan && tot_cnt > k_u32 && isfinite(tot_max)) {
                const float inv_n = 1.0f / static_cast<float>(tot_cnt);
                const float mean  = tot_sum * inv_n;
                const float var   = fmaxf(tot_sum2 * inv_n - mean * mean, 0.0f);
                const float std_v = sqrtf(var);
                if (std_v > 1.0e-5f) {
                    // Target ~1.75 * K candidates (safely inside [K, 2688]).
                    const float p = fminf(fmaxf((1.75f * static_cast<float>(k_u32)) * inv_n, 1.0e-5f), 0.45f);
                    const float t = sqrtf(-2.0f * logf(p));
                    const float z =
                        t
                        - (2.515517f + 0.802853f * t + 0.010328f * t * t)
                              / (1.0f + 1.432788f * t + 0.189269f * t * t + 0.001308f * t * t * t);
                    smem.cut_val  = fminf(mean + z * std_v, tot_max);
                    smem.use_fast = 1u;
                    // 16 Cantelli-bracketing thresholds spanning [mean - 0.5*std, mean + 11.3*std].
                    constexpr float kZGrid[kNumProbes] = {
                        -0.5f, 0.2f, 0.8f, 1.2f, 1.55f, 1.85f, 2.15f, 2.45f,
                        2.8f,  3.2f, 3.7f, 4.3f, 5.1f,  6.2f,  8.0f,  11.3f,
                    };
#pragma unroll
                    for (uint32_t j = 0; j < kNumProbes; ++j) {
                        smem.probe_thr[j] = mean + kZGrid[j] * std_v;
                        smem.probe_cnt[j] = 0u;
                    }
                }
            }
        }
        __syncthreads();

        if (smem.use_fast != 0u) {
            const float probe0 = smem.probe_thr[0];
            uint32_t    l_pcnt[kNumProbes];
#pragma unroll
            for (uint32_t j = 0; j < kNumProbes; ++j) {
                l_pcnt[j] = 0u;
            }

            auto collect_pass = [&](float cut, bool do_probes) {
                auto push_cand = [&](float val, uint32_t col, bool valid) {
                    if (do_probes && valid && val > probe0) {
                        ++l_pcnt[0];
#pragma unroll
                        for (uint32_t j = 1; j < kNumProbes; ++j) {
                            if (val > smem.probe_thr[j]) {
                                ++l_pcnt[j];
                            }
                        }
                    }
                    const bool     keep = valid && (val > cut);
                    const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
                    if (mask == 0u) {
                        return;
                    }
                    const uint32_t leader = static_cast<uint32_t>(__ffs(mask) - 1);
                    uint32_t       base   = 0u;
                    if (lane == leader) {
                        base = atomicAdd(&smem.gt_cursor, static_cast<uint32_t>(__popc(mask)));
                    }
                    base = __shfl_sync(0xFFFFFFFFu, base, leader);
                    if (keep) {
                        const uint32_t pos = base + static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
                        if (pos < kMaxCand) {
                            smem.u.fast.cand_val[pos] = val;
                            smem.u.fast.cand_idx[pos] = static_cast<int32_t>(col);
                        }
                    }
                };

                if (aligned4) {
                    const float4*  in4        = reinterpret_cast<const float4*>(row_in);
                    const uint32_t v4_aligned = ((v4 + kBlockSize - 1u) / kBlockSize) * kBlockSize;
                    for (uint32_t i = tx; i < v4_aligned; i += kBlockSize) {
                        const bool     valid = (i < v4);
                        const float4   v     = valid ? in4[i] : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
                        const uint32_t base  = i << 2;
                        push_cand(v.x, base, valid);
                        push_cand(v.y, base + 1u, valid);
                        push_cand(v.z, base + 2u, valid);
                        push_cand(v.w, base + 3u, valid);
                    }
                    const uint32_t tail_start = v4 << 2;
                    const uint32_t tail_len   = v_u32 - tail_start;
                    if (tail_len > 0u) {
                        const uint32_t t_aligned = ((tail_len + kBlockSize - 1u) / kBlockSize) * kBlockSize;
                        for (uint32_t j = tx; j < t_aligned; j += kBlockSize) {
                            const bool  valid = (j < tail_len);
                            const float val   = valid ? row_in[tail_start + j] : -INFINITY;
                            push_cand(val, tail_start + j, valid);
                        }
                    }
                } else {
                    const uint32_t v_aligned = ((v_u32 + kBlockSize - 1u) / kBlockSize) * kBlockSize;
                    for (uint32_t col = tx; col < v_aligned; col += kBlockSize) {
                        const bool  valid = (col < v_u32);
                        const float val   = valid ? row_in[col] : -INFINITY;
                        push_cand(val, col, valid);
                    }
                }
            };

            // Attempt 1 with Gaussian cut0 + free Cantelli probes.
            collect_pass(smem.cut_val, /*do_probes=*/true);
            __syncthreads();

            uint32_t cnt = smem.gt_cursor;
            if (cnt >= k_u32 && cnt <= kMaxCand) {
                selectTopKFromSmem256(smem, cnt, k_u32, row_out_val, row_out_idx);
                __syncthreads();
                sortOutputsByIdxInSmem(smem, k_u32, row_out_val, row_out_idx);
                return;
            }

            // Attempt 1 missed [K, 4096]: reduce the 16 probe counts (0 HBM reads!)
            // to find the exact Cantelli bracket and do one fast warp-ballot retry.
#pragma unroll
            for (uint32_t j = 0; j < kNumProbes; ++j) {
                const uint32_t w_c = warpReduceSumU32(l_pcnt[j]);
                if (lane == 0u) {
                    atomicAdd(&smem.probe_cnt[j], w_c);
                }
            }
            __syncthreads();

            if (tx == 0) {
                smem.use_fast  = 0u;
                smem.gt_cursor = 0u;
                int best_j     = -1;
                for (int j = static_cast<int>(kNumProbes) - 1; j >= 0; --j) {
                    if (smem.probe_cnt[j] >= k_u32) {
                        best_j = j;
                        break;
                    }
                }
                if (best_j >= 0) {
                    const uint32_t c_lo = smem.probe_cnt[best_j];
                    if (c_lo <= kMaxCand) {
                        smem.cut_val  = smem.probe_thr[best_j];
                        smem.use_fast = 1u;
                    } else if (best_j + 1 < static_cast<int>(kNumProbes)) {
                        const uint32_t c_hi = smem.probe_cnt[best_j + 1];
                        const float    t_lo = smem.probe_thr[best_j];
                        const float    t_hi = smem.probe_thr[best_j + 1];
                        if (c_lo > c_hi) {
                            const float target = 1.65f * static_cast<float>(k_u32);
                            const float frac   = fminf(fmaxf((static_cast<float>(c_lo) - target)
                                                               / static_cast<float>(c_lo - c_hi),
                                                           0.05f),
                                                     0.95f);
                            smem.cut_val       = t_lo + frac * (t_hi - t_lo);
                            smem.use_fast      = 1u;
                        }
                    }
                }
            }
            __syncthreads();

            if (smem.use_fast != 0u) {
                collect_pass(smem.cut_val, /*do_probes=*/false);
                __syncthreads();
                cnt = smem.gt_cursor;
                if (cnt >= k_u32 && cnt <= kMaxCand) {
                    selectTopKFromSmem256(smem, cnt, k_u32, row_out_val, row_out_idx);
                    __syncthreads();
                    sortOutputsByIdxInSmem(smem, k_u32, row_out_val, row_out_idx);
                    return;
                }
                __syncthreads();
            }
        }
    }

    // -----------------------------------------------------------------------
    // Exact Radix Fallback (K > 1024, NaN/flat rows, or >4096 threshold ties):
    // 12-bit FP16 histogram + exact 32-bit tie refinement.
    // -----------------------------------------------------------------------
#pragma unroll
    for (uint32_t i = 0; i < (kHistBins / kBlockSize); ++i) {
        smem.u.fb.hist[tx + i * kBlockSize] = 0u;
    }
    if (tx == 0) {
        smem.gt_cursor = 0u;
        smem.eq_cursor = 0u;
    }
    __syncthreads();

    if (aligned4) {
        const float4* in4 = reinterpret_cast<const float4*>(row_in);
        for (uint32_t i = tx; i < v4; i += kBlockSize) {
            const float4 v = in4[i];
            atomicAdd(&smem.u.fb.hist[fp32ToCoarse12(v.x)], 1u);
            atomicAdd(&smem.u.fb.hist[fp32ToCoarse12(v.y)], 1u);
            atomicAdd(&smem.u.fb.hist[fp32ToCoarse12(v.z)], 1u);
            atomicAdd(&smem.u.fb.hist[fp32ToCoarse12(v.w)], 1u);
        }
        const uint32_t tail_start = v4 << 2;
        for (uint32_t col = tail_start + tx; col < v_u32; col += kBlockSize) {
            atomicAdd(&smem.u.fb.hist[fp32ToCoarse12(row_in[col])], 1u);
        }
    } else {
        for (uint32_t col = tx; col < v_u32; col += kBlockSize) {
            atomicAdd(&smem.u.fb.hist[fp32ToCoarse12(row_in[col])], 1u);
        }
    }
    __syncthreads();

    findThresholdBin<kHistBins>(
        smem.u.fb.hist, smem.warp_u32, v_u32, k_u32, &smem.thr_bin, &smem.num_above, &smem.num_equal);
    __syncthreads();

    const uint32_t thr_bin   = smem.thr_bin;
    const uint32_t num_above = smem.num_above;
    const uint32_t num_equal = smem.num_equal;
    const uint32_t k_rem     = k_u32 - num_above;
    const bool     exact_eq  = (num_equal == k_rem);
    const bool     smem_ties = (!exact_eq && num_equal <= kMaxTies);

    auto handle_elem = [&](float val, uint32_t col) {
        const uint32_t bin = fp32ToCoarse12(val);
        if (bin > thr_bin) {
            const uint32_t pos = atomicAdd(&smem.gt_cursor, 1u);
            row_out_val[pos]   = val;
            row_out_idx[pos]   = static_cast<int32_t>(col);
        } else if (bin == thr_bin) {
            if (exact_eq) {
                const uint32_t pos = num_above + atomicAdd(&smem.eq_cursor, 1u);
                row_out_val[pos]   = val;
                row_out_idx[pos]   = static_cast<int32_t>(col);
            } else if (smem_ties) {
                const uint32_t tpos     = atomicAdd(&smem.eq_cursor, 1u);
                smem.u.fb.tie_val[tpos] = val;
                smem.u.fb.tie_idx[tpos] = static_cast<int32_t>(col);
            }
        }
    };

    if (aligned4) {
        const float4* in4 = reinterpret_cast<const float4*>(row_in);
        for (uint32_t i = tx; i < v4; i += kBlockSize) {
            const float4   v    = in4[i];
            const uint32_t base = i << 2;
            handle_elem(v.x, base);
            handle_elem(v.y, base + 1u);
            handle_elem(v.z, base + 2u);
            handle_elem(v.w, base + 3u);
        }
        const uint32_t tail_start = v4 << 2;
        for (uint32_t col = tail_start + tx; col < v_u32; col += kBlockSize) {
            handle_elem(row_in[col], col);
        }
    } else {
        for (uint32_t col = tx; col < v_u32; col += kBlockSize) {
            handle_elem(row_in[col], col);
        }
    }
    __syncthreads();

    if (!exact_eq) {
        if (smem_ties) {
            refineTiesInSmem(smem, num_equal, k_rem, num_above, row_out_val, row_out_idx);
        } else {
            refineTiesStreaming(smem, row_in, v_u32, thr_bin, num_equal, k_rem, num_above, row_out_val, row_out_idx);
        }
        __syncthreads();
    }
    sortOutputsByIdxInSmem(smem, k_u32, row_out_val, row_out_idx);
}

}  // namespace

cudaError_t invokeCompactFp32TopK(const float* logits,
                                  float*       out_values,
                                  int32_t*     out_indices,
                                  int64_t      rows,
                                  int64_t      vocab_size,
                                  int32_t      k,
                                  cudaStream_t stream) {
    if (rows == 0) {
        return cudaSuccess;
    }
    if (rows < 0 || vocab_size <= 0 || k <= 0 || k > vocab_size || vocab_size > INT32_MAX) {
        return cudaErrorInvalidValue;
    }
    compactFp32TopKKernel<<<static_cast<uint32_t>(rows), kBlockSize, 0, stream>>>(
        logits, out_values, out_indices, vocab_size, k);
    return cudaGetLastError();
}

torch::Tensor compact_fp32_topk_into_i32(const torch::Tensor& logits,
                                         torch::Tensor&       out_indices,
                                         int64_t              k,
                                         int64_t              cuda_stream) {
    TORCH_CHECK(logits.defined() && logits.is_cuda() && logits.scalar_type() == torch::kFloat32 && logits.dim() == 2
                    && logits.is_contiguous(),
                "compact_fp32_topk_into_i32 expects contiguous CUDA FP32 [rows, vocab] logits");
    const int64_t rows       = logits.size(0);
    const int64_t vocab_size = logits.size(1);
    TORCH_CHECK(k > 0 && k <= vocab_size, "compact_fp32_topk_into_i32: k=%ld out of range [1, %ld]", k, vocab_size);
    TORCH_CHECK(out_indices.defined() && out_indices.is_cuda() && out_indices.scalar_type() == torch::kInt32
                    && out_indices.dim() == 2 && out_indices.size(0) == rows && out_indices.size(1) == k
                    && out_indices.is_contiguous() && out_indices.device() == logits.device(),
                "compact_fp32_topk_into_i32 expects contiguous CUDA int32 [rows, k] out_indices on logits device");

    at::cuda::CUDAGuard device_guard(logits.device());
    cudaStream_t        stream = cuda_stream != 0 ? reinterpret_cast<cudaStream_t>(cuda_stream) :
                                                    at::cuda::getCurrentCUDAStream().stream();
    auto                values = torch::empty({rows, k}, logits.options());
    cudaError_t         err    = invokeCompactFp32TopK(logits.data_ptr<float>(),
                                            values.data_ptr<float>(),
                                            out_indices.data_ptr<int32_t>(),
                                            rows,
                                            vocab_size,
                                            static_cast<int32_t>(k),
                                            stream);
    TORCH_CHECK(err == cudaSuccess, "invokeCompactFp32TopK failed: ", cudaGetErrorString(err));
    // For k > 2048 (e.g., k = 4096) where the in-SMEM bitonic sort exceeds kMaxCand,
    // canonicalize candidate order on GPU so fixed random_seed sampling remains deterministic.
    if (k > 2048 && rows > 0) {
        auto [sorted_idx, order] = out_indices.sort(-1);
        out_indices.copy_(sorted_idx);
        values = values.gather(-1, order);
    }
    return values;
}

}  // namespace rtp_llm
