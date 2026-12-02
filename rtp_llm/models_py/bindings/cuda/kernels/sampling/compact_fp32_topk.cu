#include "rtp_llm/models_py/bindings/cuda/kernels/sampling/compact_fp32_topk.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>

namespace rtp_llm {
namespace {

constexpr uint32_t kBlockSize = 1024;
constexpr uint32_t kNumWarps  = kBlockSize / 32;
constexpr uint32_t kHistBins  = 4096;  // 12-bit coarse radix
constexpr uint32_t kMaxTies   = 2048;  // fits comfortably in 48 KiB default smem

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

__device__ __forceinline__ uint32_t warpInclusiveSum(uint32_t lane, uint32_t val) {
#pragma unroll
    for (uint32_t offset = 1; offset < 32; offset <<= 1) {
        const uint32_t other = __shfl_up_sync(0xFFFFFFFFu, val, offset);
        if (lane >= offset) {
            val += other;
        }
    }
    return val;
}

__device__ __forceinline__ uint32_t warpReduceSum(uint32_t val) {
#pragma unroll
    for (uint32_t offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

// Find unique bin `thr_bin` in hist[0..num_bins-1] (total elements = total_count)
// such that strictly-above count < target_k <= strictly-above + hist[thr_bin].
// Requires num_bins in {1024, 2048, 4096} and blockDim.x == 1024.
template<uint32_t kNumBins>
__device__ __forceinline__ void findThresholdBin(const uint32_t* __restrict__ hist,
                                                 uint32_t* __restrict__ warp_sum,
                                                 uint32_t total_count,
                                                 uint32_t target_k,
                                                 uint32_t* out_thr_bin,
                                                 uint32_t* out_num_above,
                                                 uint32_t* out_num_equal) {
    constexpr uint32_t kItems = kNumBins / kBlockSize;
    static_assert(kItems * kBlockSize == kNumBins, "kNumBins must be multiple of 1024");
    const uint32_t tx   = threadIdx.x;
    const uint32_t lane = tx & 31u;
    const uint32_t warp = tx >> 5;

    uint32_t orig[kItems];
    uint32_t local_sum = 0;
#pragma unroll
    for (uint32_t i = 0; i < kItems; ++i) {
        orig[i] = hist[tx * kItems + i];
        local_sum += orig[i];
    }

    const uint32_t w_inc = warpInclusiveSum(lane, local_sum);
    const uint32_t w_exc = w_inc - local_sum;
    if (lane == 31u) {
        warp_sum[warp] = w_inc;
    }
    __syncthreads();

    const uint32_t w_val  = warp_sum[lane];
    uint32_t       prefix = warpReduceSum(lane < warp ? w_val : 0u) + w_exc;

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

struct CompactTopKSmem {
    uint32_t hist[kHistBins];        // 16 KiB
    uint32_t warp_sum[kNumWarps];    // 128 B
    uint32_t thr_bin;
    uint32_t num_above;
    uint32_t num_equal;
    uint32_t gt_cursor;
    uint32_t eq_cursor;
    uint32_t sub_thr;
    uint32_t sub_above;
    uint32_t sub_equal;
    float    tie_val[kMaxTies];      // 8 KiB
    int32_t  tie_idx[kMaxTies];      // 8 KiB
};

// Exact 3-pass 32-bit radix refinement over `tie_count` candidates in shared memory.
__device__ void refineTiesInSmem(CompactTopKSmem& smem,
                                 uint32_t         tie_count,
                                 uint32_t         need,
                                 uint32_t         out_base,
                                 float* __restrict__ row_out_val,
                                 int32_t* __restrict__ row_out_idx) {
    const uint32_t tx = threadIdx.x;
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
            smem.hist[i] = 0u;
        }
        if (tx == 0) {
            smem.gt_cursor = 0u;
        }
        __syncthreads();

        for (uint32_t i = tx; i < tie_count; i += kBlockSize) {
            const uint32_t u = fp32ToOrderedU32(smem.tie_val[i]);
            if ((u & prefix_mask) == prefix_val) {
                atomicAdd(&smem.hist[(u >> shift) & mask], 1u);
            }
        }
        __syncthreads();

        if (pass < 2) {
            findThresholdBin<2048>(
                smem.hist, smem.warp_sum, rem_total, rem_need, &smem.sub_thr, &smem.sub_above, &smem.sub_equal);
        } else {
            findThresholdBin<1024>(
                smem.hist, smem.warp_sum, rem_total, rem_need, &smem.sub_thr, &smem.sub_above, &smem.sub_equal);
        }
        __syncthreads();

        const uint32_t sub_thr   = smem.sub_thr;
        const uint32_t sub_above = smem.sub_above;
        const uint32_t sub_equal = smem.sub_equal;

        if (sub_above > 0) {
            for (uint32_t i = tx; i < tie_count; i += kBlockSize) {
                const uint32_t u = fp32ToOrderedU32(smem.tie_val[i]);
                if ((u & prefix_mask) == prefix_val && ((u >> shift) & mask) > sub_thr) {
                    const uint32_t pos = cur_base + atomicAdd(&smem.gt_cursor, 1u);
                    row_out_val[pos]   = smem.tie_val[i];
                    row_out_idx[pos]   = smem.tie_idx[i];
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
                const uint32_t u = fp32ToOrderedU32(smem.tie_val[i]);
                if ((u & prefix_mask) == prefix_val) {
                    const uint32_t pos = cur_base + atomicAdd(&smem.gt_cursor, 1u);
                    row_out_val[pos]   = smem.tie_val[i];
                    row_out_idx[pos]   = smem.tie_idx[i];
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
            const uint32_t u = fp32ToOrderedU32(smem.tie_val[i]);
            if (u == prefix_val) {
                const uint32_t pos = atomicAdd(&smem.gt_cursor, 1u);
                if (pos < rem_need) {
                    row_out_val[cur_base + pos] = smem.tie_val[i];
                    row_out_idx[cur_base + pos] = smem.tie_idx[i];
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
            smem.hist[i] = 0u;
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
                    atomicAdd(&smem.hist[(u >> shift) & mask], 1u);
                }
            }
        }
        __syncthreads();

        if (pass < 2) {
            findThresholdBin<2048>(
                smem.hist, smem.warp_sum, rem_total, rem_need, &smem.sub_thr, &smem.sub_above, &smem.sub_equal);
        } else {
            findThresholdBin<1024>(
                smem.hist, smem.warp_sum, rem_total, rem_need, &smem.sub_thr, &smem.sub_above, &smem.sub_equal);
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
    const int64_t              row         = blockIdx.x;
    const float*               row_in      = logits + row * vocab_size;
    float*                     row_out_val = out_values + row * k;
    int32_t*                   row_out_idx = out_indices + row * k;
    const uint32_t             v_u32       = static_cast<uint32_t>(vocab_size);
    const uint32_t             k_u32       = static_cast<uint32_t>(k);

    // Clear 4096-bin histogram (4 bins per thread).
#pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
        smem.hist[tx + i * kBlockSize] = 0u;
    }
    if (tx == 0) {
        smem.gt_cursor = 0u;
        smem.eq_cursor = 0u;
    }
    __syncthreads();

    // Pass 1: 12-bit FP16-ordered radix histogram with vectorized float4 loads.
    const bool     aligned4 = (reinterpret_cast<uintptr_t>(row_in) & 15u) == 0u;
    const uint32_t v4       = aligned4 ? (v_u32 >> 2) : 0u;
    if (aligned4) {
        const float4* in4 = reinterpret_cast<const float4*>(row_in);
        for (uint32_t i = tx; i < v4; i += kBlockSize) {
            const float4 v = in4[i];
            atomicAdd(&smem.hist[fp32ToCoarse12(v.x)], 1u);
            atomicAdd(&smem.hist[fp32ToCoarse12(v.y)], 1u);
            atomicAdd(&smem.hist[fp32ToCoarse12(v.z)], 1u);
            atomicAdd(&smem.hist[fp32ToCoarse12(v.w)], 1u);
        }
        const uint32_t tail_start = v4 << 2;
        for (uint32_t col = tail_start + tx; col < v_u32; col += kBlockSize) {
            atomicAdd(&smem.hist[fp32ToCoarse12(row_in[col])], 1u);
        }
    } else {
        for (uint32_t col = tx; col < v_u32; col += kBlockSize) {
            atomicAdd(&smem.hist[fp32ToCoarse12(row_in[col])], 1u);
        }
    }
    __syncthreads();

    // Prefix scan over 4096 bins to find coarse threshold bin.
    findThresholdBin<kHistBins>(
        smem.hist, smem.warp_sum, v_u32, k_u32, &smem.thr_bin, &smem.num_above, &smem.num_equal);
    __syncthreads();

    const uint32_t thr_bin   = smem.thr_bin;
    const uint32_t num_above = smem.num_above;
    const uint32_t num_equal = smem.num_equal;
    const uint32_t k_rem     = k_u32 - num_above;
    const bool     exact_eq  = (num_equal == k_rem);
    const bool     smem_ties = (!exact_eq && num_equal <= kMaxTies);

    // Pass 2: gather all strictly-above elements directly to output; collect ties if <= kMaxTies.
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
                const uint32_t tpos = atomicAdd(&smem.eq_cursor, 1u);
                smem.tie_val[tpos]  = val;
                smem.tie_idx[tpos]  = static_cast<int32_t>(col);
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

    if (exact_eq) {
        return;
    }
    if (smem_ties) {
        refineTiesInSmem(smem, num_equal, k_rem, num_above, row_out_val, row_out_idx);
    } else {
        refineTiesStreaming(smem, row_in, v_u32, thr_bin, num_equal, k_rem, num_above, row_out_val, row_out_idx);
    }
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
    return values;
}

}  // namespace rtp_llm
