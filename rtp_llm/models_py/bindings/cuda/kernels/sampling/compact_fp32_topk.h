#pragma once

#include <cstdint>
#include <cuda_runtime.h>
#include <torch/extension.h>

namespace rtp_llm {

inline bool compactFp32TopKWidthSupported(int64_t k) {
    return k == 512 || k == 1024 || k == 4096;
}

// Exact FP32 per-row Top-K selection using a 2-pass 12-bit radix histogram
// and in-shared-memory exact 32-bit tie refinement (standard CUDA, no SM90
// TMA/Cluster instructions). Outputs are unordered exact top-K sets.
cudaError_t invokeCompactFp32TopK(const float* logits,
                                  float*       out_values,
                                  int32_t*     out_indices,
                                  int64_t      rows,
                                  int64_t      vocab_size,
                                  int32_t      k,
                                  cudaStream_t stream);

// Convenience PyTorch wrapper: returns contiguous FP32 [rows, k] values and
// writes contiguous int32 [rows, k] indices into `out_indices`.
torch::Tensor compact_fp32_topk_into_i32(const torch::Tensor& logits,
                                         torch::Tensor&       out_indices,
                                         int64_t              k,
                                         int64_t              cuda_stream = 0);

}  // namespace rtp_llm
