#pragma once

#include <torch/extension.h>

namespace torch_ext {

at::Tensor cublas_gemm_bf16_bf16_fp32(const at::Tensor& input, const at::Tensor& weight);

// Computes out = input @ weight^T + addend directly in FP32 via cublasGemmEx
// (beta = 1.0) without mutating addend, eliminating intermediate BF16->FP32
// cast and elementwise add kernels (e.g. DSpARK Markov logit accumulation).
at::Tensor cublas_gemm_bf16_bf16_fp32_add(const at::Tensor& input,
                                          const at::Tensor& weight,
                                          const at::Tensor& addend);

}  // namespace torch_ext
