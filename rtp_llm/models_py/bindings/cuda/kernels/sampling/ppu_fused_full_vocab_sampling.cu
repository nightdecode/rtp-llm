#include "sampling.h"
#include "ppu_fused_full_vocab_sampling.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <optional>

namespace rtp_llm {

namespace {

inline cudaStream_t resolve_fused_stream(int64_t cuda_stream) {
    return cuda_stream == 0 ? at::cuda::getCurrentCUDAStream().stream() : reinterpret_cast<cudaStream_t>(cuda_stream);
}

inline torch::Tensor prepare_fused_param(const std::optional<torch::Tensor>& maybe_param,
                                         int64_t                             batch_size,
                                         c10::Device                         device,
                                         c10::ScalarType                     dtype,
                                         const char*                         name) {
    if (!maybe_param.has_value()) {
        return torch::Tensor();
    }
    const auto& param = maybe_param.value();
    TORCH_CHECK(param.dim() == 1, name, " must be a 1D tensor with shape [batch_size]");
    TORCH_CHECK(
        param.numel() == batch_size, name, " length must match batch_size, got ", param.numel(), " vs ", batch_size);
    if (param.device() == device && param.scalar_type() == dtype && param.is_contiguous()) {
        return param;
    }
    return param.to(torch::TensorOptions().device(device).dtype(dtype), /*non_blocking=*/true).contiguous();
}

}  // namespace

void fused_full_vocab_softmax_top_p_renorm_sample(torch::Tensor                logits,
                                                  torch::Tensor                q_out,
                                                  torch::Tensor                token_out,
                                                  std::optional<torch::Tensor> maybe_top_p_arr,
                                                  double                       top_p_val,
                                                  std::optional<torch::Tensor> maybe_logit_scale,
                                                  double                       logit_scale_val,
                                                  std::optional<torch::Tensor> maybe_seed_arr,
                                                  uint64_t                     seed_val,
                                                  std::optional<torch::Tensor> maybe_offset_arr,
                                                  uint64_t                     offset_val,
                                                  std::optional<torch::Tensor> maybe_success_out,
                                                  int64_t                      cuda_stream) {
    TORCH_CHECK(logits.is_cuda() && logits.scalar_type() == torch::kFloat32 && logits.dim() == 2
                    && logits.is_contiguous(),
                "fused full-vocab sampling expects contiguous CUDA FP32 [rows, vocab] logits");
    const auto rows  = logits.size(0);
    const auto vocab = logits.size(1);
    TORCH_CHECK(rows > 0 && vocab > 0, "fused full-vocab sampling requires non-empty logits");
    TORCH_CHECK(q_out.is_cuda() && q_out.scalar_type() == torch::kFloat32 && q_out.sizes() == logits.sizes()
                    && q_out.is_contiguous() && q_out.device() == logits.device(),
                "q_out must be a contiguous FP32 tensor matching logits shape");
    TORCH_CHECK(token_out.is_cuda() && token_out.scalar_type() == torch::kInt32 && token_out.dim() == 1
                    && token_out.numel() == rows && token_out.is_contiguous()
                    && token_out.device() == logits.device(),
                "token_out must be a contiguous CUDA int32 tensor with one entry per row");

    at::cuda::CUDAGuard device_guard(logits.device());
    auto                stream = resolve_fused_stream(cuda_stream);

    auto seed   = prepare_fused_param(maybe_seed_arr, rows, logits.device(), at::kLong, "seed");
    auto offset = prepare_fused_param(maybe_offset_arr, rows, logits.device(), at::kLong, "offset");
    auto top_p  = prepare_fused_param(maybe_top_p_arr, rows, logits.device(), at::kFloat, "top_p");
    auto scale  = prepare_fused_param(maybe_logit_scale, rows, logits.device(), at::kFloat, "logit_scale");
    TORCH_CHECK(!maybe_success_out.has_value()
                    || (maybe_success_out->is_cuda() && maybe_success_out->scalar_type() == at::kBool
                        && maybe_success_out->dim() == 1 && maybe_success_out->numel() == rows
                        && maybe_success_out->is_contiguous() && maybe_success_out->device() == logits.device()),
                "success_out must be a contiguous CUDA bool tensor with one entry per row");

    ppu_fused_sampling::fused_full_vocab_softmax_top_p_renorm_sample_kernel<512, 8192>
        <<<static_cast<uint32_t>(rows), 512, 0, stream>>>(
            logits.data_ptr<float>(),
            q_out.data_ptr<float>(),
            token_out.data_ptr<int32_t>(),
            maybe_success_out.has_value() ? maybe_success_out->data_ptr<bool>() : nullptr,
            top_p.defined() ? top_p.data_ptr<float>() : nullptr,
            static_cast<float>(top_p_val),
            scale.defined() ? scale.data_ptr<float>() : nullptr,
            static_cast<float>(logit_scale_val),
            seed.defined() ? reinterpret_cast<const uint64_t*>(seed.data_ptr<int64_t>()) : nullptr,
            seed_val,
            offset.defined() ? reinterpret_cast<const uint64_t*>(offset.data_ptr<int64_t>()) : nullptr,
            offset_val,
            static_cast<uint32_t>(rows),
            static_cast<uint32_t>(vocab));
    cudaError_t status = cudaGetLastError();
    TORCH_CHECK(status == cudaSuccess, "FusedFullVocabSoftmaxTopPRenormSample failed: ", cudaGetErrorString(status));
}

}  // namespace rtp_llm
