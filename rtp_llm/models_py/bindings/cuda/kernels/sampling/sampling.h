#pragma once

#include <cstdint>
#include <optional>
#include <tuple>
#include <vector>

#include <torch/extension.h>

namespace rtp_llm {

std::tuple<uint64_t, uint64_t> get_seed_and_offset(int                          increment_size,
                                                   std::optional<at::Generator> generator = std::nullopt);

void get_sampling_seed_offsets(const std::vector<at::Generator>& generators,
                               int64_t                           batch_size,
                               int                               increment_size,
                               int64_t*                          seeds,
                               int64_t*                          offsets);

// Fused softmax + top-p filtering + sampling for compact widths K in {512, 1024, 4096}.
void fused_softmax_top_p_sampling(torch::Tensor                scaled_logits,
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
                                  int64_t                      cuda_stream = 0);

// Fused full-vocab softmax + top-p renormalization + deterministic Philox CDF sampling.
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
                                                  int64_t                      cuda_stream = 0);

void sampling_from_probs(torch::Tensor                probs,
                         torch::Tensor                output,
                         torch::Tensor                valid,
                         std::optional<torch::Tensor> maybe_indices,
                         bool                         deterministic,
                         std::optional<torch::Tensor> maybe_seed_arr,
                         uint64_t                     seed_val,
                         std::optional<torch::Tensor> maybe_offset_arr,
                         uint64_t                     offset_val,
                         int64_t                      cuda_stream = 0);

void top_p_sampling_from_probs(torch::Tensor                probs,
                               torch::Tensor                output,
                               torch::Tensor                valid,
                               std::optional<torch::Tensor> maybe_indices,
                               std::optional<torch::Tensor> maybe_top_p_arr,
                               double                       top_p_val,
                               bool                         deterministic,
                               std::optional<torch::Tensor> maybe_seed_arr,
                               uint64_t                     seed_val,
                               std::optional<torch::Tensor> maybe_offset_arr,
                               uint64_t                     offset_val,
                               int64_t                      cuda_stream = 0);

void top_k_sampling_from_probs(torch::Tensor                probs,
                               torch::Tensor                output,
                               torch::Tensor                valid,
                               std::optional<torch::Tensor> maybe_indices,
                               std::optional<torch::Tensor> maybe_top_k_arr,
                               int64_t                      top_k_val,
                               bool                         deterministic,
                               std::optional<torch::Tensor> maybe_seed_arr,
                               uint64_t                     seed_val,
                               std::optional<torch::Tensor> maybe_offset_arr,
                               uint64_t                     offset_val,
                               int64_t                      cuda_stream = 0);

void top_k_top_p_sampling_from_probs(torch::Tensor                probs,
                                     torch::Tensor                output,
                                     torch::Tensor                valid,
                                     std::optional<torch::Tensor> maybe_indices,
                                     std::optional<torch::Tensor> maybe_top_k_arr,
                                     int64_t                      top_k_val,
                                     std::optional<torch::Tensor> maybe_top_p_arr,
                                     double                       top_p_val,
                                     bool                         deterministic,
                                     std::optional<torch::Tensor> maybe_seed_arr,
                                     uint64_t                     seed_val,
                                     std::optional<torch::Tensor> maybe_offset_arr,
                                     uint64_t                     offset_val,
                                     int64_t                      cuda_stream = 0);

void top_p_renorm_probs(torch::Tensor                probs,
                        torch::Tensor                renorm_probs,
                        std::optional<torch::Tensor> maybe_top_p_arr,
                        double                       top_p_val,
                        int64_t                      cuda_stream = 0);

void top_k_renorm_probs(torch::Tensor                probs,
                        torch::Tensor                renorm_probs,
                        std::optional<torch::Tensor> maybe_top_k_arr,
                        int64_t                      top_k_val,
                        int64_t                      cuda_stream = 0);

}  // namespace rtp_llm
