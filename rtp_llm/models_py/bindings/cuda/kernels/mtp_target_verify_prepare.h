#pragma once

#include <torch/extension.h>
#include <cuda_runtime.h>
#include <vector>

namespace rtp_llm {

// A row may independently use a device anchor, a device sequence length, or
// host scalar fallbacks. The caller owns all pointed-to int32 CUDA storage and
// orders its producers before this launch. token_stride is measured in elements.
struct MtpRoundHeadRow {
    const int32_t* tokens         = nullptr;
    const int32_t* accept_len     = nullptr;
    const int32_t* sequence       = nullptr;
    int64_t        token_stride   = 1;
    int32_t        token_count    = 0;
    int32_t        anchor         = 0;
    int32_t        sequence_value = 0;
    int32_t        sequence_bias  = 0;
};

// Writes anchors [B], committed_ends [B], and every combo_tokens [B, W] slot.
// Device sequence values receive sequence_bias; host sequence_value is final.
// Row descriptors travel in launch parameters: no descriptor H2D or sync.
void invokeMtpDSparkRoundHeadPrepare(const std::vector<MtpRoundHeadRow>& rows,
                                     torch::Tensor&                      anchors,
                                     torch::Tensor&                      committed_ends,
                                     torch::Tensor&                      combo_tokens,
                                     int32_t                             tokens_per_batch,
                                     int32_t                             mask_token,
                                     cudaStream_t                        stream);

// Each source row contains F contiguous CUDA int32 values, owned by the caller.
void invokeMtpPositionGather(const std::vector<const int32_t*>& rows, torch::Tensor& bases, cudaStream_t stream);

// Expands [B, F] bases to flat [B * W * F], adding the step to each factor.
// bases may have a non-contiguous row stride; its factor dimension is contiguous.
void invokeMtpPositionExpand(const torch::Tensor& bases, torch::Tensor& output, int64_t width, cudaStream_t stream);

void invokeMtpTargetVerifyPrepare(const torch::Tensor& sequence_lengths,
                                  torch::Tensor&       input_lengths,
                                  torch::Tensor&       prefix_lengths,
                                  torch::Tensor&       sequence_lengths_plus_1,
                                  torch::Tensor&       lm_output_indexes,
                                  int32_t              tokens_per_batch,
                                  cudaStream_t         stream);

void invokeMtpSpecDecodeMetadataPrepare(torch::Tensor& input_lengths,
                                        torch::Tensor& lm_output_indexes,
                                        int32_t        tokens_per_batch,
                                        cudaStream_t   stream);

void invokeMtpSpecDecodeTokensMetadataPrepare(const std::vector<torch::Tensor>& token_columns,
                                              torch::Tensor&                    spec_tokens,
                                              torch::Tensor&                    input_lengths,
                                              torch::Tensor&                    lm_output_indexes,
                                              int32_t                           tokens_per_batch,
                                              cudaStream_t                      stream);

// Fused kernel for dispatchDecodeAsync per-stream state publishing.
// Computes: next_seq_len[i] = decode_prefix_lengths[i] + 1 + accept_len[i]  (int32)
//           hidden_idx[i]   = accept_len[i] - 1                             (int64)
// All inputs/outputs must be contiguous CUDA tensors with numel >= batch_size.
void invokeMtpDispatchStatePrepare(const torch::Tensor& accept_len,
                                   const torch::Tensor& decode_prefix_lengths,
                                   torch::Tensor&       next_seq_len,
                                   torch::Tensor&       hidden_idx,
                                   int64_t              batch_size,
                                   cudaStream_t         stream);

// Batched single-kernel gather for DSpARK round-head per-stream device state:
// replaces O(B) serial eager CUDA index_select/sub/cat launches with 1 kernel.
void invokeDSparkRoundHeadGather(const torch::Tensor& accept_tokens_ptrs,
                                 const torch::Tensor& accept_len_ptrs,
                                 const torch::Tensor& next_seq_len_ptrs,
                                 const torch::Tensor& fallback_anchors,
                                 const torch::Tensor& fallback_ends,
                                 torch::Tensor&       out_anchors,
                                 torch::Tensor&       out_ends,
                                 int64_t              batch_size,
                                 cudaStream_t         stream);

// Batched single-kernel gather for DSpARK per-stream position bases [B, factor].
void invokeDSparkPositionBasesGather(const torch::Tensor& pos_ptrs,
                                     const torch::Tensor& fallback_pos,
                                     torch::Tensor&       out_pos,
                                     int64_t              batch_size,
                                     int64_t              position_factor,
                                     cudaStream_t         stream);

// Computes the two FP32 terms needed by stable log-softmax without materializing
// an FP32 [rows, vocab] tensor: row_max and log(sum(exp(logit - row_max))).
// Keeping the terms separate avoids losing a small normalization correction in
// row_max + correction before the selected logit is subtracted.
void invokeMtpRowLogSoftmaxStats(const torch::Tensor& logits,
                                 torch::Tensor&       row_max,
                                 torch::Tensor&       row_shifted_logsumexp,
                                 int64_t              real_vocab_size,
                                 cudaStream_t         stream);

// Computes target-model logprobs for selected dense rows without gathering a
// [selected_rows, vocab] tensor. source_row_indices maps each compact output
// row to a row in logits and to the corresponding flattened emitted token ID.
// logits may have a padded row stride, but its width must already be cropped to
// the real vocabulary. Top-K values are returned in descending order.
void invokeMtpSelectedRowLogProbs(const torch::Tensor& logits,
                                  const torch::Tensor& source_row_indices,
                                  const torch::Tensor& emitted_token_ids,
                                  torch::Tensor&       token_logprobs,
                                  torch::Tensor&       top_logprob_token_ids,
                                  torch::Tensor&       top_logprobs,
                                  int64_t              top_k,
                                  cudaStream_t         stream);

void invokeMtpSpecSamplerTokenMatrix(const torch::Tensor& history,
                                     const torch::Tensor& draft,
                                     const torch::Tensor& base_lengths,
                                     torch::Tensor&       output,
                                     int64_t              gamma,
                                     cudaStream_t         stream);

// Assemble both page tables directly from device snapshots and pinned host
// suffixes. Returns false without launching for unsupported layouts/devices.
bool tryMtpGatherPageSnapshots(const torch::Tensor&              physical_host,
                               const torch::Tensor&              kernel_host,
                               const std::vector<torch::Tensor>& physical_snapshots,
                               const std::vector<torch::Tensor>& kernel_snapshots,
                               torch::Tensor&                    physical_output,
                               torch::Tensor&                    kernel_output,
                               cudaStream_t                      stream);

// Assemble both page tables directly from device snapshots without host backing
// buffers, zero-filling ragged tails on device. Returns false without launching
// when any snapshot is missing or has an unsupported layout/device.
bool tryMtpGatherPageSnapshots(const std::vector<torch::Tensor>& physical_snapshots,
                               const std::vector<torch::Tensor>& kernel_snapshots,
                               int64_t                           physical_groups,
                               int64_t                           physical_width,
                               int64_t                           kernel_groups,
                               int64_t                           kernel_width,
                               torch::Tensor&                    physical_output,
                               torch::Tensor&                    kernel_output,
                               cudaStream_t                      stream);
}  // namespace rtp_llm
