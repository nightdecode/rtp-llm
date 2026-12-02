#include "rtp_llm/models_py/bindings/cuda/kernels/speculative_sampling/sampling_host.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/speculative_sampling/sampling.h"
#include "rtp_llm/models_py/bindings/core/OpData.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/sampling/host_utils.h"

namespace rtp_llm {
namespace {
bool canUseSplitRejectionSampling(const RejectionSamplingParams&       params,
                                  const RejectionSamplingLaunchConfig& config) {
    return !params.finalize_outputs && !params.target_probs_point_mass && !params.target_probs_indices_d.defined()
           && !params.force_mask_d.defined() && config.batch_size > 0 && config.batch_size <= 8
           && config.num_speculative_tokens == 3 && config.target_vocab_size == 248320 && sampler::isSm120();
}
}  // namespace

cudaError_t dispatchRejectionSampling(const RejectionSamplingParams&       params,
                                      const RejectionSamplingLaunchConfig& config,
                                      cudaStream_t                         stream) {
    float* draft_probs = params.draft_probs_point_mass ? nullptr : params.draft_probs_d.data_ptr<float>();
    if (canUseSplitRejectionSampling(params, config)) {
        const int tiles     = (config.target_vocab_size + 4095) / 4096;
        auto      sums      = torch::empty({config.batch_size, tiles}, params.target_probs_d.options());
        auto      positions = torch::empty({config.batch_size}, params.draft_token_ids_d.options());
        return invokeSplitRejectionSampling(draft_probs,
                                            params.draft_token_ids_d.data_ptr<int32_t>(),
                                            params.uniform_samples_d.data_ptr<float>(),
                                            params.target_probs_d.data_ptr<float>(),
                                            params.target_token_ids_d.data_ptr<int32_t>(),
                                            config.target_token_stride,
                                            params.output_token_ids_d.data_ptr<int32_t>(),
                                            params.output_accepted_token_num_d.data_ptr<int32_t>(),
                                            params.do_sample_d.data_ptr<bool>(),
                                            config.batch_size,
                                            config.num_speculative_tokens,
                                            config.target_vocab_size,
                                            params.draft_probs_point_mass,
                                            sums.data_ptr<float>(),
                                            positions.data_ptr<int32_t>(),
                                            stream);
    }

    // Compact DSpARK distributions are aligned to the target candidate IDs
    // before rejection; the residual then scans K candidates instead of V.
    torch::Tensor aligned_draft_probs, accept_target_probs, accept_draft_probs;
    const bool    compact = params.target_probs_indices_d.defined();
    if (compact) {
        aligned_draft_probs = torch::empty_like(params.target_probs_d.narrow(1, 0, config.num_speculative_tokens));
        auto accept_shape   = std::vector<int64_t>{config.batch_size, config.num_speculative_tokens};
        accept_target_probs = torch::empty(accept_shape, params.target_probs_d.options());
        accept_draft_probs  = torch::empty(accept_shape, params.target_probs_d.options());
        const int draft_compact_width =
            params.draft_probs_indices_d.defined() ? static_cast<int>(params.draft_probs_indices_d.size(2)) : 0;
        cudaError_t remap_err = invokeRemapDraftTopk(
            params.draft_probs_indices_d.defined() ? params.draft_probs_indices_d.data_ptr<int32_t>() : nullptr,
            draft_probs,
            params.draft_token_ids_d.data_ptr<int32_t>(),
            params.target_probs_indices_d.data_ptr<int32_t>(),
            params.target_probs_d.data_ptr<float>(),
            aligned_draft_probs.data_ptr<float>(),
            accept_target_probs.data_ptr<float>(),
            accept_draft_probs.data_ptr<float>(),
            config.batch_size,
            config.num_speculative_tokens,
            config.target_vocab_size,
            draft_compact_width,
            static_cast<int>(params.draft_probs_d.size(2)),
            stream);
        if (remap_err != cudaSuccess) {
            return remap_err;
        }
        draft_probs = aligned_draft_probs.data_ptr<float>();
    }
    return invokeRejectionSampling(draft_probs,
                                   params.draft_token_ids_d.data_ptr<int32_t>(),
                                   params.uniform_samples_d.data_ptr<float>(),
                                   params.target_probs_d.defined() ? params.target_probs_d.data_ptr<float>() : nullptr,
                                   params.target_token_ids_d.data_ptr<int32_t>(),
                                   config.target_token_stride,
                                   params.output_token_ids_d.data_ptr<int32_t>(),
                                   params.output_accepted_token_num_d.data_ptr<int32_t>(),
                                   params.do_sample_d.data_ptr<bool>(),
                                   config.batch_size,
                                   config.num_speculative_tokens,
                                   config.target_vocab_size,
                                   stream,
                                   params.draft_probs_point_mass,
                                   params.target_probs_point_mass,
                                   params.force_mask_d.defined() ? params.force_mask_d.data_ptr<bool>() : nullptr,
                                   params.finalize_outputs,
                                   /*valid_draft_lengths=*/nullptr,
                                   compact ? params.target_probs_indices_d.data_ptr<int32_t>() : nullptr,
                                   compact ? accept_target_probs.data_ptr<float>() : nullptr,
                                   compact ? accept_draft_probs.data_ptr<float>() : nullptr);
}
}  // namespace rtp_llm
