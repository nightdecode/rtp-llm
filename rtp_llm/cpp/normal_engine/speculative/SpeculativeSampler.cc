#include "rtp_llm/cpp/normal_engine/speculative/SpeculativeSampler.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>
#include "rtp_llm/models_py/bindings/core/ExecOps.h"
#if USING_CUDA
#include "rtp_llm/models_py/bindings/cuda/Bf16GemmOp.h"
#endif
#include "rtp_llm/cpp/utils/DebugUtils.h"
#include "rtp_llm/cpp/utils/Logger.h"
#include "rtp_llm/cpp/utils/ProfilingScope.h"

namespace rtp_llm {
namespace speculative {

int dsparkForceTopK() {
    const char* env = std::getenv("RTP_LLM_DSPARK_FORCE_TOPK");
    if (env == nullptr || env[0] == '\0') {
        env = std::getenv("DSV4_PPU_COMPACT_TOPK");
    }
    if (env == nullptr || env[0] == '\0') {
        return 0;
    }
    char*      end = nullptr;
    const long val = std::strtol(env, &end, 10);
    if (end == env || *end != '\0') {
        return 0;
    }
    if (val == 512 || val == 1024 || val == 4096) {
        return static_cast<int>(val);
    }
    return 0;
}

bool dsparkHasMixedSamplingParams(const std::list<GenerateStreamPtr>& streams) {
    if (streams.size() <= 1) {
        return false;
    }
    bool    initialized = false;
    bool    ref_stoch   = false;
    int32_t ref_top_k   = 0;
    float   ref_top_p   = 1.0f;
    for (const auto& stream : streams) {
        const auto& cfg        = *stream->generateConfig();
        const bool  stochastic = cfg.stochastic();
        const int32_t top_k    = stochastic ? (cfg.top_k > 0 ? cfg.top_k : 0) : 1;
        const float   top_p    = (!stochastic || std::abs(cfg.top_p) < 1e-7f || std::abs(cfg.top_p - 1.0f) < 1e-7f) ?
                                     1.0f :
                                     cfg.top_p;
        if (!initialized) {
            ref_stoch   = stochastic;
            ref_top_k   = top_k;
            ref_top_p   = top_p;
            initialized = true;
        } else if (stochastic != ref_stoch || top_k != ref_top_k || std::abs(top_p - ref_top_p) > 1e-7f) {
            return true;
        }
    }
    return false;
}

FastTopKSamplerOutput FastTopKSampler::forward(const torch::Tensor& logits, int top_k) {
    FastTopKSamplerOutput output;

    if (top_k == 1) {
        output.token_ids = torch::argmax(logits, -1, true);
        output.all_probs = torch::zeros_like(logits).scatter_(-1, output.token_ids, 1.0);
    } else {
        auto draft_probs = torch::softmax(logits, -1);
        output.token_ids = std::get<1>(torch::topk(draft_probs, top_k, -1));
        output.all_probs = std::move(draft_probs);
    }

    int batch_size = output.token_ids.size(0);
    execMappingDraft2Target({output.token_ids, d2t_map_, batch_size, 0, 1});

    return output;
}

SamplerOutput SpeculativeSampler::sampleDSparkDraft(const torch::Tensor& base_logits,
                                                    const torch::Tensor& anchors,
                                                    const torch::Tensor& temperature,
                                                    const torch::Tensor& markov_w1,
                                                    const torch::Tensor& markov_w2,
                                                    size_t               draft_vocab_size) const {
    RTP_LLM_PROFILE_SCOPE("speculative_sampler.sample_dspark_draft");
    RTP_LLM_CHECK_WITH_INFO(temperature.defined() && temperature.is_cuda() && temperature.is_contiguous()
                                && temperature.scalar_type() == torch::kFloat32 && temperature.dim() == 1,
                            "DSpARK draft temperatures must be contiguous CUDA FP32 [B]");
    const auto batch_size = temperature.numel();
    RTP_LLM_CHECK_WITH_INFO(base_logits.defined() && base_logits.is_cuda() && base_logits.is_contiguous()
                                && base_logits.scalar_type() == torch::kFloat32 && base_logits.dim() == 2
                                && base_logits.size(0) == batch_size * static_cast<int64_t>(propose_step_)
                                && base_logits.size(1) >= static_cast<int64_t>(draft_vocab_size),
                            "DSpARK C++ lm_head must emit contiguous CUDA FP32 [B*gamma,vocab_padded] logits with "
                            "vocab_padded >= draft vocab size");
    RTP_LLM_CHECK_WITH_INFO(anchors.defined() && anchors.is_cuda() && anchors.numel() == batch_size,
                            "DSpARK anchors must be a CUDA tensor with one token per request");

#if defined(USE_PPU) && USE_PPU
    if (markov_w1.scalar_type() == torch::kBFloat16 && markov_w2.scalar_type() == torch::kBFloat16) {
        auto [fused_tokens, fused_probs] = execDSparkMarkovStochasticChain(base_logits,
                                                                           anchors,
                                                                           temperature,
                                                                           markov_w1,
                                                                           markov_w2,
                                                                           static_cast<int64_t>(draft_vocab_size),
                                                                           static_cast<int64_t>(propose_step_),
                                                                           d2t_map_);
        if (fused_tokens.defined() && fused_probs.defined()) {
            SamplerOutput output;
            output.token_ids                = std::move(fused_tokens);
            output.all_probs                = std::move(fused_probs);
            output.token_ids_are_point_mass = false;
            return output;
        }
    }
#endif

    auto previous_tokens = anchors.reshape({batch_size}).to(torch::kLong);
    auto all_probabilities =
        torch::empty({batch_size, static_cast<int64_t>(propose_step_), static_cast<int64_t>(draft_vocab_size)},
                     torch::TensorOptions().dtype(torch::kFloat32).device(base_logits.device()));
    std::vector<torch::Tensor> token_columns;
    token_columns.reserve(propose_step_);
    // lm_head shards are padded to a TP alignment before gather. Sampling
    // must ignore those synthetic tail columns just like the regular target
    // sampler ignores padded vocabulary rows.
    auto proposal_logits =
        base_logits.narrow(1, 0, draft_vocab_size)
            .view({batch_size, static_cast<int64_t>(propose_step_), static_cast<int64_t>(draft_vocab_size)});
    auto temperature_column = temperature.unsqueeze(1);

    for (int64_t step = 0; step < static_cast<int64_t>(propose_step_); ++step) {
        auto          markov_embedding = markov_w1.index_select(0, previous_tokens);
        torch::Tensor logits;
#if USING_CUDA
        if (markov_embedding.scalar_type() == torch::kBFloat16 && markov_w2.scalar_type() == torch::kBFloat16) {
            logits = torch_ext::cublas_gemm_bf16_bf16_fp32_add(
                markov_embedding, markov_w2, proposal_logits.select(1, step));
        } else
#endif
        {
            auto markov_bias = torch::mm(markov_embedding, markov_w2.transpose(0, 1)).to(torch::kFloat32);
            logits           = proposal_logits.select(1, step) + markov_bias;
        }

        // Draft q applies request temperature only. Materialize that exact
        // dense distribution once, sample from it with FlashInfer, and pass
        // the same q to rejection sampling. Request top-k/top-p stay target-side.
        logits.div_(temperature_column);
        auto sampling_probabilities = torch::softmax(logits, -1);
        auto sampled_draft_tokens   = execSampleFromProbs(sampling_probabilities).to(torch::kInt32);
        auto sampled_target_tokens  = sampled_draft_tokens;
        if (d2t_map_.defined()) {
            sampled_target_tokens = d2t_map_.index_select(0, sampled_draft_tokens.to(torch::kLong)).to(torch::kInt32);
        }
        all_probabilities.select(1, step).copy_(sampling_probabilities);
        token_columns.push_back(sampled_target_tokens);
        previous_tokens = sampled_target_tokens.to(torch::kLong);
    }

    SamplerOutput output;
    output.token_ids                = torch::stack(token_columns, 1).contiguous();
    output.all_probs                = std::move(all_probabilities);
    output.token_ids_are_point_mass = false;
    return output;
}

SamplerOutput SpeculativeSampler::sampleDSparkDraftGreedy(const torch::Tensor& base_logits,
                                                          const torch::Tensor& anchors,
                                                          const torch::Tensor& markov_w1,
                                                          const torch::Tensor& markov_w2,
                                                          size_t               draft_vocab_size) const {
    RTP_LLM_PROFILE_SCOPE("speculative_sampler.sample_dspark_draft_greedy");
    RTP_LLM_CHECK_WITH_INFO(anchors.defined() && anchors.is_cuda(),
                            "DSpARK anchors must be a CUDA tensor with one token per request");
    const auto batch_size = anchors.numel();
    RTP_LLM_CHECK_WITH_INFO(base_logits.defined() && base_logits.is_cuda() && base_logits.is_contiguous()
                                && base_logits.scalar_type() == torch::kFloat32 && base_logits.dim() == 2
                                && base_logits.size(0) == batch_size * static_cast<int64_t>(propose_step_)
                                && base_logits.size(1) >= static_cast<int64_t>(draft_vocab_size),
                            "DSpARK C++ lm_head must emit contiguous CUDA FP32 [B*gamma,vocab_padded] logits with "
                            "vocab_padded >= draft vocab size");

#if defined(USE_PPU) && USE_PPU
    if (markov_w1.scalar_type() == torch::kBFloat16 && markov_w2.scalar_type() == torch::kBFloat16) {
        auto fused_tokens = execDSparkMarkovGreedyChain(base_logits,
                                                        anchors,
                                                        markov_w1,
                                                        markov_w2,
                                                        static_cast<int64_t>(draft_vocab_size),
                                                        static_cast<int64_t>(propose_step_),
                                                        d2t_map_);
        if (fused_tokens.defined()) {
            SamplerOutput output;
            output.token_ids                = std::move(fused_tokens);
            output.token_ids_are_point_mass = true;
            return output;
        }
    }
#endif

    auto previous_tokens = anchors.reshape({batch_size}).to(torch::kLong);
    auto proposal_logits =
        base_logits.narrow(1, 0, draft_vocab_size)
            .view({batch_size, static_cast<int64_t>(propose_step_), static_cast<int64_t>(draft_vocab_size)});
    std::vector<torch::Tensor> token_columns;
    token_columns.reserve(propose_step_);
    for (int64_t step = 0; step < static_cast<int64_t>(propose_step_); ++step) {
        auto          markov_embedding = markov_w1.index_select(0, previous_tokens);
        torch::Tensor logits;
#if USING_CUDA
        if (markov_embedding.scalar_type() == torch::kBFloat16 && markov_w2.scalar_type() == torch::kBFloat16) {
            // Fused BF16xBF16->FP32 GEMM with beta=1.0 directly accumulates
            // proposal_logits in FP32, skipping BF16->FP32 cast and add_.
            logits = torch_ext::cublas_gemm_bf16_bf16_fp32_add(
                markov_embedding, markov_w2, proposal_logits.select(1, step));
        } else
#endif
        {
            // Same FP32 logits as sampleDSparkDraft; a separate cast keeps the
            // add on the vectorized FP32 path (a mixed BF16 + FP32 add is not).
            logits = torch::mm(markov_embedding, markov_w2.transpose(0, 1)).to(torch::kFloat32);
            logits.add_(proposal_logits.select(1, step));
        }
        // A greedy q is the argmax one-hot of these logits at any positive
        // temperature, so no softmax is needed.
        auto draft_tokens = execRowArgmax(logits);
        if (d2t_map_.defined()) {
            draft_tokens = d2t_map_.index_select(0, draft_tokens);
        }
        token_columns.push_back(draft_tokens);
        previous_tokens = draft_tokens;
    }

    SamplerOutput output;
    output.token_ids                = torch::stack(token_columns, 1).to(torch::kInt32);
    output.token_ids_are_point_mass = true;
    return output;
}

torch::Tensor dflashDraftProbabilities(const torch::Tensor& logits, const GenerateConfig& config) {
    TORCH_CHECK(logits.dim() == 2 && logits.size(1) > 0, "DFlash logits must be [tokens,vocab]");
    auto scores = logits.to(torch::kFloat32);
    // Greedy requests never read the sampling parameters, so settle them first:
    // the repo's own smoke load sends {temperature: 0, top_p: 0} and admission
    // accepts it (see case_runner.py).
    if (!config.stochastic() || config.temperature == 0.0f) {
        return torch::zeros_like(scores).scatter_(-1, scores.argmax(-1, true), 1.0);
    }
    // Admission lets unusable sampling parameters through: the OpenAI endpoint
    // passes top_p = 0 / > 1 through unchanged and is_positive_number accepts
    // inf temperatures. This function runs inside the engine loop thread, so
    // instead of failing the whole engine, normalize admission-tolerant values
    // the same way MtpExecutor::decodeStep sanitizes DSpARK temperatures: an
    // invalid temperature or top_p falls back to 1.0 (no temperature skew, no
    // nucleus cut) and a non-positive top_k means "no top-k filtering".
    constexpr float kMinDraftTemperature = 1.0e-6f;
    auto temperature =
        std::isfinite(config.temperature) && config.temperature > 0.0f ? config.temperature : 1.0f;
    // Tiny positive temperatures (e.g. denormals) survive the normalization
    // above but overflow scores/temperature to inf, which turns softmax into
    // NaN; multinomial on NaN then fails in the engine loop thread or samples
    // a garbage token. Apply the same floor as the DSpARK sanitize.
    temperature = std::max(temperature, kMinDraftTemperature);
    const auto top_k      = config.top_k > 0 ? config.top_k : 0;
    const auto top_p      = std::isfinite(config.top_p) && config.top_p > 0.0f && config.top_p <= 1.0f ? config.top_p : 1.0f;
    scores                = scores / temperature;
    torch::Tensor indices;
    if (top_k > 0 && top_k < scores.size(1)) {
        auto top = scores.topk(top_k, -1);
        scores   = std::get<0>(top);
        indices  = std::get<1>(top);
    }
    auto probabilities = torch::softmax(scores, -1);
    if (top_p < 1.0f) {
        auto sorted               = probabilities.sort(-1, /*descending=*/true);
        auto sorted_probabilities = std::get<0>(sorted);
        // Keep the token crossing the nucleus threshold, as in the reference.
        auto keep            = sorted_probabilities.cumsum(-1) - sorted_probabilities < top_p;
        sorted_probabilities = sorted_probabilities * keep;
        probabilities        = torch::zeros_like(probabilities).scatter_(-1, std::get<1>(sorted), sorted_probabilities);
        probabilities        = probabilities / probabilities.sum(-1, true);
    }
    if (indices.defined()) {
        probabilities = torch::zeros_like(logits, probabilities.options()).scatter_(-1, indices, probabilities);
    }
    return probabilities;
}

SamplerOutput SpeculativeSampler::sampleDFlashDraft(const torch::Tensor&                base_logits,
                                                    const std::list<GenerateStreamPtr>& streams,
                                                    size_t                              draft_vocab_size) const {
    RTP_LLM_PROFILE_SCOPE("speculative_sampler.sample_dflash_draft");
    const auto batch_size = static_cast<int64_t>(streams.size());
    TORCH_CHECK(!d2t_map_.defined(), "DFlash samples in the full target vocabulary");
    TORCH_CHECK(batch_size > 0 && propose_step_ > 0 && base_logits.dim() == 2
                    && base_logits.size(0) == batch_size * static_cast<int64_t>(propose_step_)
                    && base_logits.size(1) >= static_cast<int64_t>(draft_vocab_size),
                "DFlash logits must contain only mask rows: [B*gamma,vocab_padded]");
    auto logits =
        base_logits.narrow(1, 0, draft_vocab_size)
            .reshape({batch_size, static_cast<int64_t>(propose_step_), static_cast<int64_t>(draft_vocab_size)});
    std::vector<torch::Tensor> probability_rows;
    std::vector<torch::Tensor> token_rows;
    probability_rows.reserve(batch_size);
    token_rows.reserve(batch_size);
    bool    all_greedy = true;
    int64_t row        = 0;
    for (const auto& stream : streams) {
        TORCH_CHECK(stream->maxBatchSize() == 1 && !stream->hasNumBeams(),
                    "DFlash does not support tiled or beam sampling");
        const auto shared_config = stream->generateConfig();
        // Copy locally before sanitizing so shared GenerateConfig is never mutated in place.
        GenerateConfig sanitized_config = *shared_config;
        // Greedy requests short-circuit inside dflashDraftProbabilities and
        // never read the sampling parameters, so only stochastic requests need
        // the admission-tolerant sanitize; mirror MtpExecutor::decodeStep's
        // DSpARK handling and log the substitution so a misconfigured client
        // stays visible to operators instead of failing silently.
        if (sanitized_config.stochastic() && sanitized_config.temperature != 0.0f) {
            if (!std::isfinite(sanitized_config.temperature) || sanitized_config.temperature < 0.0f) {
                RTP_LLM_LOG_WARNING("DFlash received invalid sampling temperature=%g for stream=%ld; using 1.0",
                                    sanitized_config.temperature,
                                    stream->streamId());
                sanitized_config.temperature = 1.0f;
            }
            if (sanitized_config.top_k < 0) {
                RTP_LLM_LOG_WARNING("DFlash received invalid top_k=%d for stream=%ld; using 0",
                                    sanitized_config.top_k,
                                    stream->streamId());
                sanitized_config.top_k = 0;
            }
            if (!std::isfinite(sanitized_config.top_p) || sanitized_config.top_p <= 0.0f
                || sanitized_config.top_p > 1.0f) {
                RTP_LLM_LOG_WARNING("DFlash received invalid top_p=%g for stream=%ld; using 1.0",
                                    sanitized_config.top_p,
                                    stream->streamId());
                sanitized_config.top_p = 1.0f;
            }
        }
        auto       probabilities = dflashDraftProbabilities(logits[row++], sanitized_config);
        const bool greedy        = !sanitized_config.stochastic() || sanitized_config.temperature == 0.0f;
        all_greedy                = all_greedy && greedy;
        torch::Tensor tokens;
        if (greedy) {
            tokens = probabilities.argmax(-1);
        } else {
            auto generator = stream->getGenerator();
            tokens         = torch::multinomial(probabilities,
                                        1,
                                        false,
                                        generator.defined() ? std::optional<at::Generator>(generator) : std::nullopt)
                         .squeeze(-1);
        }
        token_rows.push_back(tokens.to(torch::kInt32));
        probability_rows.push_back(std::move(probabilities));
    }
    SamplerOutput output;
    output.token_ids                = torch::stack(token_rows).contiguous();
    output.token_ids_are_point_mass = all_greedy;
    if (!all_greedy) {
        // Mixed batches retain explicit one-hot q for their greedy rows.
        output.all_probs = torch::stack(probability_rows).contiguous();
    }
    return output;
}

SpeculativeSamplerOutput SpeculativeSampler::forward(const SpeculativeSamplingParams& params,
                                                     SamplerOutput&                   draft_sampler_output,
                                                     SamplerOutput&                   target_sampler_output) {
    // TensorHolder release point (SpeculativeSampler): advances host tensors
    // staged for rejection sampling H2D in the previous forward.
    buffer_holder_.release();
    SpeculativeSamplerOutput sample_output;
    batchSample(sample_output, params, draft_sampler_output, target_sampler_output);

    return sample_output;
}

void SpeculativeSampler::batchSample(SpeculativeSamplerOutput&        sample_output,
                                     const SpeculativeSamplingParams& params,
                                     SamplerOutput&                   draft_sampler_output,
                                     SamplerOutput&                   target_sampler_output) const {
    RTP_LLM_PROFILE_SCOPE("speculative_sampler.batchSample");
    torch::Device target_device = getTorchCudaDevice();

    const int batch_size = params.do_sample.size(0);

    auto       draft_token_ids         = draft_sampler_output.token_ids;
    auto       draft_token_probs       = draft_sampler_output.all_probs;
    auto       target_token_probs      = target_sampler_output.all_probs;
    auto       draft_candidate_ids     = draft_sampler_output.all_probs_indices;
    auto       target_candidate_ids    = target_sampler_output.all_probs_indices;
    const bool draft_probs_point_mass  = draft_sampler_output.token_ids_are_point_mass;
    const bool target_probs_point_mass = target_sampler_output.token_ids_are_point_mass;

    if (draft_candidate_ids.defined() && !target_candidate_ids.defined()) {
        // Target fell back to dense probabilities; expand compact draft probs to match.
        auto dense = torch::zeros({draft_token_probs.size(0), draft_token_probs.size(1), target_token_probs.size(2)},
                                  draft_token_probs.options());
        dense.scatter_(2, draft_candidate_ids.to(torch::kLong), draft_token_probs);
        draft_token_probs   = std::move(dense);
        draft_candidate_ids = torch::Tensor();
    }

    auto draft_token_ids_d_t = draft_token_ids;
    if (!draft_token_ids_d_t.is_cuda()) {
        buffer_holder_.hold_host(draft_token_ids_d_t);
        draft_token_ids_d_t = draft_token_ids_d_t.to(target_device, true);
    }

    auto target_token_ids_d_t = target_sampler_output.token_ids;
    if (!target_token_ids_d_t.is_cuda()) {
        buffer_holder_.hold_host(target_token_ids_d_t);
        target_token_ids_d_t = target_token_ids_d_t.to(target_device, true);
    }

    // Pack do_sample (row 0) and force_mask (row 1) into a single pinned H2D upload.
    auto do_sample_cpu = params.do_sample.is_cpu() && params.do_sample.scalar_type() == torch::kBool
                                 && params.do_sample.is_contiguous() ?
                             params.do_sample :
                             params.do_sample.cpu().to(torch::kBool).contiguous();
    auto force_accept_cpu =
        params.force_accept.defined() ?
            (params.force_accept.is_cpu() && params.force_accept.scalar_type() == torch::kBool
                     && params.force_accept.is_contiguous() ?
                 params.force_accept :
                 params.force_accept.cpu().to(torch::kBool).contiguous()) :
            torch::Tensor();
    auto        masks          = torch::empty({2, (long)batch_size},
                                      torch::TensorOptions().dtype(torch::kBool).pinned_memory(true));
    bool*       do_sample_ptr  = masks.data_ptr<bool>();
    bool*       force_mask_ptr = do_sample_ptr + batch_size;
    const bool* src_do_sample  = do_sample_cpu.data_ptr<bool>();
    const bool* src_force =
        force_accept_cpu.defined() && force_accept_cpu.numel() == batch_size ? force_accept_cpu.data_ptr<bool>() : nullptr;
    bool has_force = false;
    for (int idx = 0; idx < batch_size; ++idx) {
        do_sample_ptr[idx]  = src_do_sample[idx];
        force_mask_ptr[idx] = src_force != nullptr ? src_force[idx] : false;
        has_force |= force_mask_ptr[idx];
    }
    buffer_holder_.hold_host(masks);

    const bool finalize_in_kernel = execRejectionSamplingSupportsFinalize();

    auto          rand_options  = torch::TensorOptions().device(target_device).dtype(torch::kFloat);
    const int64_t uniform_width = static_cast<int64_t>(propose_step_) + 1;

    // Only stochastic, non-forced rows consume uniform_samples_d. Skip RNG
    // launches completely on all-greedy / all-forced batches.
    std::vector<bool> needs_uniform(static_cast<size_t>(batch_size), false);
    bool              any_needs_uniform      = false;
    bool              all_needed_rows_seeded = true;
    for (int idx = 0; idx < batch_size; ++idx) {
        const bool need    = do_sample_ptr[idx] && !(finalize_in_kernel && force_mask_ptr[idx]);
        needs_uniform[idx] = need;
        any_needs_uniform |= need;
        if (need) {
            const bool has_gen = static_cast<size_t>(idx) < params.generators.size() && params.generators[idx].defined();
            all_needed_rows_seeded &= has_gen;
        }
    }

    torch::Tensor uniform_samples_d;
    if (!any_needs_uniform) {
        const auto uniform_device =
            target_device.is_cuda() ?
                torch::Device(target_device.type(), cuda_graph::graphGetCurrentStream().device_index()) :
                target_device;
        if (!uniform_samples_buffer_.defined() || uniform_samples_buffer_.device() != uniform_device
            || uniform_samples_buffer_.size(0) < batch_size || uniform_samples_buffer_.size(1) != uniform_width) {
            uniform_samples_buffer_ = torch::zeros({(long)batch_size, uniform_width}, rand_options);
        }
        uniform_samples_d = uniform_samples_buffer_.narrow(0, 0, (long)batch_size);
    } else {
        if (all_needed_rows_seeded) {
            uniform_samples_d = torch::zeros({(long)batch_size, uniform_width}, rand_options);
        } else {
            uniform_samples_d = torch::rand({(long)batch_size, uniform_width}, rand_options);
        }
        for (int idx = 0; idx < batch_size; ++idx) {
            if (needs_uniform[idx] && static_cast<size_t>(idx) < params.generators.size()
                && params.generators[idx].defined()) {
                uniform_samples_d[idx].uniform_(0, 1, params.generators[idx]);
            }
        }
    }

    auto       masks_d      = masks.to(target_device, true);
    auto       do_sample_d  = masks_d.select(0, 0);
    const auto force_mask   = has_force ? masks_d.select(0, 1) : torch::Tensor();
    auto       force_mask_d = finalize_in_kernel ? force_mask : torch::Tensor();

    auto draft_token_probs_d_t  = draft_token_probs;
    auto target_token_probs_d_t = target_token_probs;

    auto          int_out_options = torch::TensorOptions().device(target_device).dtype(torch::kInt32).requires_grad(false);
    const int64_t token_count     = static_cast<int64_t>(batch_size) * (propose_step_ + 1);
    auto          result_d        = finalize_in_kernel ?
                                        torch::empty({token_count + static_cast<int64_t>(batch_size)}, int_out_options) :
                                        torch::Tensor();
    auto          output_token_ids_d =
        finalize_in_kernel ? result_d.narrow(0, 0, token_count).view({(long)batch_size, (long)(propose_step_ + 1)}) :
                             torch::zeros({(long)batch_size, (long)propose_step_ + 1}, int_out_options);
    auto output_accepted_token_num_d = finalize_in_kernel ? result_d.narrow(0, token_count, batch_size) :
                                                            torch::zeros({(long)batch_size}, int_out_options);

    RTP_LLM_CHECK_WITH_INFO(draft_probs_point_mass
                                || (draft_token_probs_d_t.defined() && draft_token_probs_d_t.dim() == 3),
                            "draft probabilities must be [B, steps, vocab] unless token ids define a point mass");
    if (!draft_probs_point_mass && !target_candidate_ids.defined()
        && draft_token_probs_d_t.size(2) != target_token_probs_d_t.size(2)) {
        const int64_t target_vocab_size = target_token_probs_d_t.size(2);
        const int64_t num_spec          = draft_token_probs_d_t.size(1);

        // Reuse pre-allocated padding buffer to avoid per-forward GPU allocation.
        // Grow-only along batch / num_spec dims; vocab dim must match exactly.
        const bool need_realloc = !draft_probs_padding_buffer_.defined()
                                  || draft_probs_padding_buffer_.size(0) < (int64_t)batch_size
                                  || draft_probs_padding_buffer_.size(1) < num_spec
                                  || draft_probs_padding_buffer_.size(2) != target_vocab_size
                                  || draft_probs_padding_buffer_.dtype() != draft_token_probs_d_t.dtype()
                                  || draft_probs_padding_buffer_.device() != draft_token_probs_d_t.device();
        if (need_realloc) {
            const int64_t cap_b =
                std::max((int64_t)batch_size,
                         draft_probs_padding_buffer_.defined() ? draft_probs_padding_buffer_.size(0) : (int64_t)0);
            const int64_t cap_s = std::max(
                num_spec, draft_probs_padding_buffer_.defined() ? draft_probs_padding_buffer_.size(1) : (int64_t)0);
            draft_probs_padding_buffer_ =
                torch::zeros({cap_b, cap_s, target_vocab_size}, draft_token_probs_d_t.options());
        }

        auto draft_probs_padding = draft_probs_padding_buffer_.narrow(0, 0, (int64_t)batch_size).narrow(1, 0, num_spec);
        draft_probs_padding.zero_();
        if (d2t_map_.defined()) {
            draft_probs_padding.index_put_({torch::indexing::Slice(), torch::indexing::Slice(), d2t_map_},
                                           draft_token_probs_d_t);
        } else {
            // Full-vocabulary DFlash omits synthetic lm-head padding from q.
            // The target sampler retains padded columns, each with zero mass.
            RTP_LLM_CHECK_WITH_INFO(draft_token_probs_d_t.size(2) <= target_vocab_size,
                                    "draft vocabulary exceeds target vocabulary without a d2t map");
            draft_probs_padding.narrow(2, 0, draft_token_probs_d_t.size(2)).copy_(draft_token_probs_d_t);
        }
        draft_token_probs_d_t = draft_probs_padding;
    }

    {
        RTP_LLM_PROFILE_SCOPE("speculative_sampler.batchSample.execRejectionSampling");
        execRejectionSampling({
            draft_token_probs_d_t,
            draft_token_ids_d_t,
            uniform_samples_d,
            target_token_probs_d_t,
            target_token_ids_d_t,
            output_token_ids_d,
            output_accepted_token_num_d,
            do_sample_d,
            draft_probs_point_mass,
            target_probs_point_mass,
            force_mask_d,
            finalize_in_kernel,
            draft_candidate_ids,
            target_candidate_ids,
        });
    }

    RTP_LLM_PROFILE_SCOPE("speculative_sampler.batchSample.post_rejection_sampling");

    if (!finalize_in_kernel) {
        if (force_mask.defined()) {
            RTP_LLM_PROFILE_SCOPE("speculative_sampler.batchSample.post_rejection_sampling.forceSpAccept");
            // target_token_ids_d_t layout: [batch_size * (propose_step+1), token_stride]
            // Extract the bonus token at position propose_step for each batch item.
            int64_t token_stride = target_token_ids_d_t.size(1);
            auto    target_bonus_t =
                target_token_ids_d_t.reshape({(long)batch_size, (long)(propose_step_ + 1), token_stride});
            auto target_bonus = target_bonus_t.select(1, propose_step_).select(1, token_stride - 1).unsqueeze(1);
            // forced_tokens: draft tokens [0..propose_step-1] + target bonus
            auto forced_tokens = torch::cat({draft_token_ids_d_t, target_bonus}, 1);
            auto force_mask_2d = force_mask.unsqueeze(1).expand_as(output_token_ids_d);
            output_token_ids_d = torch::where(force_mask_2d, forced_tokens, output_token_ids_d);
            output_accepted_token_num_d =
                torch::where(force_mask,
                             torch::full_like(output_accepted_token_num_d, (int32_t)(propose_step_ + 1)),
                             output_accepted_token_num_d);
        }

        // use async sample here, we assume accept all tokens
        // so we need to reset -1 to 0 in output_token_ids_d
#if defined(USE_PPU) && USE_PPU
        output_token_ids_d.masked_fill_(output_token_ids_d == -1, 0);
#else
        output_token_ids_d.index_put_({output_token_ids_d == -1}, 0);
#endif
    }
    sample_output.accept_tokens = output_token_ids_d;
    sample_output.accept_len    = output_accepted_token_num_d;
}

}  // namespace speculative
}  // namespace rtp_llm
