#include "sampling.h"

#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <ATen/cuda/CUDAGraphsUtils.cuh>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <optional>
#include <string>
#include <tuple>

#include "flashinfer/air_top_p.cuh"
#include "flashinfer/sampling.cuh"

namespace flashinfer {
namespace sampling {

// Softmax, top-p filtering and sampling for 512, 1024 or 4096 candidates per row.
// Reuses FlashInfer's nucleus search and CDF draw (100% standard CUDA).
template<uint32_t BLOCK_THREADS, uint32_t WIDTH>
__global__ void FusedSoftmaxTopPSamplingKernel(const float* __restrict__ scaled_logits,
                                               float* __restrict__ q_out,
                                               int32_t* __restrict__ token_out,
                                               bool* __restrict__ success_out,
                                               const float* __restrict__ top_p_arr,
                                               float top_p_val,
                                               const float* __restrict__ logit_scale_arr,
                                               float logit_scale_val,
                                               const uint64_t* __restrict__ seed_in,
                                               uint64_t seed_val,
                                               const uint64_t* __restrict__ offset_in,
                                               uint64_t offset_val) {
    constexpr uint32_t ITEMS = WIDTH / BLOCK_THREADS;
    static_assert(WIDTH % BLOCK_THREADS == 0, "width must be a multiple of the block size");
    using FloatReduce = cub::BlockReduce<float, BLOCK_THREADS>;

    constexpr uint32_t VEC_SIZE = 16 / sizeof(float);  // 4: whole row in one helper call
    static_assert(WIDTH == BLOCK_THREADS * VEC_SIZE, "the row must fit one sampling helper call");
    using SampleStorage = flashinfer::sampling::SamplingTempStorage<BLOCK_THREADS, SCAN_ALGO, REDUCE_ALGO>;

    __shared__ typename FloatReduce::TempStorage reduce_storage;
    __shared__ float                             smem_broadcast;
    __shared__ float                             search_results[4];
    __shared__ __align__(16) float               smem_probs[WIDTH];
    __shared__ SampleStorage                     sample_storage;

    const uint32_t row         = blockIdx.x, lane = threadIdx.x;
    const float    top_p       = top_p_arr == nullptr ? top_p_val : top_p_arr[row];
    const float    logit_scale = logit_scale_arr == nullptr ? logit_scale_val : logit_scale_arr[row];
    const float*   logits      = scaled_logits + static_cast<size_t>(row) * WIDTH;
    float*         q_row       = q_out + static_cast<size_t>(row) * WIDTH;

    float values[ITEMS];
    float local_max = -cuda::std::numeric_limits<float>::infinity();
#pragma unroll
    for (uint32_t i = 0; i < ITEMS; ++i) {
        values[i] = logits[i * BLOCK_THREADS + lane] * logit_scale;
        local_max = fmaxf(local_max, values[i]);
    }
    float row_max = FloatReduce(reduce_storage).Reduce(local_max, MaxReduceOp{});
    if (lane == 0) {
        smem_broadcast = row_max;
    }
    __syncthreads();
    row_max = smem_broadcast;
    __syncthreads();

    float exp_values[ITEMS];
    float local_sum = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < ITEMS; ++i) {
        exp_values[i] = __expf(values[i] - row_max);
        local_sum += exp_values[i];
    }
    float row_sum = FloatReduce(reduce_storage).Sum(local_sum);
    if (lane == 0) {
        smem_broadcast = row_sum;
    }
    __syncthreads();
    row_sum = smem_broadcast;
    if (!(row_sum > 0.0f) || !isfinite(row_sum)) {
        if (lane == 0) {
            token_out[row] = 0;
            if (success_out != nullptr) {
                success_out[row] = false;
            }
        }
        for (uint32_t i = 0; i < ITEMS; ++i) {
            q_row[i * BLOCK_THREADS + lane] = 0.0f;
        }
        return;
    }
#pragma unroll
    for (uint32_t i = 0; i < ITEMS; ++i) {
        smem_probs[i * BLOCK_THREADS + lane] = exp_values[i] / row_sum;
    }
    __syncthreads();

    float normalizer = 1.0f;
    if (top_p >= 1.0f || top_p <= 0.0f) {
        float thread_sum = 0.0f;
#pragma unroll
        for (uint32_t i = 0; i < ITEMS; ++i) {
            thread_sum += smem_probs[i * BLOCK_THREADS + lane];
        }
        float renorm_sum = FloatReduce(reduce_storage).Sum(thread_sum);
        if (lane == 0) {
            smem_broadcast = renorm_sum;
        }
        __syncthreads();
        renorm_sum        = smem_broadcast;
        const float denom = (renorm_sum <= 1e-8f) ? 1.0f : renorm_sum;
        normalizer        = math::ptx_rcp(denom);
#pragma unroll
        for (uint32_t i = 0; i < ITEMS; ++i) {
            const uint32_t idx = i * BLOCK_THREADS + lane;
            smem_probs[idx]    = smem_probs[idx] * normalizer;
        }
        __syncthreads();
    } else {
        float thread_max_prob = 0.0f;
#pragma unroll
        for (uint32_t i = 0; i < ITEMS; ++i) {
            thread_max_prob = fmaxf(thread_max_prob, smem_probs[i * BLOCK_THREADS + lane]);
        }
        float max_prob = FloatReduce(reduce_storage).Reduce(thread_max_prob, MaxReduceOp{});
        if (lane == 0) {
            smem_broadcast = max_prob;
        }
        __syncthreads();
        max_prob = smem_broadcast;

        float low = 0.0f, high = max_prob;
        float min_gt_low = 0.0f, max_le_high = 0.0f;
        float sum_low       = 1.0f;
        int   search_rounds = 0;
        do {
            const float pivot_0           = ieee_div(ieee_add(high, ieee_mul(2.f, low)), 3.f);
            const float pivot_1           = ieee_div(ieee_add(ieee_mul(2.f, high), low), 3.f);
            float       thread_gt_pivot_0 = 0.0f, thread_gt_pivot_1 = 0.0f;
            float       thread_min_gt_low = high, thread_max_le_high = low;
#pragma unroll
            for (uint32_t i = 0; i < ITEMS; ++i) {
                const float v = smem_probs[i * BLOCK_THREADS + lane];
                if (v > pivot_0) {
                    thread_gt_pivot_0 += v;
                }
                if (v > pivot_1) {
                    thread_gt_pivot_1 += v;
                }
                if (v > low) {
                    thread_min_gt_low = fminf(thread_min_gt_low, v);
                }
                if (v <= high) {
                    thread_max_le_high = fmaxf(thread_max_le_high, v);
                }
            }
            float aggregate_gt_pivot_0 = FloatReduce(reduce_storage).Sum(thread_gt_pivot_0);
            __syncthreads();
            float aggregate_gt_pivot_1 = FloatReduce(reduce_storage).Sum(thread_gt_pivot_1);
            __syncthreads();
            float next_min_gt_low = FloatReduce(reduce_storage).Reduce(thread_min_gt_low, MinReduceOp{});
            __syncthreads();
            float next_max_le_high = FloatReduce(reduce_storage).Reduce(thread_max_le_high, MaxReduceOp{});
            if (lane == 0) {
                search_results[0] = aggregate_gt_pivot_0;
                search_results[1] = aggregate_gt_pivot_1;
                search_results[2] = next_min_gt_low;
                search_results[3] = next_max_le_high;
            }
            __syncthreads();
            aggregate_gt_pivot_0 = search_results[0];
            aggregate_gt_pivot_1 = search_results[1];
            min_gt_low           = search_results[2];
            max_le_high          = search_results[3];

            if (aggregate_gt_pivot_1 >= top_p) {
                low     = pivot_1;
                sum_low = aggregate_gt_pivot_1;
            } else if (aggregate_gt_pivot_0 >= top_p) {
                low     = pivot_0;
                high    = fminf(pivot_1, max_le_high);
                sum_low = aggregate_gt_pivot_0;
            } else {
                high = fminf(pivot_0, max_le_high);
            }
            __syncthreads();
        } while (min_gt_low != max_le_high && ++search_rounds < 64);

        normalizer = math::ptx_rcp(fmaxf(sum_low, 1e-8f));
#pragma unroll
        for (uint32_t i = 0; i < ITEMS; ++i) {
            const uint32_t idx = i * BLOCK_THREADS + lane;
            const float    v   = smem_probs[idx];
            smem_probs[idx]    = (v > low) ? v * normalizer : 0.0f;
        }
        __syncthreads();
    }

    curandStatePhilox4_32_10_t state;
    const uint64_t             philox_seed   = seed_in == nullptr ? seed_val : seed_in[row];
    const uint64_t             philox_offset = offset_in == nullptr ? offset_val : offset_in[row];
    curand_init(philox_seed,
                seed_in == nullptr && offset_in == nullptr ? static_cast<uint64_t>(row) : 0ull,
                philox_offset,
                &state);
    sample_storage.sampled_id    = WIDTH;
    sample_storage.last_valid_id = -1;
    __syncthreads();
    const float            u = curand_uniform(&state);
    vec_t<float, VEC_SIZE> probs_vec;
    probs_vec.fill(0.0f);
    probs_vec.cast_load(smem_probs + lane * VEC_SIZE);
    float aggregate = 0.0f;
    flashinfer::sampling::
        DeviceSamplingFromProb<VEC_SIZE, BLOCK_THREADS, SCAN_ALGO, REDUCE_ALGO, /*DETERMINISTIC=*/true>(
            0, WIDTH, [](float x) { return x > 0; }, u, probs_vec, aggregate, &sample_storage);
    __syncthreads();
    if (lane == 0) {
        int  sampled_id = sample_storage.sampled_id;
        bool valid      = true;
        if (sampled_id == static_cast<int>(WIDTH)) {
            valid      = sample_storage.last_valid_id != -1;
            sampled_id = valid ? sample_storage.last_valid_id : 0;
        }
        token_out[row] = sampled_id;
        if (success_out != nullptr) {
            success_out[row] = valid;
        }
    }
    __syncthreads();

#pragma unroll
    for (uint32_t i = 0; i < ITEMS; ++i) {
        q_row[i * BLOCK_THREADS + lane] = smem_probs[i * BLOCK_THREADS + lane];
    }
}

}  // namespace sampling
}  // namespace flashinfer

namespace rtp_llm {
namespace {

void check_renorm_inputs(const torch::Tensor& probs, const torch::Tensor& renorm_probs) {
    TORCH_CHECK(probs.is_cuda(), "probs must be a CUDA tensor");
    TORCH_CHECK(renorm_probs.is_cuda(), "renorm_probs must be a CUDA tensor");
    TORCH_CHECK(probs.dim() == 2, "probs must be a 2D tensor");
    TORCH_CHECK(renorm_probs.dim() == 2, "renorm_probs must be a 2D tensor");
    TORCH_CHECK(probs.sizes() == renorm_probs.sizes(), "renorm_probs shape must match probs shape");
    TORCH_CHECK(probs.scalar_type() == renorm_probs.scalar_type(), "renorm_probs dtype must match probs dtype");
    TORCH_CHECK(probs.device() == renorm_probs.device(), "renorm_probs device must match probs device");
    TORCH_CHECK(probs.is_contiguous(), "probs must be contiguous");
    TORCH_CHECK(renorm_probs.is_contiguous(), "renorm_probs must be contiguous");
}

void check_sampling_inputs(const torch::Tensor& probs,
                           const torch::Tensor& output,
                           const torch::Tensor& valid,
                           bool                 allow_row_stride = false) {
    TORCH_CHECK(probs.is_cuda(), "probs must be a CUDA tensor");
    TORCH_CHECK(output.is_cuda(), "output must be a CUDA tensor");
    TORCH_CHECK(valid.is_cuda(), "valid must be a CUDA tensor");
    TORCH_CHECK(probs.dim() == 2, "probs must be a 2D tensor");
    TORCH_CHECK(output.dim() == 1, "output must be a 1D tensor");
    TORCH_CHECK(valid.dim() == 1, "valid must be a 1D tensor");
    TORCH_CHECK(output.size(0) == valid.size(0), "output and valid must have the same batch size");
    TORCH_CHECK(output.size(0) == probs.size(0), "output batch size must match probs batch size");
    TORCH_CHECK(probs.scalar_type() == at::kFloat, "sampling from probs currently expects float32 probs");
    TORCH_CHECK(output.scalar_type() == at::kInt, "sampling output currently expects int32 dtype");
    TORCH_CHECK(valid.scalar_type() == at::kBool, "valid must be bool dtype");
    TORCH_CHECK(probs.device() == output.device(), "output device must match probs device");
    TORCH_CHECK(probs.device() == valid.device(), "valid device must match probs device");
    if (allow_row_stride) {
        TORCH_CHECK(probs.stride(1) == 1 && probs.stride(0) >= probs.size(1), "probs must be row-major");
        TORCH_CHECK(probs.stride(0) <= std::numeric_limits<uint32_t>::max(), "probs row stride exceeds uint32 range");
    } else {
        TORCH_CHECK(probs.is_contiguous(), "probs must be contiguous");
    }
    TORCH_CHECK(output.is_contiguous(), "output must be contiguous");
    TORCH_CHECK(valid.is_contiguous(), "valid must be contiguous");
}

torch::Tensor prepare_optional_param(const std::optional<torch::Tensor>& maybe_param,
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

    // Return the input tensor directly when it already matches; callers must clone before any in-place mutation.
    if (param.device() == device && param.scalar_type() == dtype && param.is_contiguous()) {
        return param;
    }
    return param.to(torch::TensorOptions().device(device).dtype(dtype), /*non_blocking=*/true).contiguous();
}

torch::Tensor
prepare_optional_index(const std::optional<torch::Tensor>& maybe_indices, int64_t batch_size, c10::Device device) {
    if (!maybe_indices.has_value()) {
        return torch::Tensor();
    }

    const auto& indices = maybe_indices.value();
    TORCH_CHECK(indices.dim() == 1, "indices must be a 1D tensor with shape [batch_size]");
    TORCH_CHECK(indices.numel() == batch_size,
                "indices length must match batch_size, got ",
                indices.numel(),
                " vs ",
                batch_size);
    TORCH_CHECK(indices.scalar_type() == at::kInt, "indices currently expects int32 dtype");
    if (indices.device() == device && indices.is_contiguous()) {
        return indices;
    }
    return indices.to(torch::TensorOptions().device(device).dtype(at::kInt), /*non_blocking=*/true).contiguous();
}

cudaStream_t resolve_stream(int64_t cuda_stream) {
    if (cuda_stream == 0) {
        return at::cuda::getCurrentCUDAStream().stream();
    }
    return reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(cuda_stream));
}

template<bool IsDeterministic, typename DType>
size_t air_top_p_workspace_size(uint32_t batch_size, uint32_t vocab_size) {
    namespace air = flashinfer::sampling::air_top_p;
    auto align256 = [](size_t x) { return ((x + 255) / 256) * 256; };

    using HistT        = air::HisT<IsDeterministic, DType>;
    const auto buf_len = static_cast<size_t>(air::calcBufLen<DType>(static_cast<air::IdxT>(vocab_size)));

    const size_t counters_size = align256(sizeof(air::Counter<DType>) * batch_size);
    const size_t hist_size     = align256(sizeof(HistT) * air::NUM_BUCKETS * batch_size);
    const size_t count_size    = align256(sizeof(air::IdxT) * air::NUM_BUCKETS * batch_size);
    const size_t buf_size      = align256(sizeof(DType) * buf_len * batch_size);
    return counters_size + hist_size + count_size + 2 * buf_size;
}

void check_cuda_status(cudaError_t status, const char* kernel_name) {
    TORCH_CHECK(status == cudaSuccess, kernel_name, " failed with error code ", cudaGetErrorString(status));
    status = cudaGetLastError();
    TORCH_CHECK(status == cudaSuccess, kernel_name, " launch failed with error code ", cudaGetErrorString(status));
}

}  // namespace

std::tuple<uint64_t, uint64_t> get_seed_and_offset(int increment_size, std::optional<at::Generator> generator) {
    auto gen =
        at::get_generator_or_default<at::CUDAGeneratorImpl>(generator, at::cuda::detail::getDefaultCUDAGenerator());
    std::lock_guard<std::mutex> lock(gen->mutex_);
    at::PhiloxCudaState         rng_engine_inputs = gen->philox_cuda_state(increment_size);
    return {rng_engine_inputs.seed_.val, rng_engine_inputs.offset_.val};
}

void get_sampling_seed_offsets(const std::vector<at::Generator>& generators,
                               int64_t                           batch_size,
                               int                               increment_size,
                               int64_t*                          seeds,
                               int64_t*                          offsets) {
    TORCH_CHECK(batch_size >= 0 && static_cast<uint64_t>(batch_size) <= generators.size(),
                "sampling generators must contain every batch row");
    TORCH_CHECK(increment_size >= 0, "sampling RNG increment must be nonnegative");
    if (batch_size == 0) {
        return;
    }
    TORCH_CHECK(seeds != nullptr && offsets != nullptr, "sampling seed/offset outputs must be nonnull");
    at::cuda::assertNotCapturing("Cannot materialize sampling seed/offset host arrays during CUDA graph capture");
    const auto& default_generator = at::cuda::detail::getDefaultCUDAGenerator();
    const auto  row_increment     = ((static_cast<uint64_t>(increment_size) + 3) / 4) * 4;
    auto        generator_for_row = [&](int64_t row) {
        return at::check_generator<at::CUDAGeneratorImpl>(generators[row].defined() ? generators[row] :
                                                                                      default_generator);
    };
    for (int64_t begin = 0; begin < batch_size;) {
        auto*   generator = generator_for_row(begin);
        int64_t end       = begin + 1;
        while (end < batch_size && generator_for_row(end) == generator) {
            ++end;
        }
        const auto count = static_cast<uint64_t>(end - begin);
        TORCH_CHECK(row_increment == 0 || count <= std::numeric_limits<uint64_t>::max() / row_increment,
                    "sampling RNG increment overflow");
        std::lock_guard<std::mutex> lock(generator->mutex_);
        const auto                  state = generator->philox_cuda_state(row_increment * count);
        for (int64_t row = begin; row < end; ++row) {
            seeds[row]   = static_cast<int64_t>(state.seed_.val);
            offsets[row] = static_cast<int64_t>(state.offset_.val + (row - begin) * row_increment);
        }
        begin = end;
    }
}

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
                                  int64_t                      cuda_stream) {
    TORCH_CHECK(scaled_logits.is_cuda() && scaled_logits.scalar_type() == torch::kFloat32 && scaled_logits.dim() == 2
                    && scaled_logits.is_contiguous(),
                "fused softmax/top-p sampling expects contiguous CUDA FP32 [rows, K] scaled logits");
    const auto width = scaled_logits.size(1);
    TORCH_CHECK(width == 512 || width == 1024 || width == 4096,
                "fused softmax/top-p sampling requires K in {512, 1024, 4096}, got ",
                width);
    const auto rows = scaled_logits.size(0);
    TORCH_CHECK(q_out.is_cuda() && q_out.scalar_type() == torch::kFloat32 && q_out.sizes() == scaled_logits.sizes()
                    && q_out.is_contiguous() && q_out.device() == scaled_logits.device(),
                "q_out must be a contiguous FP32 tensor matching the scaled logits shape");
    TORCH_CHECK(token_out.is_cuda() && token_out.scalar_type() == torch::kInt32 && token_out.dim() == 1
                    && token_out.numel() == rows && token_out.is_contiguous()
                    && token_out.device() == scaled_logits.device(),
                "token_out must be a contiguous CUDA int32 tensor with one entry per row");

    at::cuda::CUDAGuard device_guard(scaled_logits.device());
    auto                stream = resolve_stream(cuda_stream);

    auto seed   = prepare_optional_param(maybe_seed_arr, rows, scaled_logits.device(), at::kLong, "seed");
    auto offset = prepare_optional_param(maybe_offset_arr, rows, scaled_logits.device(), at::kLong, "offset");
    auto top_p  = prepare_optional_param(maybe_top_p_arr, rows, scaled_logits.device(), at::kFloat, "top_p");
    auto scale  = prepare_optional_param(maybe_logit_scale, rows, scaled_logits.device(), at::kFloat, "logit_scale");
    TORCH_CHECK(!maybe_success_out.has_value()
                    || (maybe_success_out->is_cuda() && maybe_success_out->scalar_type() == at::kBool
                        && maybe_success_out->dim() == 1 && maybe_success_out->numel() == rows
                        && maybe_success_out->is_contiguous() && maybe_success_out->device() == scaled_logits.device()),
                "success_out must be a contiguous CUDA bool tensor with one entry per row");

    const float*    logits_ptr  = scaled_logits.data_ptr<float>();
    float*          q_ptr       = q_out.data_ptr<float>();
    int32_t*        token_ptr   = token_out.data_ptr<int32_t>();
    bool*           success_ptr = maybe_success_out.has_value() ? maybe_success_out->data_ptr<bool>() : nullptr;
    const float*    top_p_ptr   = top_p.defined() ? top_p.data_ptr<float>() : nullptr;
    float           top_p_v     = static_cast<float>(top_p_val);
    const float*    scale_ptr   = scale.defined() ? scale.data_ptr<float>() : nullptr;
    float           scale_v     = static_cast<float>(logit_scale_val);
    const uint64_t* seed_ptr = seed.defined() ? reinterpret_cast<const uint64_t*>(seed.data_ptr<int64_t>()) : nullptr;
    const uint64_t* offset_ptr =
        offset.defined() ? reinterpret_cast<const uint64_t*>(offset.data_ptr<int64_t>()) : nullptr;

    void* kernel;
    switch (width) {
        case 512:
            kernel = reinterpret_cast<void*>(flashinfer::sampling::FusedSoftmaxTopPSamplingKernel<128, 512>);
            break;
        case 1024:
            kernel = reinterpret_cast<void*>(flashinfer::sampling::FusedSoftmaxTopPSamplingKernel<256, 1024>);
            break;
        default:
            kernel = reinterpret_cast<void*>(flashinfer::sampling::FusedSoftmaxTopPSamplingKernel<1024, 4096>);
            break;
    }
    void*             args[] = {&logits_ptr,
                                &q_ptr,
                                &token_ptr,
                                &success_ptr,
                                &top_p_ptr,
                                &top_p_v,
                                &scale_ptr,
                                &scale_v,
                                &seed_ptr,
                                &seed_val,
                                &offset_ptr,
                                &offset_val};
    const cudaError_t status = cudaLaunchKernel(
        kernel, dim3(static_cast<uint32_t>(rows)), dim3(static_cast<uint32_t>(width / 4)), args, 0, stream);
    TORCH_CHECK(status == cudaSuccess, "fused softmax/top-p sampling launch failed: ", cudaGetErrorString(status));
}

void sampling_from_probs(torch::Tensor                probs,
                         torch::Tensor                output,
                         torch::Tensor                valid,
                         std::optional<torch::Tensor> maybe_indices,
                         bool                         deterministic,
                         std::optional<torch::Tensor> maybe_seed_arr,
                         uint64_t                     seed_val,
                         std::optional<torch::Tensor> maybe_offset_arr,
                         uint64_t                     offset_val,
                         int64_t                      cuda_stream) {
    check_sampling_inputs(probs, output, valid, /*allow_row_stride=*/true);

    at::cuda::CUDAGuard device_guard(probs.device());
    const auto          batch_size = static_cast<uint32_t>(output.size(0));
    const auto          vocab_size = static_cast<uint32_t>(probs.size(1));
    auto                indices    = prepare_optional_index(maybe_indices, batch_size, probs.device());
    auto                seed = prepare_optional_param(maybe_seed_arr, batch_size, probs.device(), at::kLong, "seed");
    auto offset = prepare_optional_param(maybe_offset_arr, batch_size, probs.device(), at::kLong, "offset");
    auto stream = resolve_stream(cuda_stream);

    cudaError_t status = flashinfer::sampling::SamplingFromProb<float, int32_t>(
        static_cast<float*>(probs.data_ptr()),
        static_cast<int32_t*>(output.data_ptr()),
        static_cast<bool*>(valid.data_ptr()),
        indices.defined() ? static_cast<int32_t*>(indices.data_ptr()) : nullptr,
        batch_size,
        vocab_size,
        static_cast<uint32_t>(probs.stride(0)),
        deterministic,
        seed.defined() ? reinterpret_cast<uint64_t*>(seed.data_ptr<int64_t>()) : nullptr,
        seed_val,
        offset.defined() ? reinterpret_cast<uint64_t*>(offset.data_ptr<int64_t>()) : nullptr,
        offset_val,
        stream);
    check_cuda_status(status, "SamplingFromProb");
}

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
                               int64_t                      cuda_stream) {
    check_sampling_inputs(probs, output, valid);

    at::cuda::CUDAGuard device_guard(probs.device());
    const auto          batch_size = static_cast<uint32_t>(output.size(0));
    const auto          vocab_size = static_cast<uint32_t>(probs.size(1));
    auto                indices    = prepare_optional_index(maybe_indices, batch_size, probs.device());
    auto top_p  = prepare_optional_param(maybe_top_p_arr, batch_size, probs.device(), at::kFloat, "top_p");
    auto seed   = prepare_optional_param(maybe_seed_arr, batch_size, probs.device(), at::kLong, "seed");
    auto offset = prepare_optional_param(maybe_offset_arr, batch_size, probs.device(), at::kLong, "offset");
    auto stream = resolve_stream(cuda_stream);

    cudaError_t status = flashinfer::sampling::TopPSamplingFromProb<float, int32_t>(
        static_cast<float*>(probs.data_ptr()),
        static_cast<int32_t*>(output.data_ptr()),
        static_cast<bool*>(valid.data_ptr()),
        indices.defined() ? static_cast<int32_t*>(indices.data_ptr()) : nullptr,
        top_p.defined() ? static_cast<float*>(top_p.data_ptr()) : nullptr,
        batch_size,
        static_cast<float>(top_p_val),
        vocab_size,
        deterministic,
        seed.defined() ? reinterpret_cast<uint64_t*>(seed.data_ptr<int64_t>()) : nullptr,
        seed_val,
        offset.defined() ? reinterpret_cast<uint64_t*>(offset.data_ptr<int64_t>()) : nullptr,
        offset_val,
        stream);
    check_cuda_status(status, "TopPSamplingFromProb");
}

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
                               int64_t                      cuda_stream) {
    check_sampling_inputs(probs, output, valid);

    at::cuda::CUDAGuard device_guard(probs.device());
    const auto          batch_size = static_cast<uint32_t>(output.size(0));
    const auto          vocab_size = static_cast<uint32_t>(probs.size(1));
    auto                indices    = prepare_optional_index(maybe_indices, batch_size, probs.device());
    auto                top_k = prepare_optional_param(maybe_top_k_arr, batch_size, probs.device(), at::kInt, "top_k");
    auto                seed  = prepare_optional_param(maybe_seed_arr, batch_size, probs.device(), at::kLong, "seed");
    auto       offset = prepare_optional_param(maybe_offset_arr, batch_size, probs.device(), at::kLong, "offset");
    auto       stream = resolve_stream(cuda_stream);
    const auto top_k_limit =
        static_cast<uint32_t>(top_k_val <= 0 ? vocab_size : std::min<int64_t>(top_k_val, vocab_size));

    cudaError_t status = flashinfer::sampling::TopKSamplingFromProb<float, int32_t>(
        static_cast<float*>(probs.data_ptr()),
        static_cast<int32_t*>(output.data_ptr()),
        static_cast<bool*>(valid.data_ptr()),
        indices.defined() ? static_cast<int32_t*>(indices.data_ptr()) : nullptr,
        top_k.defined() ? static_cast<int32_t*>(top_k.data_ptr()) : nullptr,
        batch_size,
        top_k_limit,
        vocab_size,
        deterministic,
        seed.defined() ? reinterpret_cast<uint64_t*>(seed.data_ptr<int64_t>()) : nullptr,
        seed_val,
        offset.defined() ? reinterpret_cast<uint64_t*>(offset.data_ptr<int64_t>()) : nullptr,
        offset_val,
        stream);
    check_cuda_status(status, "TopKSamplingFromProb");
}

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
                                     int64_t                      cuda_stream) {
    check_sampling_inputs(probs, output, valid);

    at::cuda::CUDAGuard device_guard(probs.device());
    const auto          batch_size = static_cast<uint32_t>(output.size(0));
    const auto          vocab_size = static_cast<uint32_t>(probs.size(1));
    auto                indices    = prepare_optional_index(maybe_indices, batch_size, probs.device());
    auto                top_k = prepare_optional_param(maybe_top_k_arr, batch_size, probs.device(), at::kInt, "top_k");
    auto       top_p  = prepare_optional_param(maybe_top_p_arr, batch_size, probs.device(), at::kFloat, "top_p");
    auto       seed   = prepare_optional_param(maybe_seed_arr, batch_size, probs.device(), at::kLong, "seed");
    auto       offset = prepare_optional_param(maybe_offset_arr, batch_size, probs.device(), at::kLong, "offset");
    auto       stream = resolve_stream(cuda_stream);
    const auto top_k_limit =
        static_cast<int32_t>(top_k_val <= 0 ? vocab_size : std::min<int64_t>(top_k_val, vocab_size));

    cudaError_t status = flashinfer::sampling::TopKTopPSamplingFromProb<float, int32_t>(
        static_cast<float*>(probs.data_ptr()),
        top_k.defined() ? static_cast<int32_t*>(top_k.data_ptr()) : nullptr,
        top_p.defined() ? static_cast<float*>(top_p.data_ptr()) : nullptr,
        static_cast<int32_t*>(output.data_ptr()),
        static_cast<bool*>(valid.data_ptr()),
        indices.defined() ? static_cast<int32_t*>(indices.data_ptr()) : nullptr,
        batch_size,
        top_k_limit,
        static_cast<float>(top_p_val),
        vocab_size,
        deterministic,
        seed.defined() ? reinterpret_cast<uint64_t*>(seed.data_ptr<int64_t>()) : nullptr,
        seed_val,
        offset.defined() ? reinterpret_cast<uint64_t*>(offset.data_ptr<int64_t>()) : nullptr,
        offset_val,
        stream);
    check_cuda_status(status, "TopKTopPSamplingFromProb");
}

namespace {

// Zero-atomic-contention 1-CTA-per-row Top-P renormalization kernel for PPU/M890P.
// AirTopPRenormRadixKernel suffers severe shared-memory atomicAdd contention on
// M890P because ~99.5% of vocabulary probabilities (< 1e-5) collide in a few
// exponent radix buckets (2.4-4.2 ms for [384, 129280]).
// Because sum(probs) == 1, mathematically at most 4096 tokens can have p > 1/4096.
// Pass 1 collects only p > 1/4096 into 16 KB shared memory using float4 loads;
// if sum(p > 1/4096) >= top_p (99.9%+ of LLM rows), exact ternary pivot search
// finishes inside shared memory (< 3 us, zero HBM reads); otherwise it falls back
// in-kernel to exact vectorized HBM ternary search. Pass 2 writes renormed probs
// with float4 stores. Zero workspace allocation, zero global atomics.
struct FastTopPMinOp {
    __device__ __forceinline__ float operator()(float a, float b) const {
        return fminf(a, b);
    }
};
struct FastTopPMaxOp {
    __device__ __forceinline__ float operator()(float a, float b) const {
        return fmaxf(a, b);
    }
};

template<uint32_t BLOCK_THREADS>
__global__ void FastTopPRenormProbKernel(const float* __restrict__ probs,
                                         float* __restrict__ renormed_prob,
                                         const float* __restrict__ top_p_arr,
                                         float    top_p_val,
                                         uint32_t d) {
    constexpr uint32_t kMaxSmemCand = 8192;
    constexpr float    kCutoff      = 1.220703125e-4f;  // 1 / 8192

    const uint32_t row_idx = blockIdx.x;
    const uint32_t tx      = threadIdx.x;
    const uint32_t lane    = tx & 31u;
    const float    p       = top_p_arr == nullptr ? top_p_val : top_p_arr[row_idx];
    const float*   row_in  = probs + static_cast<int64_t>(row_idx) * d;
    float*         row_out = renormed_prob + static_cast<int64_t>(row_idx) * d;

    using BlockReduce       = cub::BlockReduce<float, BLOCK_THREADS>;
    using BlockReduceDouble = cub::BlockReduce<double, BLOCK_THREADS>;

    __shared__ union {
        typename BlockReduce::TempStorage       f;
        typename BlockReduceDouble::TempStorage d;
    } reduce_smem;
    __shared__ float    s_vals[kMaxSmemCand];
    __shared__ uint32_t s_cnt;
    __shared__ float    s_bcast[10];
    __shared__ double   s_dbcast[2];

    const bool aligned_vec4 = (reinterpret_cast<uintptr_t>(row_in) % 16 == 0)
                              && (reinterpret_cast<uintptr_t>(row_out) % 16 == 0) && ((d & 3u) == 0);
    const uint32_t d4 = d >> 2;

    if (p <= 0.0f) {
        // Degenerate top_p <= 0 collapses to argmax one-hot (smallest index on tie).
        float    t_max = -INFINITY;
        uint32_t t_idx = d;
        for (uint32_t i = tx; i < d; i += BLOCK_THREADS) {
            const float v = row_in[i];
            if (v > t_max || (v == t_max && i < t_idx)) {
                t_max = v;
                t_idx = i;
            }
        }
        const float row_max = BlockReduce(reduce_smem.f).Reduce(t_max, FastTopPMaxOp{});
        if (tx == 0) {
            s_bcast[0] = row_max;
            s_cnt      = d;
        }
        __syncthreads();
        const float best_val = s_bcast[0];
        if (t_max == best_val && t_idx < d) {
            atomicMin(&s_cnt, t_idx);
        }
        __syncthreads();
        const uint32_t best_idx = (s_cnt < d) ? s_cnt : 0u;
        for (uint32_t i = tx; i < d; i += BLOCK_THREADS) {
            row_out[i] = (i == best_idx) ? 1.0f : 0.0f;
        }
        return;
    }

    if (p == 1.0f) {
        if (row_out != row_in) {
            if (aligned_vec4) {
                const float4* in4  = reinterpret_cast<const float4*>(row_in);
                float4*       out4 = reinterpret_cast<float4*>(row_out);
                for (uint32_t i = tx; i < d4; i += BLOCK_THREADS) {
                    out4[i] = in4[i];
                }
            } else {
                for (uint32_t i = tx; i < d; i += BLOCK_THREADS) {
                    row_out[i] = row_in[i];
                }
            }
        }
        return;
    }

    if (p > 1.0f) {
        float thread_sum = 0.0f;
        if (aligned_vec4) {
            const float4* in4 = reinterpret_cast<const float4*>(row_in);
            for (uint32_t i = tx; i < d4; i += BLOCK_THREADS) {
                float4 v = in4[i];
                thread_sum += v.x + v.y + v.z + v.w;
            }
        } else {
            for (uint32_t i = tx; i < d; i += BLOCK_THREADS) {
                thread_sum += row_in[i];
            }
        }
        float row_sum = BlockReduce(reduce_smem.f).Sum(thread_sum);
        if (tx == 0) {
            s_bcast[0] = (row_sum <= 1e-8f) ? 1.0f : (1.0f / row_sum);
        }
        __syncthreads();
        const float normalizer = s_bcast[0];
        if (aligned_vec4) {
            const float4* in4  = reinterpret_cast<const float4*>(row_in);
            float4*       out4 = reinterpret_cast<float4*>(row_out);
            for (uint32_t i = tx; i < d4; i += BLOCK_THREADS) {
                float4 v = in4[i];
                v.x *= normalizer;
                v.y *= normalizer;
                v.z *= normalizer;
                v.w *= normalizer;
                out4[i] = v;
            }
        } else {
            for (uint32_t i = tx; i < d; i += BLOCK_THREADS) {
                row_out[i] = row_in[i] * normalizer;
            }
        }
        return;
    }

    if (tx == 0) {
        s_cnt = 0;
    }
    __syncthreads();

    // Also track 8 power-of-2 octave sums below kCutoff (2^-14 .. 2^-21) in registers
    // during Pass 1 so rare flat/high-entropy rows immediately narrow to 1 octave!
    constexpr float kOct[8] = {
        6.103515625e-5f,  // 2^-14
        3.0517578125e-5f, // 2^-15
        1.52587890625e-5f,// 2^-16
        7.62939453125e-6f,// 2^-17
        3.814697265625e-6f,// 2^-18
        1.9073486328125e-6f,// 2^-19
        9.5367431640625e-7f,// 2^-20
        4.76837158203125e-7f// 2^-21
    };
    float t_oct[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    auto push_warp_cand = [&](float v, bool keep) {
        uint32_t mask = __ballot_sync(0xffffffffu, keep);
        if (mask == 0u) return;
        uint32_t base = 0u;
        if (lane == 0u) {
            base = atomicAdd(&s_cnt, static_cast<uint32_t>(__popc(mask)));
        }
        base = __shfl_sync(0xffffffffu, base, 0);
        if (keep) {
            uint32_t pos = base + static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
            if (pos < kMaxSmemCand) {
                s_vals[pos] = v;
            }
        }
    };

    float thread_max    = 0.0f;
    float thread_sum_gt = 0.0f;
    if (aligned_vec4) {
        const float4* in4 = reinterpret_cast<const float4*>(row_in);
        const uint32_t full_iters = d4 / BLOCK_THREADS;
        for (uint32_t it = 0; it < full_iters; ++it) {
            float4 v = in4[it * BLOCK_THREADS + tx];
            thread_max = fmaxf(thread_max, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
            float a[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float x = a[j];
                const bool gt = (x > kCutoff);
                if (gt) {
                    thread_sum_gt += x;
                } else if (x > kOct[7]) {
#pragma unroll
                    for (int o = 0; o < 8; ++o) {
                        if (x > kOct[o]) t_oct[o] += x;
                    }
                }
                push_warp_cand(x, gt);
            }
        }
        const uint32_t rem_idx = full_iters * BLOCK_THREADS + tx;
        float4 v = (rem_idx < d4) ? in4[rem_idx] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        thread_max = fmaxf(thread_max, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
        float a[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float x = a[j];
            const bool gt = (rem_idx < d4) && (x > kCutoff);
            if (gt) {
                thread_sum_gt += x;
            } else if (rem_idx < d4 && x > kOct[7]) {
#pragma unroll
                for (int o = 0; o < 8; ++o) {
                    if (x > kOct[o]) t_oct[o] += x;
                }
            }
            push_warp_cand(x, gt);
        }
    } else {
        for (uint32_t i = tx; i < d; i += BLOCK_THREADS) {
            float x    = row_in[i];
            thread_max = fmaxf(thread_max, x);
            if (x > kCutoff) {
                thread_sum_gt += x;
                uint32_t pos = atomicAdd(&s_cnt, 1u);
                if (pos < kMaxSmemCand) s_vals[pos] = x;
            } else if (x > kOct[7]) {
#pragma unroll
                for (int o = 0; o < 8; ++o) {
                    if (x > kOct[o]) t_oct[o] += x;
                }
            }
        }
    }
    __syncthreads();

    float max_val = BlockReduce(reduce_smem.f).Reduce(thread_max, FastTopPMaxOp{});
    __syncthreads();
    float sum_gt = BlockReduce(reduce_smem.f).Sum(thread_sum_gt);
    if (tx == 0) {
        s_bcast[0] = max_val;
        s_bcast[1] = sum_gt;
    }
    __syncthreads();
    max_val              = s_bcast[0];
    sum_gt               = s_bcast[1];
    const uint32_t cnt          = s_cnt;
    const bool     above_cutoff = (sum_gt >= p);
    const bool     use_smem     = (cnt > 0 && cnt <= kMaxSmemCand && above_cutoff);

    float low     = above_cutoff ? kCutoff : 0.0f;
    float high    = max_val;
    float sum_low = above_cutoff ? sum_gt : 1.0f;

    if (!use_smem && !above_cutoff) {
        // Reduce octave sums (each t_oct[o] holds mass in (kOct[o], kCutoff]) -> total > kOct[o] is sum_gt + oct[o]
        float oct_sum[8];
#pragma unroll
        for (int o = 0; o < 8; ++o) {
            __syncthreads();
            float s = BlockReduce(reduce_smem.f).Sum(t_oct[o]);
            if (tx == 0) s_bcast[o] = sum_gt + s;
        }
        __syncthreads();
        high = fminf(max_val, kCutoff);
        for (int o = 0; o < 8; ++o) {
            oct_sum[o] = s_bcast[o];
            if (oct_sum[o] >= p) {
                low     = kOct[o];
                sum_low = oct_sum[o];
                if (o > 0) high = fminf(high, kOct[o - 1]);
                break;
            }
            high = fminf(high, kOct[o]);
        }
    }

    float min_gt_low, max_le_high;
    int iter = 0;
    if (use_smem) {
        // Ultra-fast in-SMEM ternary search (0 HBM reads!).
        // Accumulate candidate sums in double so warp ballot compaction order
        // never introduces 1-ULP nondeterminism in sum_low or pivot decisions.
        do {
            const float pivot_0 = __fdiv_rn(__fadd_rn(high, __fmul_rn(2.0f, low)), 3.0f);
            const float pivot_1 = __fdiv_rn(__fadd_rn(__fmul_rn(2.0f, high), low), 3.0f);
            double      t_agg0 = 0.0, t_agg1 = 0.0;
            min_gt_low  = high;
            max_le_high = low;
            for (uint32_t i = tx; i < cnt; i += BLOCK_THREADS) {
                float v = s_vals[i];
                if (v > pivot_0) t_agg0 += static_cast<double>(v);
                if (v > pivot_1) t_agg1 += static_cast<double>(v);
                if (v > low) min_gt_low = fminf(min_gt_low, v);
                if (v <= high) max_le_high = fmaxf(max_le_high, v);
            }
            double agg0_d = BlockReduceDouble(reduce_smem.d).Sum(t_agg0);
            __syncthreads();
            double agg1_d = BlockReduceDouble(reduce_smem.d).Sum(t_agg1);
            __syncthreads();
            min_gt_low = BlockReduce(reduce_smem.f).Reduce(min_gt_low, FastTopPMinOp{});
            __syncthreads();
            max_le_high = BlockReduce(reduce_smem.f).Reduce(max_le_high, FastTopPMaxOp{});
            if (tx == 0) {
                s_dbcast[0] = agg0_d;
                s_dbcast[1] = agg1_d;
                s_bcast[2]  = min_gt_low;
                s_bcast[3]  = max_le_high;
            }
            __syncthreads();
            const float agg0 = static_cast<float>(s_dbcast[0]);
            const float agg1 = static_cast<float>(s_dbcast[1]);
            min_gt_low       = s_bcast[2];
            max_le_high      = s_bcast[3];
            if (agg1 >= p) {
                low     = pivot_1;
                sum_low = agg1;
            } else if (agg0 >= p) {
                low     = pivot_0;
                high    = fminf(pivot_1, max_le_high);
                sum_low = agg0;
            } else {
                high = fminf(pivot_0, max_le_high);
            }
            ++iter;
        } while (min_gt_low != max_le_high && iter < 64);
    } else {
        // 7-pivot (8-way!) HBM search: narrows 1 octave by 8x per pass (<= 4 passes instead of 20!)
        do {
            const float step = (high - low) * 0.125f;
            float piv[7];
#pragma unroll
            for (int k = 0; k < 7; ++k) {
                piv[k] = low + step * static_cast<float>(k + 1);
            }
            float t_agg[7] = {0, 0, 0, 0, 0, 0, 0};
            min_gt_low  = high;
            max_le_high = low;
            if (aligned_vec4) {
                const float4* in4 = reinterpret_cast<const float4*>(row_in);
                for (uint32_t i = tx; i < d4; i += BLOCK_THREADS) {
                    float4 v = in4[i];
                    float a[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float x = a[j];
                        if (x > low) min_gt_low = fminf(min_gt_low, x);
                        if (x <= high) max_le_high = fmaxf(max_le_high, x);
                        if (x > piv[0]) {
#pragma unroll
                            for (int k = 0; k < 7; ++k) {
                                if (x > piv[k]) t_agg[k] += x;
                            }
                        }
                    }
                }
            } else {
                for (uint32_t i = tx; i < d; i += BLOCK_THREADS) {
                    const float x = row_in[i];
                    if (x > low) min_gt_low = fminf(min_gt_low, x);
                    if (x <= high) max_le_high = fmaxf(max_le_high, x);
                    if (x > piv[0]) {
#pragma unroll
                        for (int k = 0; k < 7; ++k) {
                            if (x > piv[k]) t_agg[k] += x;
                        }
                    }
                }
            }
#pragma unroll
            for (int k = 0; k < 7; ++k) {
                __syncthreads();
                float s = BlockReduce(reduce_smem.f).Sum(t_agg[k]);
                if (tx == 0) s_bcast[k] = s;
            }
            __syncthreads();
            min_gt_low = BlockReduce(reduce_smem.f).Reduce(min_gt_low, FastTopPMinOp{});
            __syncthreads();
            max_le_high = BlockReduce(reduce_smem.f).Reduce(max_le_high, FastTopPMaxOp{});
            if (tx == 0) {
                s_bcast[7] = min_gt_low;
                s_bcast[8] = max_le_high;
            }
            __syncthreads();
            min_gt_low  = s_bcast[7];
            max_le_high = s_bcast[8];
            int best_k  = -1;
            for (int k = 6; k >= 0; --k) {
                if (s_bcast[k] >= p) {
                    best_k = k;
                    break;
                }
            }
            if (best_k >= 0) {
                low     = piv[best_k];
                sum_low = s_bcast[best_k];
                if (best_k < 6) {
                    high = fminf(piv[best_k + 1], max_le_high);
                }
            } else {
                high = fminf(piv[0], max_le_high);
            }
            ++iter;
        } while (min_gt_low != max_le_high && (high - low) > high * 1e-7f && iter < 24);
    }

    const float normalizer = 1.0f / fmaxf(sum_low, 1e-8f);
    if (aligned_vec4) {
        const float4* in4  = reinterpret_cast<const float4*>(row_in);
        float4*       out4 = reinterpret_cast<float4*>(row_out);
        for (uint32_t i = tx; i < d4; i += BLOCK_THREADS) {
            float4 v = in4[i];
            v.x      = (v.x > low) ? (v.x * normalizer) : 0.0f;
            v.y      = (v.y > low) ? (v.y * normalizer) : 0.0f;
            v.z      = (v.z > low) ? (v.z * normalizer) : 0.0f;
            v.w      = (v.w > low) ? (v.w * normalizer) : 0.0f;
            out4[i]  = v;
        }
    } else {
        for (uint32_t i = tx; i < d; i += BLOCK_THREADS) {
            float v    = row_in[i];
            row_out[i] = (v > low) ? (v * normalizer) : 0.0f;
        }
    }
}

bool fastTopPRenormEnabled() {
    static const bool enabled = []() {
        const char* env = std::getenv("DSV4_PPU_FAST_TOPP_RENORM");
#if defined(USE_PPU) && USE_PPU
        return !(env != nullptr && std::string(env) == "0");
#else
        return env != nullptr && std::string(env) == "1";
#endif
    }();
    return enabled;
}

}  // namespace

void top_p_renorm_probs(torch::Tensor                probs,
                        torch::Tensor                renorm_probs,
                        std::optional<torch::Tensor> maybe_top_p_arr,
                        double                       top_p_val,
                        int64_t                      cuda_stream) {
    check_renorm_inputs(probs, renorm_probs);
    TORCH_CHECK(probs.scalar_type() == at::kFloat, "top_p_renorm_probs currently expects float32 probs");

    at::cuda::CUDAGuard device_guard(probs.device());
    const auto          batch_size = static_cast<uint32_t>(probs.size(0));
    const auto          vocab_size = static_cast<uint32_t>(probs.size(1));
    auto   top_p     = prepare_optional_param(maybe_top_p_arr, batch_size, probs.device(), at::kFloat, "top_p");
    auto   stream    = resolve_stream(cuda_stream);
    float* top_p_ptr = top_p.defined() ? static_cast<float*>(top_p.data_ptr()) : nullptr;

    if (fastTopPRenormEnabled() && batch_size > 0 && vocab_size > 0 && vocab_size != 4096) {
        FastTopPRenormProbKernel<256><<<batch_size, 256, 0, stream>>>(static_cast<const float*>(probs.data_ptr()),
                                                                      static_cast<float*>(renorm_probs.data_ptr()),
                                                                      top_p_ptr,
                                                                      static_cast<float>(top_p_val),
                                                                      vocab_size);
        check_cuda_status(cudaGetLastError(), "FastTopPRenormProb");
        return;
    }

    cudaError_t status = cudaSuccess;
    if (vocab_size < flashinfer::sampling::air_top_p::NUM_BUCKETS || vocab_size == 4096) {
        status = flashinfer::sampling::TopPRenormProb<float>(static_cast<float*>(probs.data_ptr()),
                                                             static_cast<float*>(renorm_probs.data_ptr()),
                                                             top_p_ptr,
                                                             batch_size,
                                                             static_cast<float>(top_p_val),
                                                             vocab_size,
                                                             stream);
        check_cuda_status(status, "TopPRenormProb");
        return;
    }

    constexpr bool deterministic  = false;
    const auto     workspace_size = air_top_p_workspace_size<deterministic, float>(batch_size, vocab_size);
    auto           workspace = torch::empty({static_cast<int64_t>(workspace_size)}, probs.options().dtype(at::kByte));

    status = flashinfer::sampling::air_top_p::AirTopPRenormProb<deterministic, float>(
        static_cast<float*>(probs.data_ptr()),
        static_cast<float*>(renorm_probs.data_ptr()),
        top_p_ptr,
        batch_size,
        static_cast<float>(top_p_val),
        vocab_size,
        workspace.data_ptr(),
        stream);
    check_cuda_status(status, "AirTopPRenormProb");
}

void top_k_renorm_probs(torch::Tensor                probs,
                        torch::Tensor                renorm_probs,
                        std::optional<torch::Tensor> maybe_top_k_arr,
                        int64_t                      top_k_val,
                        int64_t                      cuda_stream) {
    check_renorm_inputs(probs, renorm_probs);
    TORCH_CHECK(probs.scalar_type() == at::kFloat || probs.scalar_type() == at::kHalf
                    || probs.scalar_type() == at::kBFloat16,
                "top_k_renorm_probs expects float32, float16, or bfloat16 probs");

    at::cuda::CUDAGuard device_guard(probs.device());
    const auto          batch_size = static_cast<uint32_t>(probs.size(0));
    const auto          vocab_size = static_cast<uint32_t>(probs.size(1));
    auto                top_k  = prepare_optional_param(maybe_top_k_arr, batch_size, probs.device(), at::kInt, "top_k");
    auto                stream = resolve_stream(cuda_stream);
    int*                top_k_ptr   = top_k.defined() ? static_cast<int*>(top_k.data_ptr()) : nullptr;
    const auto          top_k_limit = static_cast<uint32_t>(
        top_k_val <= 0 ? vocab_size : std::min<int64_t>(top_k_val, std::numeric_limits<uint32_t>::max()));

    auto  row_states     = torch::zeros({1024 * 1024}, probs.options().dtype(at::kByte));
    auto* row_states_ptr = reinterpret_cast<flashinfer::sampling::RadixRowState*>(row_states.data_ptr());

    cudaError_t status = cudaSuccess;
    switch (probs.scalar_type()) {
        case at::kFloat:
            status = flashinfer::sampling::RadixTopKRenormProbMultiCTA<float, int>(
                static_cast<float*>(probs.data_ptr()),
                static_cast<float*>(renorm_probs.data_ptr()),
                top_k_ptr,
                batch_size,
                top_k_limit,
                vocab_size,
                row_states_ptr,
                stream);
            break;
        case at::kHalf:
            status = flashinfer::sampling::RadixTopKRenormProbMultiCTA<half, int>(
                reinterpret_cast<half*>(probs.data_ptr()),
                reinterpret_cast<half*>(renorm_probs.data_ptr()),
                top_k_ptr,
                batch_size,
                top_k_limit,
                vocab_size,
                row_states_ptr,
                stream);
            break;
        case at::kBFloat16:
            status = flashinfer::sampling::RadixTopKRenormProbMultiCTA<nv_bfloat16, int>(
                reinterpret_cast<nv_bfloat16*>(probs.data_ptr()),
                reinterpret_cast<nv_bfloat16*>(renorm_probs.data_ptr()),
                top_k_ptr,
                batch_size,
                top_k_limit,
                vocab_size,
                row_states_ptr,
                stream);
            break;
        default:
            TORCH_CHECK(false, "unsupported dtype for top_k_renorm_probs");
    }
    check_cuda_status(status, "RadixTopKRenormProbMultiCTA");
}

}  // namespace rtp_llm
