#include "rtp_llm/models_py/bindings/cuda/kernels/sampling/softmax_host.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/sampling/split_softmax.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/sampling/host_utils.h"

#include <cstdlib>
#include <string>

namespace rtp_llm {
namespace {
bool canUseSplitSoftmax(const torch::Tensor& logits) {
    return logits.is_contiguous() && logits.scalar_type() == torch::kFloat32 && logits.dim() == 2 && logits.size(0) > 0
           && logits.size(0) <= 32 && logits.size(1) == 248320 && sampler::isSm120();
}

bool ppuInplaceSoftmaxEnabled() {
    static const bool enabled = []() {
        const char* env = std::getenv("DSV4_PPU_INPLACE_SOFTMAX");
#if defined(USE_PPU) && USE_PPU
        return !(env != nullptr && std::string(env) == "0");
#else
        return env != nullptr && std::string(env) == "1";
#endif
    }();
    return enabled;
}
}  // namespace

torch::Tensor samplerSoftmaxInplace(const torch::Tensor& logits) {
    if (canUseSplitSoftmax(logits)) {
        splitSoftmaxInplace(logits);
        return logits;
    }
    if (ppuInplaceSoftmaxEnabled() && logits.is_cuda() && logits.is_contiguous()
        && logits.scalar_type() == torch::kFloat32 && logits.dim() == 2 && logits.numel() > 0) {
        auto mutable_logits = logits;
        at::_softmax_out(mutable_logits, logits, -1, false);
        return mutable_logits;
    }
    auto probs = torch::softmax(logits, -1);
    logits.copy_(probs, true);
    return probs;
}

}  // namespace rtp_llm
