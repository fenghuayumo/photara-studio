#include "ops.hpp"

namespace photara_tensor::composite {

Tensor variance(const Tensor& input, std::span<const int> axes, bool keep, bool unbiased, size_t count) {
    auto centered = input - input.mean(axes, true);
    return centered.square().sum(axes, keep).div(float(count) - int(unbiased));
}

}
