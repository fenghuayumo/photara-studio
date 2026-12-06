#include "ops.hpp"

namespace photara_tensor::composite {
Tensor standard_deviation(const Tensor& input, std::span<const int> axes, bool keep, bool unbiased, size_t count) {
    return variance(input, axes, keep, unbiased, count).sqrt();
}
}
