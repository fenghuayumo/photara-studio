#include "photara_tensor/tensor.hpp"

namespace photara_tensor {
Tensor Tensor::logit(float eps) const {
    auto p = clamp(eps, 1.f - eps);
    return (p / (p.neg() + 1.f)).log();
}
} // namespace photara_tensor
