#include "photara_tensor/tensor.hpp"

namespace photara_tensor {
float Tensor::norm(float p) const {
    return is_valid() ? norm(p, std::span<const int>{}, false).item() : 0.f;
}
Tensor Tensor::norm(float p, std::span<const int> axes, bool keep) const {
    if (p == 0)
        return ne(0.f).to(DataType::Float32).sum(axes, keep);
    if (std::isinf(p))
        return p > 0 ? abs().max(axes, keep) : abs().min(axes, keep);
    if (p == 2)
        return square().sum(axes, keep).sqrt();
    if (p == 1)
        return abs().sum(axes, keep);
    return abs().pow(p).sum(axes, keep).pow(1.f / p);
}
} // namespace photara_tensor
