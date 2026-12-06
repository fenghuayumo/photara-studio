#include "photara_tensor/tensor.hpp"

namespace photara_tensor {
Tensor Tensor::cdist(const Tensor& rhs, float p) const {
    if (ndim() != 2 || rhs.ndim() != 2 || size(1) != rhs.size(1) || p < 0)
        return {};
    auto other = rhs.device() == device() ? rhs : rhs.to(device());
    auto difference = (unsqueeze(1) - other.unsqueeze(0)).abs();
    if (p == 0)
        return difference.ne(0.f).to(DataType::Float32).sum(2);
    if (std::isinf(p))
        return difference.max(2);
    if (p == 1.f)
        return difference.sum(2);
    return difference.pow(p).sum(2).pow(1.f / p);
}
} // namespace photara_tensor
