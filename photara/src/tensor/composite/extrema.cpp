#include "photara_tensor/tensor.hpp"

namespace photara_tensor {
namespace {
std::pair<Tensor, Tensor> extrema(const Tensor& tensor, int dim, bool keep, bool maximum) {
    if (!tensor.is_valid() || tensor.numel() == 0)
        return {};
    if (dim < 0)
        dim += static_cast<int>(tensor.ndim());
    if (dim < 0 || size_t(dim) >= tensor.ndim())
        return {};
    const std::span<const int> axis(&dim, 1);
    auto indices = maximum ? tensor.argmax(axis, keep) : tensor.argmin(axis, keep);
    return {maximum ? tensor.max(dim, keep) : tensor.min(dim, keep), indices.to(DataType::Int64)};
}
} // namespace
std::pair<Tensor, Tensor> Tensor::min_with_indices(int axis, bool keep) const {
    return extrema(*this, axis, keep, false);
}
std::pair<Tensor, Tensor> Tensor::max_with_indices(int axis, bool keep) const {
    return extrema(*this, axis, keep, true);
}
} // namespace photara_tensor
