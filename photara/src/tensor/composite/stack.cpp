#include "photara_tensor/tensor.hpp"

namespace photara_tensor {
Tensor Tensor::stack(const std::vector<Tensor>& inputs, int axis) {
    std::vector<Tensor> expanded;
    for (auto& t : inputs)
        expanded.push_back(t.unsqueeze(axis));
    return cat(expanded, axis);
}
} // namespace photara_tensor
