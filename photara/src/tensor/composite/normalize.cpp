#include "photara_tensor/tensor.hpp"

namespace photara_tensor {
Tensor Tensor::normalize(int dim, float eps) const {
    std::vector<int> axes;
    if (dim != -1)
        axes.push_back(dim);
    return (*this - mean(axes, true)) / (std(axes, true, false) + eps);
}
} // namespace photara_tensor
