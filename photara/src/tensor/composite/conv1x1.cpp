#include "photara_tensor/tensor.hpp"

namespace photara_tensor {
Tensor Tensor::conv1x1(const Tensor& w) const {
    return conv1x1(w, {});
}
Tensor Tensor::conv1x1(const Tensor& w, const Tensor& bias) const {
    if (ndim() != 4)
        throw std::invalid_argument("Pointwise convolution requires NCHW input");
    return permute({0, 2, 3, 1}).linear(w, bias).permute({0, 3, 1, 2}).contiguous();
}
Tensor Tensor::conv1x1_bias_relu(const Tensor& w, const Tensor& bias) const {
    return conv1x1(w, bias).relu();
}
} // namespace photara_tensor
