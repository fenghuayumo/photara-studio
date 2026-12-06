#include "photara_tensor/tensor.hpp"

namespace photara_tensor {
Tensor Tensor::linear(const Tensor& w) const {
    return linear(w, {});
}
Tensor Tensor::linear(const Tensor& w, const Tensor& bias) const {
    if (!ndim() || w.ndim() != 2 || size(ndim()-1) != w.size(1))
        throw std::invalid_argument("Linear layer feature dimensions do not match");
    auto dims = shape().dims();
    auto rows = std::accumulate(dims.begin(), dims.end()-1, size_t{1}, std::multiplies<>{});
    auto product = reshape(TensorShape{rows, dims.back()}).mm(w.t());
    dims.back() = w.size(0);
    return (bias.is_valid() ? product.add(bias) : product).reshape(TensorShape(dims));
}
Tensor Tensor::linear_bias_relu(const Tensor& w, const Tensor& bias) const {
    return linear(w, bias).relu();
}
} // namespace photara_tensor
