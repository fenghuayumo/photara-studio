#pragma once
#include "photara_tensor/tensor.hpp"

namespace photara_tensor::composite {
Tensor linear_indices(const TensorShape& shape, const std::vector<Tensor>& indices);
Tensor standard_deviation(const Tensor& input, std::span<const int> axes, bool keep, bool unbiased, size_t count);
Tensor variance(const Tensor& input, std::span<const int> axes, bool keep, bool unbiased, size_t count);
}
