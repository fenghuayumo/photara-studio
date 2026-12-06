#pragma once

#include "photara_tensor/tensor.hpp"

namespace photara::tensor {

void fill_contiguous_cuda(
    photara_tensor::Tensor& output, float value, cudaStream_t stream);

} // namespace photara::tensor
