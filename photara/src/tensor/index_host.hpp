#pragma once

#include "photara_tensor/tensor.hpp"

namespace photara_tensor::detail {

void scatter_host(
    Tensor& dst, const Tensor& indices, const Tensor& src, int dim, ScatterMode mode,
    bool wrap_negative);

}
