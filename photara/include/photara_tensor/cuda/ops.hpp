#pragma once

#include "photara_tensor/tensor.hpp"

namespace photara_tensor::cuda {

#ifndef PHOTARA_TENSOR_NO_CUDA
// Copies retained rows in index order (or every source row when keep is
// absent), then appends values or zero rows. Inputs share one CUDA stream.
Tensor remap_append_rows(
    const Tensor& source, const Tensor& keep, const Tensor& added, std::size_t added_rows);
#endif

} // namespace photara_tensor::cuda
