#pragma once
#include "photara_tensor/tensor.hpp"

namespace photara_tensor::cuda {
void upload(Tensor& dst, const void* data, std::size_t bytes);
void download(const Tensor& src, void* data, std::size_t bytes);
}
