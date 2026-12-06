#pragma once

#include "photara_tensor/cuda_runtime.hpp"
#include <cstddef>

namespace photara::tensor {
void* allocate_device(std::size_t bytes, cudaStream_t stream);
void release_device(void* address, cudaStream_t stream) noexcept;
std::size_t device_bytes_in_use();
void trim_device_storage();
}
