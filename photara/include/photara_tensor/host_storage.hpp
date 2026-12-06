#pragma once

#include "photara_tensor/cuda_runtime.hpp"
#include <cstddef>
#include <memory>

namespace photara::tensor {
// Storage used for asynchronous transfers stays alive until its stream has finished.
std::shared_ptr<void> host_storage(std::size_t bytes, cudaStream_t stream, bool pin);
}
