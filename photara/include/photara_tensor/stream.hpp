#pragma once
#include "core/cuda_runtime_api.hpp"

namespace photara::tensor {
cudaStream_t current_stream() noexcept;
void wait_for_producer(cudaStream_t consumer, cudaStream_t producer);

class StreamScope {
  public:
    explicit StreamScope(cudaStream_t selected) noexcept;
    ~StreamScope();
    StreamScope(const StreamScope&) = delete;
    StreamScope& operator=(const StreamScope&) = delete;
  private:
    cudaStream_t previous_;
};
}
