#include "photara_tensor/stream.hpp"
#include <stdexcept>
#include <utility>

namespace photara::tensor {
namespace {
thread_local cudaStream_t selected_stream{};
}

cudaStream_t current_stream() noexcept {
    return selected_stream;
}

StreamScope::StreamScope(cudaStream_t selected) noexcept
    : previous_(std::exchange(selected_stream, selected)) {}

StreamScope::~StreamScope() {
    selected_stream = previous_;
}

void wait_for_producer(cudaStream_t consumer, cudaStream_t producer) {
    if (!producer || producer == consumer)
        return;
    cudaEvent_t fence{};
    auto status = cudaEventCreateWithFlags(&fence, cudaEventDisableTiming);
    if (status == cudaSuccess) {
        status = cudaEventRecord(fence, producer);
        if (status == cudaSuccess)
            status = cudaStreamWaitEvent(consumer, fence, 0);
        const auto released = cudaEventDestroy(fence);
        if (status == cudaSuccess)
            status = released;
    }
    if (status != cudaSuccess) {
        status = cudaStreamSynchronize(producer);
        if (status != cudaSuccess)
            throw std::runtime_error(cudaGetErrorString(status));
    }
}
}
