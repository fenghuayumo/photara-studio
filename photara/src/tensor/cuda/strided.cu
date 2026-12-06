#include "photara_tensor/types.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <stdexcept>
#include <vector>

namespace photara_tensor::tensor_ops {
namespace {
struct DeviceLayout {
    const size_t* shape;
    const size_t* stride;
    size_t rank;
};
struct SmallLayout {
    size_t shape[4]{}, stride[4]{}, rank{};
    SmallLayout(const size_t* dims, const size_t* steps, size_t n) : rank(n) {
        if (n > 4)
            throw std::invalid_argument("inline tensor layout exceeds four dimensions");
        std::copy_n(dims, n, shape);
        std::copy_n(steps, n, stride);
    }
};
template <bool scatter, class Source, class Destination, class Layout>
__global__ void rearrange(const Source* src, Destination* dst, Layout layout, size_t count) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < count;
         i += gridDim.x * size_t(blockDim.x)) {
        size_t linear = i, offset = 0;
        for (size_t axis = layout.rank; axis-- > 0;) {
            offset += (linear % layout.shape[axis]) * layout.stride[axis];
            linear /= layout.shape[axis];
        }
        dst[scatter ? offset : i] = src[scatter ? i : offset];
    }
}
template <bool scatter, class Layout>
void transfer(
    const void* src,
    void* dst,
    Layout layout,
    size_t count,
    DataType dtype,
    cudaStream_t stream) {
    if (!count)
        return;
    auto copy = [&]<class Word>() {
        auto blocks = std::min<size_t>(65535, 1 + (count - 1) / 256);
        rearrange<scatter><<<blocks, 256, 0, stream>>>(
            static_cast<const Word*>(src), static_cast<Word*>(dst), layout, count);
    };
    switch (dtype_size(dtype)) {
    case 1:
        copy.template operator()<uint8_t>();
        break;
    case 2:
        copy.template operator()<uint16_t>();
        break;
    case 4:
        copy.template operator()<uint32_t>();
        break;
    case 8:
        copy.template operator()<uint64_t>();
        break;
    }
    auto error = cudaGetLastError();
    if (error != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(error));
}
} // namespace
void launch_strided_copy(
    const void* src,
    void* dst,
    const size_t* shape,
    const size_t* steps,
    size_t rank,
    size_t count,
    DataType dtype,
    cudaStream_t stream) {
    transfer<false>(src, dst, DeviceLayout{shape, steps, rank}, count, dtype, stream);
}
void launch_strided_scatter(
    const void* src,
    void* dst,
    const size_t* shape,
    const size_t* steps,
    size_t rank,
    size_t count,
    DataType dtype,
    cudaStream_t stream) {
    transfer<true>(src, dst, DeviceLayout{shape, steps, rank}, count, dtype, stream);
}
void launch_strided_copy_immediate(
    const void* src,
    void* dst,
    const std::vector<size_t>& shape,
    const std::vector<size_t>& steps,
    size_t count,
    DataType dtype,
    cudaStream_t stream) {
    transfer<false>(
        src, dst, SmallLayout(shape.data(), steps.data(), shape.size()), count, dtype, stream);
}
void launch_strided_scatter_immediate(
    const void* src,
    void* dst,
    const std::vector<size_t>& shape,
    const std::vector<size_t>& steps,
    size_t count,
    DataType dtype,
    cudaStream_t stream) {
    transfer<true>(
        src, dst, SmallLayout(shape.data(), steps.data(), shape.size()), count, dtype, stream);
}
void launch_strided_scatter_int32_to_float32(
    const void* src,
    void* dst,
    const size_t* shape,
    const size_t* steps,
    size_t rank,
    size_t count,
    cudaStream_t stream) {
    if (!count)
        return;
    auto blocks = std::min<size_t>(65535, 1 + (count - 1) / 256);
    rearrange<true><<<blocks, 256, 0, stream>>>(
        static_cast<const int32_t*>(src), static_cast<float*>(dst), SmallLayout(shape, steps, rank),
        count);
    auto error = cudaGetLastError();
    if (error != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(error));
}
} // namespace photara_tensor::tensor_ops
