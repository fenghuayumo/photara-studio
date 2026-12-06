#include "photara_tensor/cuda/ops.hpp"
#include "photara_tensor/stream.hpp"
#include "cuda_fill.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace {

constexpr unsigned threads = 256;

unsigned blocks_for(std::size_t count) {
    return static_cast<unsigned>(std::min<std::size_t>(65535, 1 + (count - 1) / threads));
}

void check_launch() {
    const auto error = cudaGetLastError();
    if (error != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(error));
}

template<class T>
__global__ void fill_values(T* output, T value, std::size_t count) {
    for (std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x; i < count;
         i += std::size_t(blockDim.x) * gridDim.x)
        output[i] = value;
}

template<class Word, class Offset>
__global__ void remap_append(
    const Word* source, const int32_t* keep, const Word* added, Word* output,
    std::size_t source_rows, Offset retained_words, Offset row_width, std::size_t count) {
    for (std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x; i < count;
         i += std::size_t(blockDim.x) * gridDim.x) {
        if (i >= retained_words) {
            output[i] = added ? added[i - retained_words] : Word{};
        } else if (keep) {
            const auto row = static_cast<Offset>(i) / row_width;
            const auto source_row = static_cast<std::size_t>(keep[row]);
            output[i] = source_row < source_rows
                            ? source[source_row * row_width + (i - row * row_width)]
                            : Word{};
        } else {
            output[i] = source[i];
        }
    }
}

} // namespace

namespace photara::tensor {

void fill_contiguous_cuda(photara_tensor::Tensor& output, float value, cudaStream_t stream) {
    using photara_tensor::DataType;
    const auto count = output.numel();
    const auto launch = [&]<class T>(T scalar) {
        fill_values<<<blocks_for(count), threads, 0, stream>>>(output.ptr<T>(), scalar, count);
    };
    switch (output.dtype()) {
    case DataType::Bool: launch(uint8_t(value != 0)); break;
    case DataType::UInt8: launch(static_cast<uint8_t>(value)); break;
    case DataType::Int32: launch(static_cast<int32_t>(value)); break;
    case DataType::Int64: launch(static_cast<int64_t>(value)); break;
    case DataType::Float16: launch(photara_tensor::Half(value)); break;
    case DataType::Float32: launch(value); break;
    }
    check_launch();
}

} // namespace photara::tensor

namespace photara_tensor::cuda {

Tensor remap_append_rows(
    const Tensor& source, const Tensor& keep, const Tensor& added, std::size_t added_rows) {
    const auto stream = source.stream();
    const auto compatible = [stream](const Tensor& t) {
        return t.device() == Device::CUDA && t.is_contiguous() && t.stream() == stream;
    };
    if (!source.is_valid() || source.ndim() == 0 || !compatible(source))
        throw std::invalid_argument("CUDA remap_append requires a contiguous CUDA row tensor");
    const bool has_keep = keep.is_valid();
    const bool has_added = added.is_valid();
    if (has_keep && (!compatible(keep) || keep.dtype() != DataType::Int32 || keep.ndim() != 1))
        throw std::invalid_argument("CUDA remap_append requires contiguous Int32 row indices on the source stream");

    auto shape = source.shape().dims();
    shape[0] = added_rows;
    if (has_added &&
        (!compatible(added) || added.dtype() != source.dtype() || added.shape() != TensorShape(shape)))
        throw std::invalid_argument("CUDA remap_append added rows must match the source layout and stream");
    const auto retained = has_keep ? keep.numel() : source.size(0);
    if (added_rows > std::numeric_limits<std::size_t>::max() - retained)
        throw std::length_error("CUDA remap_append row count overflow");
    shape[0] = retained + added_rows;
    ::photara::tensor::StreamScope scope(stream);
    auto output = Tensor::empty(TensorShape(shape), source.device(), source.dtype());
    if (!output.numel())
        return output;

    const auto row_bytes = output.bytes() / shape[0];
    const auto keep_ptr = has_keep ? keep.ptr<int32_t>() : nullptr;
    const auto source_ptr = reinterpret_cast<std::uintptr_t>(source.data_ptr());
    const auto added_ptr = has_added ? reinterpret_cast<std::uintptr_t>(added.data_ptr()) : 0;
    const auto aligned_size = row_bytes | source_ptr | added_ptr;
    const auto launch = [&]<class Word>() {
        const auto words_per_row = row_bytes / sizeof(Word);
        const auto count = output.bytes() / sizeof(Word);
        const auto run = [&]<class Offset>() {
            remap_append<<<blocks_for(count), threads, 0, stream>>>(
                source.ptr<Word>(), keep_ptr, has_added ? added.ptr<Word>() : nullptr,
                output.ptr<Word>(), source.size(0), static_cast<Offset>(retained * words_per_row),
                static_cast<Offset>(words_per_row), count);
        };
        if (count <= std::numeric_limits<uint32_t>::max())
            run.template operator()<uint32_t>();
        else
            run.template operator()<std::size_t>();
    };
    if (aligned_size % 16 == 0)
        launch.template operator()<uint4>();
    else if (aligned_size % 8 == 0)
        launch.template operator()<uint64_t>();
    else if (aligned_size % 4 == 0)
        launch.template operator()<uint32_t>();
    else if (aligned_size % 2 == 0)
        launch.template operator()<uint16_t>();
    else
        launch.template operator()<uint8_t>();
    check_launch();
    return output;
}

} // namespace photara_tensor::cuda
