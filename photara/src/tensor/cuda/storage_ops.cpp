#include "transfer.hpp"
#include "fill.hpp"
#include "photara_tensor/cuda/ops.hpp"
#include "photara_tensor/device_scratch.hpp"
#include "selection.hpp"

namespace photara_tensor::cuda {
namespace {
void check(cudaError_t code) {
    if (code != cudaSuccess)
        throw TensorError(cudaGetErrorString(code));
}
void cuda_layout(const Tensor& layout, const void* src, void* dst, bool scatter) {
    const auto& dims = layout.shape().dims();
    const auto& strides = layout.strides();
    const auto stream = layout.stream();
    if (dims.size() <= 4) {
        auto launch = scatter ? tensor_ops::launch_strided_scatter_immediate
                              : tensor_ops::launch_strided_copy_immediate;
        launch(src, dst, dims, strides, layout.numel(), layout.dtype(), stream);
    } else {
        ::photara::tensor::DeviceScratch<size_t> shape(dims.size(), stream),
            steps(dims.size(), stream);
        auto bytes = dims.size() * sizeof(size_t);
        check(cudaMemcpyAsync(shape.get(), dims.data(), bytes, cudaMemcpyHostToDevice, stream));
        check(cudaMemcpyAsync(steps.get(), strides.data(), bytes, cudaMemcpyHostToDevice, stream));
        auto launch =
            scatter ? tensor_ops::launch_strided_scatter : tensor_ops::launch_strided_copy;
        launch(
            src, dst, shape.get(), steps.get(), dims.size(), layout.numel(), layout.dtype(),
            stream);
    }
}
} // namespace

Tensor make_contiguous(const Tensor& src) {
    ::photara::tensor::StreamScope scope(src.stream());
    auto out = Tensor::empty(src.shape(), src.device(), src.dtype());
    cuda_layout(src, src.data_ptr(), out.data_ptr(), false);
    return out;
}

Tensor convert(const Tensor& src, DataType target) {
    if ((src.dtype() == DataType::Int32 && target == DataType::Int64) ||
        (src.dtype() == DataType::Int64 && target == DataType::Int32)) {
        auto in = src.contiguous();
        ::photara::tensor::StreamScope scope(in.stream());
        auto out = Tensor::empty(src.shape(), src.device(), target);
        ::photara::tensor::convert_indices_cuda(in, out);
        return out;
    }
    return src.cpu().to(target).to(src.device(), src.stream());
}

void copy_same_layout(Tensor& dst, const Tensor& src) {
    ::photara::tensor::wait_for_producer(dst.stream(), src.stream());
    if (dst.is_contiguous())
        check(cudaMemcpyAsync(dst.data_ptr(), src.data_ptr(), dst.bytes(), cudaMemcpyDeviceToDevice, dst.stream()));
    else
        cuda_layout(dst, src.data_ptr(), dst.data_ptr(), true);
    ::photara::tensor::wait_for_producer(src.stream(), dst.stream());
}
void fill(Tensor& dst, float value, cudaStream_t stream) {
    ::photara::tensor::wait_for_producer(stream, dst.stream());
    if (dst.is_contiguous()) {
        if (value == 0)
            check(cudaMemsetAsync(dst.data_ptr(), 0, dst.bytes(), stream));
        else
            ::photara::tensor::fill_contiguous_cuda(dst, value, stream);
    } else {
        ::photara::tensor::StreamScope scope(stream);
        dst.copy_from(Tensor::full(dst.shape(), value, dst.device(), dst.dtype()));
        ::photara::tensor::wait_for_producer(stream, dst.stream());
    }
    ::photara::tensor::wait_for_producer(dst.stream(), stream);
}

void fill(Tensor& dst, float value) {
    fill(dst, value, dst.stream());
}
void upload(Tensor& dst, const void* data, std::size_t bytes) {
    const auto stream = ::photara::tensor::current_stream();
    check(cudaMemcpyAsync(dst.data_ptr(), data, bytes, cudaMemcpyHostToDevice, stream));
    check(cudaStreamSynchronize(stream));
}

void download(const Tensor& src, void* data, std::size_t bytes) {
    const auto stream = ::photara::tensor::current_stream();
    check(cudaMemcpyAsync(data, src.data_ptr(), bytes, cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
}

} // namespace photara_tensor::cuda
