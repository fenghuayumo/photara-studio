#include "photara_tensor/cuda/ops.hpp"
#include "photara_tensor/tensor.hpp"
#include "photara_tensor/pooling.hpp"
#ifdef PHOTARA_TENSOR_HAS_VULKAN
#include "photara_tensor/vulkan/ops.hpp"
#endif
#include <numeric>

namespace photara_tensor {
namespace {
Tensor pool(const Tensor& input, int kernel, int stride, int pad, int rows, int cols) {
    if (input.ndim() != 4 || input.dtype() != DataType::Float32)
        throw std::invalid_argument("Pooling requires an NCHW float32 tensor");
    const int height = static_cast<int>(input.size(2)), width = static_cast<int>(input.size(3));
    if (kernel) {
        if (height + 2 * pad < kernel || width + 2 * pad < kernel)
            throw std::invalid_argument("Pooling window exceeds the padded input");
        rows = 1 + (height + 2 * pad - kernel) / stride;
        cols = 1 + (width + 2 * pad - kernel) / stride;
    }
    auto result = Tensor::empty({input.size(0), input.size(1), size_t(rows), size_t(cols)}, input.device());
    auto source = input.contiguous();
#ifdef PHOTARA_TENSOR_HAS_VULKAN
    if (source.device() == Device::Vulkan) {
        if (kernel)
            vulkan::max_pool2d(source, result, kernel, stride, pad, rows, cols);
        else
            vulkan::adaptive_avg_pool2d(source, result, rows, cols);
        return result;
    }
#endif
#ifndef PHOTARA_TENSOR_NO_CUDA
    if (source.device() == Device::CUDA) {
        if (kernel)
            cuda::max_pool2d(source, result, kernel, stride, pad, rows, cols);
        else
            cuda::adaptive_avg_pool2d(source, result, rows, cols);
        return result;
    }
#endif
    ::photara::tensor::PoolWindow window{int(source.size(2)), int(source.size(3)),  rows, cols, kernel, stride, pad};
    const float* src = source.ptr<float>();
    float* dst = result.ptr<float>();

    for (size_t i = 0; i < result.numel(); ++i)
        dst[i] = window.evaluate(src, i);
    return result;
}
}

Tensor Tensor::max_pool2d(int kernel, int stride, int padding) const {
    if (kernel <= 0 || padding < 0)
        throw std::invalid_argument("Invalid maximum pooling window");
    return pool(*this, kernel, stride <= 0 ? kernel : stride, padding, 0, 0);
}
Tensor Tensor::adaptive_avg_pool2d(int rows, int cols) const {
    if (rows <= 0 || cols <= 0)
        throw std::invalid_argument("Invalid adaptive pooling output shape");
    return pool(*this, 0, 0, 0, rows, cols);
}
void Tensor::linear_out(const Tensor& w, const Tensor& bias, Tensor& out) const {
    out.copy_(linear(w, bias));
}
void Tensor::linear_bias_relu_out(const Tensor& w, const Tensor& bias, Tensor& out) const {
    out.copy_(linear_bias_relu(w, bias));
}
void Tensor::conv1x1_bias_out(const Tensor& w, const Tensor& bias, Tensor& out) const {
    out.copy_(conv1x1(w, bias));
}
void Tensor::conv1x1_bias_relu_out(const Tensor& w, const Tensor& bias, Tensor& out) const {
    out.copy_(conv1x1_bias_relu(w, bias));
}
void Tensor::relu_out(Tensor& out) const {
    out.copy_(relu());
}
void Tensor::max_pool2d_out(int kernel, int stride, int padding, Tensor& out) const {
    out.copy_(max_pool2d(kernel, stride, padding));
}
void Tensor::adaptive_avg_pool2d_out(int rows, int cols, Tensor& out) const {
    out.copy_(adaptive_avg_pool2d(rows, cols));
}
}
