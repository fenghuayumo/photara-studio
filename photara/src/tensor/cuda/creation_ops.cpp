#include "photara_tensor/cuda/ops.hpp"
#include "photara_tensor/kernels.hpp"

namespace photara_tensor::cuda {

void eye(Tensor& dst, std::size_t rows, std::size_t cols) {
    tensor_ops::launch_eye(dst.ptr<float>(), rows, cols, dst.stream());
}

void diag(Tensor& dst, const Tensor& diagonal) {
    tensor_ops::launch_diag(diagonal.ptr<float>(), dst.ptr<float>(), diagonal.numel(), dst.stream());
}

void arange(Tensor& dst, float start, float step) {
    std::vector<float> values(dst.numel());
    for (size_t i = 0; i < values.size(); ++i)
        values[i] = start + i * step;
    dst.copy_from(Tensor::from_vector(values, dst.shape(), Device::CPU));
}
} // namespace photara_tensor::cuda
