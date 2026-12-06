#include "photara_tensor/cuda/ops.hpp"
#include "photara_tensor/kernels.hpp"

namespace photara_tensor::cuda {

#ifndef PHOTARA_TENSOR_NO_CUDA
std::pair<Tensor, Tensor> sort(const Tensor& values, int dim, bool descending) {
    if (values.ndim() == 1 && values.dtype() == DataType::Float32 && values.numel())
        return sort_1d_f32(values, descending);
    if (values.dtype() == DataType::Float16) {
        auto [sorted, indices] = values.to(DataType::Float32).sort(dim, descending);
        return {sorted.to(values.dtype()), indices};
    }
    auto [sorted, indices] = values.cpu().sort(dim, descending);
    return {sorted.to(Device::CUDA), indices.to(Device::CUDA)};
}
#endif

std::pair<Tensor, Tensor> sort_1d_f32(const Tensor& values, bool descending) {
    auto out = values.contiguous().clone();
    auto order = Tensor::empty(values.shape(), values.device(), DataType::Int64);
    tensor_ops::launch_sort_1d(out.ptr<float>(), order.ptr<int64_t>(), values.numel(), descending, out.stream());
    return {out, order};
}

} // namespace photara_tensor::cuda
