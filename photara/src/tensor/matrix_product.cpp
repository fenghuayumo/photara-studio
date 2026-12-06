#include "photara_tensor/tensor.hpp"
#include "photara_tensor/kernels.hpp"
#ifdef PHOTARA_TENSOR_HAS_VULKAN
#include "photara_tensor/vulkan/ops.hpp"
#endif

#include <Eigen/Core>

namespace photara_tensor {
namespace {

// Inputs have a matrix on their last two axes. A missing batch axis
// broadcasts the same matrix across all batches.
Tensor multiply_matrices(const Tensor& left, const Tensor& right) {
    const auto rows = left.size(left.ndim() - 2);
    const auto inner = left.size(left.ndim() - 1);
    const auto columns = right.size(right.ndim() - 1);
    const bool left_batch = left.ndim() == 3;
    const bool right_batch = right.ndim() == 3;
    if (inner != right.size(right.ndim() - 2) ||
        (left_batch && right_batch && left.size(0) != right.size(0)))
        return {};
    const size_t batches = left_batch ? left.size(0) : right_batch ? right.size(0) : 1;
    const auto shape = left_batch || right_batch ? TensorShape{batches, rows, columns}
                                                : TensorShape{rows, columns};
    if (shape.elements() == 0 || inner == 0)
        return Tensor::zeros(shape, left.device(), DataType::Float32);

#ifdef PHOTARA_TENSOR_HAS_VULKAN
    if (left.device() == Device::Vulkan)
        return vulkan::matmul(left, right, false, batches);
#endif
    Tensor a = left.contiguous();
    Tensor b = right.contiguous();
    Tensor output = Tensor::empty(shape, left.device(), DataType::Float32);
    if (left.device() == Device::CUDA && left_batch && right_batch) {
        tensor_ops::launch_sgemm_batched(a.ptr<float>(), b.ptr<float>(), output.ptr<float>(),
                                         batches, rows, columns, inner, output.stream());
        return output;
    }
    using Matrix = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    for (size_t i = 0; i < batches; ++i) {
        const float* lhs = a.ptr<float>() + (left_batch ? i * rows * inner : 0);
        const float* rhs = b.ptr<float>() + (right_batch ? i * inner * columns : 0);
        float* dst = output.ptr<float>() + i * rows * columns;
        if (left.device() == Device::CUDA) {
            tensor_ops::launch_sgemm(lhs, rhs, dst, rows, columns, inner, output.stream());
        } else {
            Eigen::Map<Matrix> result(dst, rows, columns);
            result.noalias() = Eigen::Map<const Matrix>(lhs, rows, inner) *
                               Eigen::Map<const Matrix>(rhs, inner, columns);
        }
    }
    return output;
}
} // namespace

Tensor Tensor::matmul(const Tensor& rhs) const {
    if (!is_valid() || !rhs.is_valid() || device() != rhs.device() ||
        dtype() != DataType::Float32 || rhs.dtype() != DataType::Float32 ||
        ndim() < 1 || ndim() > 3 || rhs.ndim() < 1 || rhs.ndim() > 3)
        return {};
    const bool row_vector = ndim() == 1;
    const bool column_vector = rhs.ndim() == 1;
    Tensor product = multiply_matrices(row_vector ? unsqueeze(0) : *this,
                                       column_vector ? rhs.unsqueeze(1) : rhs);
    if (!product.is_valid())
        return {};
    if (row_vector && column_vector)
        return product.reshape(TensorShape{});
    if (column_vector)
        product = product.squeeze(product.ndim() - 1);
    if (row_vector)
        product = product.squeeze(product.ndim() - 2);
    return product;
}

Tensor Tensor::mm(const Tensor& rhs) const {
    return ndim() == 2 && rhs.ndim() == 2 ? matmul(rhs) : Tensor{};
}

Tensor Tensor::bmm(const Tensor& rhs) const {
    return ndim() == 3 && rhs.ndim() == 3 ? matmul(rhs) : Tensor{};
}

Tensor Tensor::dot(const Tensor& rhs) const {
    return ndim() == 1 && rhs.ndim() == 1 ? matmul(rhs) : Tensor{};
}
} // namespace photara_tensor
