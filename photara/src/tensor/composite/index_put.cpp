#include "ops.hpp"

namespace photara_tensor::composite {

Tensor linear_indices(const TensorShape& shape, const std::vector<Tensor>& indices) {
    auto linear = Tensor::zeros(indices.front().shape(), Device::CPU, DataType::Int64);
    auto* offsets = linear.ptr<int64_t>();
    for (size_t axis = 0; axis < shape.rank(); ++axis) {
        const auto values = indices[axis].to_vector_int64();
        if (values.size() != linear.numel())
            throw std::invalid_argument("index tuple length mismatch");
        const auto extent = shape[axis];
        for (size_t i = 0; i < values.size(); ++i) {
            auto coord = values[i];
            if (coord < 0)
                coord += static_cast<int64_t>(extent);
            if (coord < 0 || static_cast<size_t>(coord) >= extent)
                throw std::out_of_range("index tuple coordinate");
            offsets[i] = offsets[i] * extent + coord;
        }
    }
    return linear;
}

} // namespace photara_tensor::composite
