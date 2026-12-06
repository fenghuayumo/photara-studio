#include "photara_tensor/cuda/ops.hpp"
#include "photara_tensor/kernels.hpp"
#include "photara_tensor/stream.hpp"
#include "selection.hpp"
#include <algorithm>
#include <climits>

namespace photara_tensor::cuda {
Tensor reduce(const Tensor& src, const std::vector<int>& axes, bool keepdim, vulkan::ReduceKind kind) {
    using Kind = vulkan::ReduceKind;
    const bool full = axes.size() == src.ndim();
    const bool argmax = kind == Kind::Argmax && full && src.numel() <= INT_MAX;
    if (src.dtype() == DataType::Float32 && src.numel() &&
        (argmax || (kind <= Kind::Prod && (full || axes.size() == 1)))) {
        std::vector<size_t> dims;
        size_t count = 1;
        for (size_t i = 0; i < src.ndim(); ++i) {
            if (std::find(axes.begin(), axes.end(), int(i)) == axes.end()) {
                dims.push_back(src.size(i));
            } else {
                count *= src.size(i);
                if (keepdim) dims.push_back(1);
            }
        }
        ::photara::tensor::StreamScope scope(src.stream());
        auto out = Tensor::empty(TensorShape(dims), src.device(), argmax ? DataType::Int64 : src.dtype());
        if (argmax) {
            ::photara::tensor::argmax_f32_cuda(src, out);
        } else {
            size_t inner = full ? 1 : src.stride(axes.front());
            tensor_ops::launch_warp_strided_reduce(src.ptr<float>(), out.ptr<float>(),
                out.numel() / inner, count, inner, static_cast<ReduceOp>(kind), out.stream());
        }
        return out;
    }
    auto host = src.cpu();
    switch (kind) {
    case Kind::Sum: return host.sum(axes, keepdim).to(src.device());
    case Kind::Mean: return host.mean(axes, keepdim).to(src.device());
    case Kind::Max: return host.max(axes, keepdim).to(src.device());
    case Kind::Min: return host.min(axes, keepdim).to(src.device());
    case Kind::Prod: return host.prod(axes, keepdim).to(src.device());
    case Kind::Any: return host.any(axes, keepdim).to(src.device());
    case Kind::All: return host.all(axes, keepdim).to(src.device());
    case Kind::Argmax: return host.argmax(axes, keepdim).to(src.device());
    case Kind::Argmin: return host.argmin(axes, keepdim).to(src.device());
    }
    throw TensorError("Unknown reduction");
}
Tensor cumsum(const Tensor& src, int dim) {
    return src.cpu().cumsum(dim).to(src.device());
}

void cat_dim0_into(Tensor& dst, const std::vector<Tensor>& tensors, std::size_t first_rows) {
    constexpr int dim = 0;
    size_t offset = first_rows;
    for (size_t i = first_rows ? 1 : 0; i < tensors.size(); ++i) {
        const size_t next = offset + tensors[i].size(dim);
        if (next > offset)
            dst.slice(dim, offset, next).copy_from(tensors[i]);
        offset = next;
    }
}

void cat_along(Tensor& dst, const std::vector<Tensor>& tensors, int dim) {
    size_t offset = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        const size_t next = offset + tensors[i].size(dim);
        if (next > offset)
            dst.slice(dim, offset, next).copy_from(tensors[i]);
        offset = next;
    }
}

} // namespace photara_tensor::cuda
