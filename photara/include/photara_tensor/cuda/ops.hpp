#pragma once

#include "photara_tensor/tensor.hpp"

namespace photara_tensor::cuda {

void random_uniform(Tensor& dst, float low, float high, std::uint64_t seed);
void random_normal(Tensor& dst, float mean, float stddev, std::uint64_t seed);
void random_randint(Tensor& dst, int low, int high, std::uint64_t seed);
void random_bernoulli(Tensor& dst, float p, std::uint64_t seed);
void eye(Tensor& dst, std::size_t rows, std::size_t cols);
void diag(Tensor& dst, const Tensor& diagonal);
Tensor multinomial(const Tensor& weights, int num_samples, bool replacement);
std::pair<Tensor, Tensor> sort_1d_f32(const Tensor& values, bool descending);

#ifndef PHOTARA_TENSOR_NO_CUDA
std::pair<Tensor, Tensor> sort(const Tensor& values, int dim, bool descending);
Tensor cumsum(const Tensor& src, int dim);
void cat_dim0_into(Tensor& dst, const std::vector<Tensor>& tensors, std::size_t first_rows);
void cat_along(Tensor& dst, const std::vector<Tensor>& tensors, int dim);
void gather(const Tensor& src, const Tensor& indices, Tensor& out, int dim, int mode);
void scatter(
    Tensor& dst, const Tensor& indices, const Tensor& src, int dim, ScatterMode mode,
    bool wrap_negative);
Tensor clamp(const Tensor& src, float lo, float hi);
void arange(Tensor& dst, float start, float step);
void fill(Tensor& dst, float value, cudaStream_t stream);
void fill(Tensor& dst, float value);
Tensor make_contiguous(const Tensor& src);
Tensor convert(const Tensor& src, DataType target);
void copy_same_layout(Tensor& dst, const Tensor& src);
void index_fill(Tensor& dst, const Tensor& indices, float value, int dim);
Tensor reduce(const Tensor& src, const std::vector<int>& axes, bool keepdim, vulkan::ReduceKind kind);
std::size_t count_nonzero(const Tensor& src);
std::vector<std::size_t> count_masks(const std::vector<Tensor>& masks);
Tensor nonzero(const Tensor& src);
// known_count must match the number of set entries in a one-dimensional Bool mask.
Tensor nonzero(const Tensor& src, std::size_t known_count, DataType index_type = DataType::Int64);
Tensor masked_select(const Tensor& src, const Tensor& mask);
void masked_fill(Tensor& dst, const Tensor& mask, float value);
Tensor masked_fill_copy(const Tensor& src, const Tensor& mask, float value);
bool select_nth_value(
    const Tensor& values, const Tensor& mask, std::uint32_t rank, bool descending, float* value);
void index_select_into(const Tensor& src, const Tensor& indices, Tensor& out, int dim, int mode);
Tensor where(const Tensor& cond, const Tensor& x, const Tensor& y);
void max_pool2d(
    const Tensor& src,
    Tensor& dst,
    int kernel,
    int stride,
    int padding,
    int h_out,
    int w_out);
void adaptive_avg_pool2d(const Tensor& src, Tensor& dst, int h_out, int w_out);
Tensor pointwise(const Tensor& a, const Tensor* rhs, vulkan::ElementwiseOp op, float scalar);
Tensor matmul(const Tensor& a, const Tensor& b, bool transpose_b, std::size_t batch);

// Copies retained rows in index order (or every source row when keep is
// absent), then appends values or zero rows. Inputs share one CUDA stream.
Tensor remap_append_rows(
    const Tensor& source, const Tensor& keep, const Tensor& added, std::size_t added_rows);
#endif

} // namespace photara_tensor::cuda
