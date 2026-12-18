#pragma once

#include "photara_tensor/types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace photara_tensor {

class Tensor;
class TensorShape;
enum class ScatterMode : std::uint8_t;

namespace vulkan {

enum class ElementwiseOp : std::uint32_t {
    Fill = 0,
    Convert = 1,
    Not = 2,
    And = 3,
    Or = 4,
    Xor = 5,
    Eq = 6,
    Ne = 7,
    Lt = 8,
    Le = 9,
    Gt = 10,
    Ge = 11,
    Neg = 12,
    Abs = 13,
    Sign = 14,
    Reciprocal = 15,
    Exp = 16,
    Exp2 = 17,
    Log = 18,
    Log2 = 19,
    Log10 = 20,
    Log1p = 21,
    Sqrt = 22,
    Rsqrt = 23,
    Square = 24,
    Sin = 25,
    Cos = 26,
    Tan = 27,
    Asin = 28,
    Acos = 29,
    Atan = 30,
    Sinh = 31,
    Cosh = 32,
    Tanh = 33,
    Sigmoid = 34,
    Relu = 35,
    Gelu = 36,
    Swish = 37,
    Floor = 38,
    Ceil = 39,
    Round = 40,
    Trunc = 41,
    IsNan = 42,
    IsInf = 43,
    IsFinite = 44,
    Add = 45,
    Sub = 46,
    Mul = 47,
    Div = 48,
    Pow = 49,
    Mod = 50,
    Maximum = 51,
    Minimum = 52,
    Clamp = 53,
    Where = 54,
    MaskFill = 55,
};

enum class ReduceKind : std::uint32_t {
    Sum = 0,
    Mean = 1,
    Max = 2,
    Min = 3,
    Prod = 4,
    Any = 5,
    All = 6,
    Argmax = 9,
    Argmin = 10,
};

class TensorStorage {
  public:
    static Tensor empty(const TensorShape& shape, DataType dtype, std::size_t dim0_capacity = 0);
    static Tensor alias(const Tensor& source, TensorShape shape, std::size_t logical_dim0);
};

void apply_oversize_penalty(
    Tensor& log_scales,
    const Tensor& radii,
    float inverse_resolution,
    float screen_limit,
    float penalty,
    float scales_lr);

void apply_shape_regularizers(
    const Tensor& log_scales,
    const Tensor& quaternions,
    Tensor& scale_gradients,
    Tensor& quaternion_gradients,
    float erank_weight,
    float erank_s3_weight,
    float quat_weight,
    float axis_ratio_weight,
    float max_axis_ratio);

bool is_vulkan_tensor(const Tensor& tensor);
Tensor transfer(const Tensor& src, Device target);
void fill(Tensor& tensor, float value);
// Expands a packed [H, W] Int32 RGBA image (r | g << 8 | b << 16 | a << 24)
// into a planar [3, H, W] Float32 RGB tensor scaled to [0, 1]. `gray` receives
// the luma plane and `mask` the alpha plane when the pointers are non-null.
void unpack_training_pixels(const Tensor& packed, Tensor& rgb, Tensor* gray, Tensor* mask);
// Expand one oct16 normal word per pixel to Float32 CHW unit normals.
void unpack_training_normals(const Tensor& packed, Tensor& normals);
void copy_same_layout(Tensor& dst, const Tensor& src);
void upload(Tensor& dst, const void* data, std::size_t bytes);
// Immediate non-blocking upload for a newly allocated tensor. Its first GPU
// consumer must be recorded after this call so queue submission order provides
// the dependency.
void upload_async(Tensor& dst, const void* data, std::size_t bytes);
void download(const Tensor& src, void* data, std::size_t bytes);
Tensor convert(const Tensor& src, DataType dtype);
Tensor make_contiguous(const Tensor& src);
Tensor broadcast_to(const Tensor& src, const TensorShape& target);
void cat_dim0_into(Tensor& dst, const std::vector<Tensor>& tensors, std::size_t first_rows);
void cat_along(Tensor& dst, const std::vector<Tensor>& tensors, int dim);
void index_select_into(const Tensor& src, const Tensor& indices, Tensor& out, int dim, int mode);
void index_fill(Tensor& dst, const Tensor& indices, float value, int dim);
void scatter(
    Tensor& dst,
    const Tensor& indices,
    const Tensor& src,
    int dim,
    bool accumulate,
    bool wrap_negative = true);
void scatter(
    Tensor& dst, const Tensor& indices, const Tensor& src, int dim, ScatterMode mode,
    bool wrap_negative);
// indices has the same rank as src. Each output element copies src at the
// output coordinate with axis `dim` replaced by indices[element].
void gather(const Tensor& src, const Tensor& indices, Tensor& out, int dim, int mode);
// Fused ADC prune sweep (the Vulkan twin of the CUDA adc_plus_prune_kernel):
// one dispatch over all Gaussian rows writes the keep/hard masks and sigmoid
// opacities without any host round trip. Every tensor must be contiguous with
// dim0 == count; per-row strides are derived from numel / count.
void prune_masks(
    const Tensor& means,
    const Tensor& log_scales,
    const Tensor& quaternions,
    const Tensor& opacity_logits,
    const Tensor& sh,
    Tensor& keep,
    Tensor& hard,
    Tensor& opacities,
    float minimum_opacity,
    float maximum_bounds,
    float center_x,
    float center_y,
    float center_z);
// Exact angular size of the projected 3D Gaussian in a panorama tangent plane.
void panorama_sizes(
    const Tensor& means,
    const Tensor& log_scales,
    const Tensor& quaternions,
    Tensor& sizes,
    float camera_x,
    float camera_y,
    float camera_z,
    float angular_normalization,
    float scale_modifier);
std::size_t count_nonzero(const Tensor& src);
Tensor nonzero(const Tensor& src);
Tensor masked_select(const Tensor& src, const Tensor& mask);
void masked_fill(Tensor& dst, const Tensor& mask, float value);
Tensor masked_fill_copy(const Tensor& src, const Tensor& mask, float value);
Tensor where(const Tensor& cond, const Tensor& x, const Tensor& y);
Tensor elementwise_unary(const Tensor& src, ElementwiseOp op);
Tensor elementwise_binary(const Tensor& a, const Tensor& b, ElementwiseOp op);
Tensor elementwise_scalar(const Tensor& a, float scalar, ElementwiseOp op, float scalar2 = 0.0F);
Tensor fused_pointwise(
    const Tensor& src,
    std::span<const std::uint32_t> kinds,
    std::span<const float> scalars);
Tensor clamp(const Tensor& src, float lo, float hi);
Tensor reduce(const Tensor& src, const std::vector<int>& axes, bool keepdim, ReduceKind kind);
Tensor pointwise(const Tensor& a, const Tensor* rhs, vulkan::ElementwiseOp op, float scalar);
Tensor matmul(const Tensor& a, const Tensor& b, bool transpose_b, std::size_t batch);
Tensor cumsum(const Tensor& src, int dim);
void random_uniform(Tensor& dst, float low, float high, std::uint64_t seed);
void random_normal(Tensor& dst, float mean, float stddev, std::uint64_t seed);
void random_bernoulli(Tensor& dst, float p, std::uint64_t seed);
void random_randint(Tensor& dst, int low, int high, std::uint64_t seed);
void arange(Tensor& dst, float start, float step);
void eye(Tensor& dst, std::size_t rows, std::size_t cols);
void diag(Tensor& dst, const Tensor& diagonal);
void max_pool2d(
    const Tensor& src,
    Tensor& dst,
    int kernel,
    int stride,
    int padding,
    int h_out,
    int w_out);
void adaptive_avg_pool2d(const Tensor& src, Tensor& dst, int h_out, int w_out);
Tensor multinomial(const Tensor& weights, int num_samples, bool replacement);
std::pair<Tensor, Tensor> sort_1d_f32(const Tensor& values, bool descending);
std::pair<Tensor, Tensor> sort(const Tensor& values, int dim, bool descending);

// Exact finite per-axis quantiles of float32 [N,3], returned as min.xyz/max.xyz.
// All six ranks are resolved on the GPU; only six floats are downloaded.
std::array<float, 6> quantile_bounds(const Tensor& means, float percentile);

// Up to three equally sized Bool masks; one scalar-vector readback, no scan scratch.
std::vector<std::size_t> count_masks(const std::vector<Tensor>& masks);
// Compact using an already known count, avoiding another scalar readback.
Tensor nonzero(const Tensor& src, std::size_t known_count, DataType index_type = DataType::Int64);
// Gather retained rows (invalid indices mean identity) and append values or
// zero optimizer rows into one final allocation and dispatch.
Tensor remap_append_rows(
    const Tensor& src,
    const Tensor& indices,
    const Tensor& added,
    std::size_t added_rows);
// Reuse src's allocation for a fixed row count. Indices must be strictly
// increasing, in-range retained rows. Invalid added means zero-filled rows.
// Returns false without mutation for unsupported layouts.
bool try_compact_append_rows_(
    Tensor& src,
    const Tensor& indices,
    const Tensor& added,
    std::size_t added_rows);

// Exact order statistics over a Float32 array, restricted to the rows `mask`
// selects (a Bool array of the same length, or an invalid tensor for "all
// rows"). Both are the device form of sorting a masked copy and taking the
// front of it. Histogram thresholds stay on the GPU instead of downloading
// histogram bins; only the selected scalar/count crosses to the host.
//
// `rank` is 1-based: select_nth_value writes the exact `rank`-th value in the
// requested direction and returns false when nothing qualifies.
bool select_nth_value(
    const Tensor& values,
    const Tensor& mask,
    std::uint32_t rank,
    bool descending,
    float* value);

// Device form of "sort `values` descending, keep the front `count` indices".
// Returns Int32 row indices of the `count` selected rows; when the mask
// selects fewer than `count` rows the result is that shorter prefix, so the
// caller never needs a separate count. `emitted` receives the number of rows
// the emit pass actually wrote.
Tensor select_topk_indices(
    const Tensor& values,
    const Tensor& mask,
    std::uint32_t count,
    bool descending,
    std::uint32_t* emitted = nullptr);
// The default tie rule favors lower row indices. CUDA Gumbel sampling uses
// descending (score, row) keys and needs the opposite tie rule at the cutoff.
enum class IndexTieBreak { smallest_first, largest_first };
Tensor select_topk_indices(
    const Tensor& values, const Tensor& mask, std::uint32_t count, bool descending,
    IndexTieBreak ties, std::uint32_t* emitted = nullptr);

} // namespace vulkan
} // namespace photara_tensor
