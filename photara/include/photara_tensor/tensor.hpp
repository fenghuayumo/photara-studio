#pragma once

#include "core/cuda_half_api.hpp"
#include "core/tensor_fwd.hpp"
#include "photara_tensor/kernels.hpp"
#include "photara_tensor/random.hpp"
#include "photara_tensor/stream.hpp"
#include "vulkan/ops.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <format>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

namespace tinytensor {
constexpr DataType promote_dtypes(DataType a, DataType b) {
    return std::max(a, b);
}
enum class BoundaryMode : uint8_t { Assert, Clamp, Wrap };
enum class ScatterMode : uint8_t { None, Add, Multiply, Max, Min };
enum class LoadOp : uint8_t {
    Empty,
    Const,
    Arange,
    Random,
    Eye,
    FromCPU,
    FromCUDA,
    Normal,
    Randint,
    Bernoulli,
    Multinomial
};
enum class ReduceOp : uint8_t {
    Sum,
    Mean,
    Max,
    Min,
    Prod,
    Any,
    All,
    Std,
    Var,
    Argmax,
    Argmin,
    CountNonzero,
    Norm
};

class TensorShape {
    std::vector<size_t> dimensions_;
    size_t count_{1};

  public:
    TensorShape() = default;
    explicit TensorShape(std::span<const size_t> dims) : dimensions_(dims.begin(), dims.end()) {
        for (auto n : dims) {
            if (n && count_ > SIZE_MAX / n)
                throw std::overflow_error("tensor shape size overflow");
            count_ *= n;
        }
    }
    explicit TensorShape(const std::vector<size_t>& dims) : TensorShape(std::span(dims)) {
    }
    TensorShape(std::initializer_list<size_t> dims) : TensorShape(std::span(dims)) {
    }
    size_t elements() const {
        return count_;
    }
    size_t rank() const {
        return dimensions_.size();
    }
    size_t operator[](size_t d) const {
        return dimensions_.at(d);
    }
    const auto& dims() const {
        return dimensions_;
    }
    bool operator==(const TensorShape&) const = default;
    std::vector<size_t> strides() const {
        std::vector<size_t> steps(rank());
        size_t product = 1;
        for (size_t d = rank(); d-- > 0;) {
            steps[d] = product;
            product *= dimensions_[d];
        }
        return steps;
    }
    std::string str() const;
};
struct LoadArgs {
    TensorShape shape;
    Device device = Device::CUDA;
    DataType dtype = DataType::Float32;
    bool use_pinned = true;
    std::variant<
        std::monostate,
        float,
        std::tuple<float, float, float>,
        std::pair<float, float>,
        std::pair<int, int>,
        void*,
        std::pair<void*, bool>>
        args;
};
struct ReduceArgs {
    std::vector<int> axes;
    bool keepdim{};
    bool unbiased{true};
    std::variant<std::monostate, float> args;
};
class TensorError : public std::runtime_error {
    std::string tensor_info_;

  public:
    TensorError(const std::string&, const Tensor* tensor = nullptr);
    const std::string& tensor_info() const {
        return tensor_info_;
    }
};
struct StorageMeta {
    std::string external_kind;
    std::shared_ptr<void> external_owner;
    std::atomic<uint64_t> generation{};
};
class Tensor {
    friend class vulkan::TensorStorage;
    struct TensorState {
        size_t capacity{}, logical_size{};
        cudaStream_t stream{};
        std::string name;
        bool tracked{};
    };
    TensorShape shape_;
    std::vector<size_t> strides_;
    std::shared_ptr<void> data_owner_;
    mutable std::shared_ptr<StorageMeta> storage_meta_;
    std::shared_ptr<TensorState> state_ = std::make_shared<TensorState>();
    void* data_{};
    size_t storage_offset_{}, id_{};
    uint64_t view_generation_snapshot_{};
    DataType dtype_ = DataType::Float32;
    Device device_ = Device::CPU;
    bool is_view_{}, is_contiguous_{true};
    static std::atomic<size_t> next_id_;
    enum class StorageAccountingKind : uint8_t { CudaDirect, VulkanExternal };
    static size_t storage_allocation_bytes(const TensorShape&, size_t, DataType);
    static void record_storage_allocation(StorageAccountingKind, size_t);
    static void record_storage_deallocation(StorageAccountingKind, size_t);
    void swap_storage(Tensor&) noexcept;
    void init_storage_meta() {
        storage_meta_ = std::make_shared<StorageMeta>();
    }
    bool has_external_storage() const {
        return storage_meta_ && bool(storage_meta_->external_owner);
    }
    void bump_storage_generation() {
        if (storage_meta_)
            ++storage_meta_->generation;
    }
    void assert_view_not_stale() const {
        if (is_view_ && storage_meta_ && storage_meta_->generation != view_generation_snapshot_)
            throw TensorError("tensor view refers to resized storage");
    }
    void propagate_view_meta(Tensor& view) const {
        if (!storage_meta_)
            storage_meta_ = std::make_shared<StorageMeta>();
        view.storage_meta_ = storage_meta_;
        view.view_generation_snapshot_ = storage_meta_->generation.load();
        view.set_stream(stream());
    }
    int resolve_dim(int dim) const {
        return dim < 0 ? dim + int(ndim()) : dim;
    }
    Tensor strided_view(TensorShape, std::vector<size_t>, size_t) const;
    Tensor create_view(const TensorShape& target) const {
        return is_contiguous() ? strided_view(target, target.strides(), 0)
                               : contiguous().create_view(target);
    }
    std::vector<size_t> resolve_dims(std::span<const int>) const;
    Tensor pointwise(vulkan::ElementwiseOp, const Tensor* rhs = nullptr, float scalar = 0) const;
    std::pair<Tensor, Tensor> _broadcasted(const Tensor&, bool match_dtype = true) const;
    void validate_binary_op(const Tensor& rhs, bool equal, bool colocated) const {
        if (!is_valid() || !rhs.is_valid() || (colocated && device() != rhs.device()) ||
            (equal && shape() != rhs.shape()))
            throw TensorError("incompatible pointwise operands");
        const size_t common = std::min(ndim(), rhs.ndim());
        for (size_t i = 1; i <= common; ++i) {
            size_t a = size(ndim() - i), b = rhs.size(rhs.ndim() - i);
            if (a != b && a != 1 && b != 1)
                throw TensorError("incompatible broadcast dimensions");
        }
    }

  public:
    Tensor() = default;
    Tensor(void* data, TensorShape shape, Device device, DataType dtype);
    Tensor(const Tensor& other);
    Tensor& operator=(const Tensor& other);
    Tensor(Tensor&& other) noexcept;
    Tensor& operator=(Tensor&& other);
    ~Tensor();
    static Tensor load(LoadOp op, const LoadArgs& args);
    Tensor reduce(ReduceOp op, const ReduceArgs& args = {}) const;
    Tensor ternary(const Tensor& b, const Tensor& c) const;
    static Tensor empty(
        TensorShape shape,
        Device device = Device::CUDA,
        DataType dtype = DataType::Float32,
        bool use_pinned = true);
    static Tensor empty_unpinned(TensorShape shape, DataType dtype = DataType::Float32);
    static Tensor zeros(
        TensorShape shape,
        Device device = Device::CUDA,
        DataType dtype = DataType::Float32);
    static Tensor zeros_direct(
        TensorShape shape,
        size_t capacity,
        Device device = Device::CUDA,
        DataType dtype = DataType::Float32);
    static Tensor ones(
        TensorShape shape,
        Device device = Device::CUDA,
        DataType dtype = DataType::Float32);
    static Tensor full(
        TensorShape shape,
        float value,
        Device device = Device::CUDA,
        DataType dtype = DataType::Float32);
    static Tensor full_bool(TensorShape shape, bool value, Device device = Device::CUDA);
    static Tensor zeros_bool(TensorShape shape, Device device = Device::CUDA);
    static Tensor ones_bool(TensorShape shape, Device device = Device::CUDA);
    static Tensor rand(
        TensorShape shape,
        Device device = Device::CUDA,
        DataType dtype = DataType::Float32);
    static Tensor randn(
        TensorShape shape,
        Device device = Device::CUDA,
        DataType dtype = DataType::Float32);
    static Tensor uniform(
        TensorShape shape,
        float low = 0.0f,
        float high = 1.0f,
        Device device = Device::CUDA,
        DataType dtype = DataType::Float32);
    static Tensor normal(
        TensorShape shape,
        float mean = 0.0f,
        float std = 1.0f,
        Device device = Device::CUDA,
        DataType dtype = DataType::Float32);
    static Tensor randint(
        TensorShape shape,
        int low,
        int high,
        Device device = Device::CUDA,
        DataType dtype = DataType::Int32);
    static Tensor bernoulli(
        TensorShape shape,
        float p = 0.5f,
        Device device = Device::CUDA,
        DataType dtype = DataType::Float32);
    static Tensor multinomial(const Tensor& weights, int num_samples, bool replacement = false);
    static Tensor arange(float end);
    static Tensor arange(float start, float end, float step = 1.0f);
    static Tensor linspace(float start, float end, size_t steps, Device device = Device::CUDA);
    static Tensor eye(size_t n, Device device = Device::CUDA);
    static Tensor eye(size_t m, size_t n, Device device = Device::CUDA);
    static Tensor diag(const Tensor& diagonal);
    static Tensor from_external_owner(
        void* data,
        TensorShape shape,
        Device device,
        DataType dtype,
        std::shared_ptr<void> owner,
        size_t capacity = 0,
        cudaStream_t stream = nullptr,
        std::string external_kind = {});
    static Tensor from_vector(
        const std::vector<float>& data,
        TensorShape shape,
        Device device = Device::CUDA);
    static Tensor from_vector(
        const std::vector<int>& data,
        TensorShape shape,
        Device device = Device::CUDA);
    static Tensor from_vector(
        const std::vector<bool>& data,
        TensorShape shape,
        Device device = Device::CUDA);
    static Tensor cat(const std::vector<Tensor>& tensors, int dim = 0);
    static Tensor stack(const std::vector<Tensor>& tensors, int dim = 0);
    static Tensor where(const Tensor& condition, const Tensor& x, const Tensor& y);
    static void trim_memory_pool();
    static void shutdown_memory_pool();
    static void set_memory_pool_iteration(int iteration);
    static void print_memory_pool_stats();
    void set_bool(std::initializer_list<size_t> indices, bool value);
    bool get_bool(std::initializer_list<size_t> indices) const;
    void set_bool(std::span<const size_t> indices, bool value);
    bool get_bool(std::span<const size_t> indices) const;
    void relabel_allocation_for_profiler();
    static std::string storage_memory_summary();
    static void log_storage_memory(std::string_view label = {});
    void reserve(size_t new_capacity);
    Tensor clone() const;
    Tensor contiguous() const;
    Tensor to(Device device, cudaStream_t stream = nullptr) const;
    Tensor to(DataType dtype) const;
    Tensor reshape(std::span<const int> sizes) const;
    Tensor reshape(TensorShape new_shape) const;
    Tensor squeeze(std::optional<int> dim = std::nullopt) const;
    Tensor squeeze(int dim) const;
    Tensor unsqueeze(int dim) const;
    Tensor expand(std::span<const int> sizes) const;
    Tensor expand(const TensorShape& target_shape) const;
    Tensor flatten(int start_dim = 0, int end_dim = -1) const;
    Tensor permute(std::span<const int> axes) const;
    Tensor transpose(int dim1 = -2, int dim2 = -1) const;
    Tensor t() const;
    Tensor slice(std::span<const std::pair<int, int>> ranges) const;
    Tensor slice(size_t dim, size_t start, size_t end) const;
    Tensor cat(const Tensor& other, int dim = 0) const;
    Tensor broadcast_to(const TensorShape& target_shape) const;
    bool can_broadcast_to(const TensorShape& target) const;
    TensorShape broadcast_shape(const TensorShape& other) const;
    Tensor normalize(int dim = -1, float eps = 1e-12f) const;
    Tensor logit(float eps = 1e-7f) const;
    Tensor eq(const Tensor& other) const;
    Tensor ne(const Tensor& other) const;
    Tensor lt(const Tensor& other) const;
    Tensor le(const Tensor& other) const;
    Tensor gt(const Tensor& other) const;
    Tensor ge(const Tensor& other) const;
    Tensor logical_not() const;
    Tensor logical_and(const Tensor& other) const;
    Tensor logical_or(const Tensor& other) const;
    Tensor logical_xor(const Tensor& other) const;
    Tensor cumsum(int dim = 0) const;
    float norm(float p = 2.0f) const;
    Tensor norm(float p, std::span<const int> dims, bool keepdim = false) const;
    float item() const;
    size_t count_nonzero() const;
    Tensor clamp(float min_val, float max_val) const;
    Tensor& clamp_(float min_val, float max_val);
    Tensor& clamp_min_(float min);
    Tensor& clamp_max_(float max);
    Tensor mm(const Tensor& other) const;
    Tensor bmm(const Tensor& other) const;
    Tensor matmul(const Tensor& other) const;
    Tensor dot(const Tensor& other) const;
    Tensor conv1x1(const Tensor& weight) const;
    Tensor conv1x1(const Tensor& weight, const Tensor& bias) const;
    Tensor max_pool2d(int kernel_size, int stride = -1, int padding = 0) const;
    Tensor adaptive_avg_pool2d(int output_h, int output_w) const;
    Tensor linear(const Tensor& weight) const;
    Tensor linear(const Tensor& weight, const Tensor& bias) const;
    Tensor conv1x1_bias_relu(const Tensor& weight, const Tensor& bias) const;
    Tensor linear_bias_relu(const Tensor& weight, const Tensor& bias) const;
    void conv1x1_bias_out(const Tensor& weight, const Tensor& bias, Tensor& output) const;
    void conv1x1_bias_relu_out(const Tensor& weight, const Tensor& bias, Tensor& output) const;
    void relu_out(Tensor& output) const;
    void max_pool2d_out(int kernel_size, int stride, int padding, Tensor& output) const;
    void adaptive_avg_pool2d_out(int output_h, int output_w, Tensor& output) const;
    void linear_bias_relu_out(const Tensor& weight, const Tensor& bias, Tensor& output) const;
    void linear_out(const Tensor& weight, const Tensor& bias, Tensor& output) const;
    Tensor masked_select(const Tensor& mask) const;
    Tensor& masked_fill_(const Tensor& mask, float value);
    Tensor masked_fill(const Tensor& mask, float value) const;
    Tensor index_select(int dim, const Tensor& indices) const;
    Tensor gather(int dim, const Tensor& indices) const;
    Tensor take(const Tensor& indices) const;
    Tensor& append_gather(const Tensor& indices);
    Tensor& append_zeros(size_t n_rows);
    Tensor nonzero() const;
    std::vector<Tensor> nonzero_split() const;
    Tensor& scatter_(
        int dim,
        const Tensor& indices,
        const Tensor& src,
        ScatterMode mode = ScatterMode::None);
    Tensor& scatter_(
        int dim,
        const Tensor& indices,
        float value,
        ScatterMode mode = ScatterMode::None);
    Tensor& index_fill_(int dim, const Tensor& indices, float value);
    Tensor& index_copy_(int dim, const Tensor& indices, const Tensor& src);
    Tensor& index_add_(int dim, const Tensor& indices, const Tensor& src);
    Tensor& index_put_(const Tensor& indices, const Tensor& values);
    Tensor& index_put_(const std::vector<Tensor>& indices, const Tensor& values);
    Tensor index_select(int dim, const Tensor& indices, BoundaryMode mode) const;
    void index_select_into(Tensor& out, int dim, const Tensor& indices, BoundaryMode mode) const;
    Tensor gather(int dim, const Tensor& indices, BoundaryMode mode) const;
    TensorIndexer operator[](const Tensor& indices);
    TensorIndexer operator[](const std::vector<Tensor>& indices);
    MaskedTensorProxy operator[](const Tensor& mask) const;
    float& at(std::initializer_list<size_t> indices);
    float at(std::initializer_list<size_t> indices) const;
    Tensor cdist(const Tensor& other, float p = 2.0f) const;
    std::pair<Tensor, Tensor> min_with_indices(int dim = -1, bool keepdim = false) const;
    std::pair<Tensor, Tensor> max_with_indices(int dim = -1, bool keepdim = false) const;
    std::pair<Tensor, Tensor> sort(int dim = -1, bool descending = false) const;
    bool any_scalar() const;
    bool all_scalar() const;
    Tensor operator~() const;
    Tensor operator|(const Tensor& other) const;
    Tensor& zero_();
    Tensor& fill_(float value);
    Tensor& fill_(float value, cudaStream_t stream);
    Tensor& copy_from(const Tensor& other);
    Tensor& uniform_(float low = 0.0f, float high = 1.0f);
    Tensor& normal_(float mean = 0.0f, float std = 1.0f);
    std::optional<Tensor> try_reshape(TensorShape shape) const;
    static std::vector<Tensor> split_batch(const Tensor& tensor, size_t batch_size);
    Tensor& assert_shape(TensorShape expected, const std::string& msg = "");
    Tensor& assert_device(Device expected);
    Tensor& assert_dtype(DataType expected);
    Tensor& assert_finite();
    bool has_nan() const;
    bool has_inf() const;
    bool all_close(const Tensor& other, float rtol = 1e-5f, float atol = 1e-8f) const;
    std::string str() const;
    std::vector<float> to_vector() const;
    std::vector<uint8_t> to_vector_uint8() const;
    std::vector<int64_t> to_vector_int64() const;
    std::vector<int> to_vector_int() const;
    std::vector<bool> to_vector_bool() const;
    std::vector<float> debug_values(size_t max_values = 100) const;
    void dump_diagnostic(const std::string& filename) const;
    void log_info(const std::string& name = "") const;
    void print_formatted(const std::string& name = "", size_t max_per_dim = 10) const;
    void print_1d(size_t max_elem = 10) const;
    void print_2d(size_t max_per_dim = 10) const;
    static Tensor from_blob(void* p, TensorShape s, Device d, DataType type) {
        return Tensor(p, std::move(s), d, type);
    }
    template <class T>
    static Tensor from_vector(
        std::initializer_list<T> values,
        TensorShape s,
        Device d = Device::CUDA) {
        return from_vector(std::vector<T>(values), std::move(s), d);
    }
    static Tensor zeros_like(const Tensor& t) {
        return full_like(t, 0);
    }
    static Tensor ones_like(const Tensor& t) {
        return full_like(t, 1);
    }
    static Tensor ones_like(const Tensor& t, DataType type) {
        return ones(t.shape(), t.device(), type);
    }
    static Tensor full_like(const Tensor& t, float x) {
        return full(t.shape(), x, t.device(), t.dtype());
    }
    static Tensor empty_like(const Tensor& t) {
        return empty(t.shape(), t.device(), t.dtype());
    }
    static Tensor rand_like(const Tensor& t) {
        return rand(t.shape(), t.device(), t.dtype());
    }
    static Tensor randn_like(const Tensor& t) {
        return randn(t.shape(), t.device(), t.dtype());
    }
    static void manual_seed(uint64_t s) {
        ::photara::tensor::manual_seed(s);
    }

    const TensorShape& shape() const {
        return shape_;
    }
    size_t size(size_t axis) const {
        return is_valid() ? shape_[axis] : 0;
    }
    size_t ndim() const {
        return is_valid() ? shape_.rank() : 0;
    }
    size_t numel() const {
        return is_valid() ? shape_.elements() : 0;
    }
    size_t bytes() const {
        return dtype_size(dtype_) * numel();
    }
    size_t capacity() const {
        return state_->capacity;
    }
    size_t logical_size() const {
        return state_->logical_size;
    }
    DataType dtype() const {
        return dtype_;
    }
    Device device() const {
        return device_;
    }
    bool is_valid() const {
        return is_view_ || data_owner_.use_count() != 0;
    }
    bool is_view() const {
        return is_view_;
    }
    bool owns_memory() const {
        return !is_view_ && bool(data_owner_);
    }
    bool is_empty() const {
        return !numel();
    }
    bool is_contiguous() const {
        return is_contiguous_;
    }
    size_t stride(size_t d) const {
        return strides_.at(d);
    }
    const auto& strides() const {
        return strides_;
    }
    size_t storage_offset() const {
        return storage_offset_;
    }
    const void* storage_ptr() const {
        assert_view_not_stale();
        return data_;
    }
    void* storage_ptr() {
        return const_cast<void*>(std::as_const(*this).storage_ptr());
    }
    std::weak_ptr<void> storage_lifetime() const noexcept {
        return data_owner_;
    }
    std::shared_ptr<void> external_storage_owner() const {
        return storage_meta_ ? storage_meta_->external_owner : nullptr;
    }
    std::string external_storage_kind() const {
        return storage_meta_ ? storage_meta_->external_kind : "";
    }
    bool is_external_storage() const {
        return has_external_storage();
    }
    const void* data_ptr() const {
        if (device_ == Device::Vulkan)
            throw TensorError("Vulkan tensor requires a buffer view");
        auto base = static_cast<const std::byte*>(storage_ptr());
        return base ? base + dtype_size(dtype_) * storage_offset_ : nullptr;
    }
    void* data_ptr() {
        return const_cast<void*>(std::as_const(*this).data_ptr());
    }
    template <class T> T* ptr() {
        return static_cast<T*>(data_ptr());
    }
    template <class T> const T* ptr() const {
        return static_cast<const T*>(data_ptr());
    }
    template <class T> T item() const {
        if (numel() != 1)
            throw TensorError("expected a scalar");
        constexpr DataType type = std::is_same_v<T, float>     ? DataType::Float32
                                  : std::is_same_v<T, int32_t> ? DataType::Int32
                                  : std::is_same_v<T, int64_t> ? DataType::Int64
                                  : std::is_same_v<T, __half>  ? DataType::Float16
                                                               : DataType::UInt8;
        if (type != dtype() && !(type == DataType::UInt8 && dtype() == DataType::Bool))
            throw TensorError("scalar type mismatch");
        if (device() != Device::CPU)
            return cpu().item<T>();
        if constexpr (std::is_same_v<T, bool>)
            return *ptr<uint8_t>() != 0;
        else
            return *ptr<T>();
    }
    cudaStream_t stream() const {
        return state_->stream;
    }
    void set_stream(cudaStream_t s) {
        state_->stream = s;
    }
    size_t debug_id() const {
        return id_;
    }
    bool is_tracked() const {
        return state_->tracked;
    }
    Tensor& set_tracked(bool value = true) {
        state_->tracked = value;
        return *this;
    }
    Tensor& track() {
        return set_tracked();
    }
    Tensor& untrack() {
        return set_tracked(false);
    }
    const std::string& name() const {
        return state_->name;
    }
    Tensor& set_name(std::string value) {
        state_->name = std::move(value);
        relabel_allocation_for_profiler();
        return *this;
    }
    Tensor cpu() const {
        return to(Device::CPU);
    }
    Tensor cuda() const {
        return to(Device::CUDA);
    }
    Tensor vulkan() const {
        return to(Device::Vulkan);
    }
    Tensor view(TensorShape s) const {
        return reshape(std::move(s));
    }
    Tensor view(std::span<const int> dims) const {
        return reshape(dims);
    }
    Tensor view(std::initializer_list<int> dims) const {
        return reshape(std::span(dims));
    }
    Tensor reshape(std::initializer_list<int> dims) const {
        return reshape(std::span(dims));
    }
    Tensor expand(std::initializer_list<int> dims) const {
        return expand(std::span(dims));
    }
    Tensor permute(std::initializer_list<int> dims) const {
        return permute(std::span(dims));
    }
    Tensor slice(std::initializer_list<std::pair<int, int>> dims) const {
        return slice(std::span(dims));
    }
    Tensor norm(float p, std::initializer_list<int> axes, bool keep = false) const {
        return norm(p, std::span(axes), keep);
    }
    Tensor norm(float p, int axis, bool keep = false) const {
        return norm(p, std::span(&axis, 1), keep);
    }
    Tensor where(const Tensor& mask, const Tensor& other) const {
        return where(mask, *this, other);
    }
    Tensor clamp_min(float lo) const {
        return clamp(lo, std::numeric_limits<float>::infinity());
    }
    Tensor clamp_max(float hi) const {
        return clamp(-std::numeric_limits<float>::infinity(), hi);
    }
    Tensor& copy_(const Tensor& src) {
        return copy_from(src);
    }
    std::pair<float, float> minmax() const {
        return {min_scalar(), max_scalar()};
    }
    Tensor neg() const {
        return pointwise(vulkan::ElementwiseOp::Neg);
    }
    Tensor abs() const {
        return pointwise(vulkan::ElementwiseOp::Abs);
    }
    Tensor sign() const {
        return pointwise(vulkan::ElementwiseOp::Sign);
    }
    Tensor reciprocal() const {
        return pointwise(vulkan::ElementwiseOp::Reciprocal);
    }
    Tensor exp() const {
        return pointwise(vulkan::ElementwiseOp::Exp);
    }
    Tensor exp2() const {
        return pointwise(vulkan::ElementwiseOp::Exp2);
    }
    Tensor log() const {
        return pointwise(vulkan::ElementwiseOp::Log);
    }
    Tensor log2() const {
        return pointwise(vulkan::ElementwiseOp::Log2);
    }
    Tensor log10() const {
        return pointwise(vulkan::ElementwiseOp::Log10);
    }
    Tensor log1p() const {
        return pointwise(vulkan::ElementwiseOp::Log1p);
    }
    Tensor sqrt() const {
        return pointwise(vulkan::ElementwiseOp::Sqrt);
    }
    Tensor rsqrt() const {
        return pointwise(vulkan::ElementwiseOp::Rsqrt);
    }
    Tensor square() const {
        return pointwise(vulkan::ElementwiseOp::Square);
    }
    Tensor sin() const {
        return pointwise(vulkan::ElementwiseOp::Sin);
    }
    Tensor cos() const {
        return pointwise(vulkan::ElementwiseOp::Cos);
    }
    Tensor tan() const {
        return pointwise(vulkan::ElementwiseOp::Tan);
    }
    Tensor asin() const {
        return pointwise(vulkan::ElementwiseOp::Asin);
    }
    Tensor acos() const {
        return pointwise(vulkan::ElementwiseOp::Acos);
    }
    Tensor atan() const {
        return pointwise(vulkan::ElementwiseOp::Atan);
    }
    Tensor sinh() const {
        return pointwise(vulkan::ElementwiseOp::Sinh);
    }
    Tensor cosh() const {
        return pointwise(vulkan::ElementwiseOp::Cosh);
    }
    Tensor tanh() const {
        return pointwise(vulkan::ElementwiseOp::Tanh);
    }
    Tensor sigmoid() const {
        return pointwise(vulkan::ElementwiseOp::Sigmoid);
    }
    Tensor relu() const {
        return pointwise(vulkan::ElementwiseOp::Relu);
    }
    Tensor gelu() const {
        return pointwise(vulkan::ElementwiseOp::Gelu);
    }
    Tensor swish() const {
        return pointwise(vulkan::ElementwiseOp::Swish);
    }
    Tensor floor() const {
        return pointwise(vulkan::ElementwiseOp::Floor);
    }
    Tensor ceil() const {
        return pointwise(vulkan::ElementwiseOp::Ceil);
    }
    Tensor round() const {
        return pointwise(vulkan::ElementwiseOp::Round);
    }
    Tensor trunc() const {
        return pointwise(vulkan::ElementwiseOp::Trunc);
    }
    Tensor isnan() const {
        return pointwise(vulkan::ElementwiseOp::IsNan);
    }
    Tensor isinf() const {
        return pointwise(vulkan::ElementwiseOp::IsInf);
    }
    Tensor isfinite() const {
        return pointwise(vulkan::ElementwiseOp::IsFinite);
    }
    Tensor add(float x) const {
        return pointwise(vulkan::ElementwiseOp::Add, nullptr, x);
    }
    Tensor add(const Tensor& x) const {
        return pointwise(vulkan::ElementwiseOp::Add, &x);
    }
    Tensor sub(float x) const {
        return pointwise(vulkan::ElementwiseOp::Sub, nullptr, x);
    }
    Tensor sub(const Tensor& x) const {
        return pointwise(vulkan::ElementwiseOp::Sub, &x);
    }
    Tensor mul(float x) const {
        return pointwise(vulkan::ElementwiseOp::Mul, nullptr, x);
    }
    Tensor mul(const Tensor& x) const {
        return pointwise(vulkan::ElementwiseOp::Mul, &x);
    }
    Tensor div(float x) const {
        return pointwise(vulkan::ElementwiseOp::Div, nullptr, x);
    }
    Tensor div(const Tensor& x) const {
        return pointwise(vulkan::ElementwiseOp::Div, &x);
    }
    Tensor pow(float x) const {
        return pointwise(vulkan::ElementwiseOp::Pow, nullptr, x);
    }
    Tensor pow(const Tensor& x) const {
        return pointwise(vulkan::ElementwiseOp::Pow, &x);
    }
    Tensor mod(float x) const {
        return pointwise(vulkan::ElementwiseOp::Mod, nullptr, x);
    }
    Tensor mod(const Tensor& x) const {
        return pointwise(vulkan::ElementwiseOp::Mod, &x);
    }
    Tensor maximum(float x) const {
        return pointwise(vulkan::ElementwiseOp::Maximum, nullptr, x);
    }
    Tensor maximum(const Tensor& x) const {
        return pointwise(vulkan::ElementwiseOp::Maximum, &x);
    }
    Tensor minimum(float x) const {
        return pointwise(vulkan::ElementwiseOp::Minimum, nullptr, x);
    }
    Tensor minimum(const Tensor& x) const {
        return pointwise(vulkan::ElementwiseOp::Minimum, &x);
    }
    Tensor eq(float x) const {
        return pointwise(vulkan::ElementwiseOp::Eq, nullptr, x);
    }
    Tensor ne(float x) const {
        return pointwise(vulkan::ElementwiseOp::Ne, nullptr, x);
    }
    Tensor lt(float x) const {
        return pointwise(vulkan::ElementwiseOp::Lt, nullptr, x);
    }
    Tensor le(float x) const {
        return pointwise(vulkan::ElementwiseOp::Le, nullptr, x);
    }
    Tensor gt(float x) const {
        return pointwise(vulkan::ElementwiseOp::Gt, nullptr, x);
    }
    Tensor ge(float x) const {
        return pointwise(vulkan::ElementwiseOp::Ge, nullptr, x);
    }
    template <class T> Tensor operator+(const T& x) const {
        return add(x);
    }
    template <class T> Tensor operator-(const T& x) const {
        return sub(x);
    }
    template <class T> Tensor operator*(const T& x) const {
        return mul(x);
    }
    template <class T> Tensor operator/(const T& x) const {
        return div(x);
    }
    template <class T> Tensor operator%(const T& x) const {
        return mod(x);
    }
    template <class T> Tensor operator==(const T& x) const {
        return eq(x);
    }
    template <class T> Tensor operator!=(const T& x) const {
        return ne(x);
    }
    template <class T> Tensor operator<(const T& x) const {
        return lt(x);
    }
    template <class T> Tensor operator<=(const T& x) const {
        return le(x);
    }
    template <class T> Tensor operator>(const T& x) const {
        return gt(x);
    }
    template <class T> Tensor operator>=(const T& x) const {
        return ge(x);
    }
    template <class T> Tensor operator&&(const T& x) const {
        return logical_and(x);
    }
    template <class T> Tensor operator||(const T& x) const {
        return logical_or(x);
    }
    template <class T> Tensor& add_(const T& x) {
        return copy_from(add(x));
    }
    template <class T> Tensor& sub_(const T& x) {
        return copy_from(sub(x));
    }
    template <class T> Tensor& mul_(const T& x) {
        return copy_from(mul(x));
    }
    template <class T> Tensor& div_(const T& x) {
        return copy_from(div(x));
    }
    Tensor sum(std::span<const int> axes = {}, bool keep = false) const {
        return reduce(ReduceOp::Sum, {{axes.begin(), axes.end()}, keep});
    }
    Tensor sum(int axis, bool keep = false) const {
        return sum(std::span(&axis, 1), keep);
    }
    Tensor sum(std::initializer_list<int> axes, bool keep = false) const {
        return sum(std::span(axes), keep);
    }
    Tensor mean(std::span<const int> axes = {}, bool keep = false) const {
        return reduce(ReduceOp::Mean, {{axes.begin(), axes.end()}, keep});
    }
    Tensor mean(int axis, bool keep = false) const {
        return mean(std::span(&axis, 1), keep);
    }
    Tensor mean(std::initializer_list<int> axes, bool keep = false) const {
        return mean(std::span(axes), keep);
    }
    Tensor max(std::span<const int> axes = {}, bool keep = false) const {
        return reduce(ReduceOp::Max, {{axes.begin(), axes.end()}, keep});
    }
    Tensor max(int axis, bool keep = false) const {
        return max(std::span(&axis, 1), keep);
    }
    Tensor max(std::initializer_list<int> axes, bool keep = false) const {
        return max(std::span(axes), keep);
    }
    Tensor min(std::span<const int> axes = {}, bool keep = false) const {
        return reduce(ReduceOp::Min, {{axes.begin(), axes.end()}, keep});
    }
    Tensor min(int axis, bool keep = false) const {
        return min(std::span(&axis, 1), keep);
    }
    Tensor min(std::initializer_list<int> axes, bool keep = false) const {
        return min(std::span(axes), keep);
    }
    Tensor prod(std::span<const int> axes = {}, bool keep = false) const {
        return reduce(ReduceOp::Prod, {{axes.begin(), axes.end()}, keep});
    }
    Tensor prod(int axis, bool keep = false) const {
        return prod(std::span(&axis, 1), keep);
    }
    Tensor prod(std::initializer_list<int> axes, bool keep = false) const {
        return prod(std::span(axes), keep);
    }
    Tensor any(std::span<const int> axes = {}, bool keep = false) const {
        return reduce(ReduceOp::Any, {{axes.begin(), axes.end()}, keep});
    }
    Tensor any(int axis, bool keep = false) const {
        return any(std::span(&axis, 1), keep);
    }
    Tensor any(std::initializer_list<int> axes, bool keep = false) const {
        return any(std::span(axes), keep);
    }
    Tensor all(std::span<const int> axes = {}, bool keep = false) const {
        return reduce(ReduceOp::All, {{axes.begin(), axes.end()}, keep});
    }
    Tensor all(int axis, bool keep = false) const {
        return all(std::span(&axis, 1), keep);
    }
    Tensor all(std::initializer_list<int> axes, bool keep = false) const {
        return all(std::span(axes), keep);
    }
    Tensor std(std::span<const int> axes = {}, bool keep = false, bool unbiased = true) const {
        return reduce(ReduceOp::Std, {{axes.begin(), axes.end()}, keep, unbiased});
    }
    Tensor std(int axis, bool keep = false, bool unbiased = true) const {
        return std(std::span(&axis, 1), keep, unbiased);
    }
    Tensor std(std::initializer_list<int> axes, bool keep = false, bool unbiased = true) const {
        return std(std::span(axes), keep, unbiased);
    }
    Tensor var(std::span<const int> axes = {}, bool keep = false, bool unbiased = true) const {
        return reduce(ReduceOp::Var, {{axes.begin(), axes.end()}, keep, unbiased});
    }
    Tensor var(int axis, bool keep = false, bool unbiased = true) const {
        return var(std::span(&axis, 1), keep, unbiased);
    }
    Tensor var(std::initializer_list<int> axes, bool keep = false, bool unbiased = true) const {
        return var(std::span(axes), keep, unbiased);
    }
    Tensor argmax(std::span<const int> axes = {}, bool keep = false) const {
        return reduce(ReduceOp::Argmax, {{axes.begin(), axes.end()}, keep});
    }
    Tensor argmax(int axis, bool keep = false) const {
        return argmax(std::span(&axis, 1), keep);
    }
    Tensor argmax(std::initializer_list<int> axes, bool keep = false) const {
        return argmax(std::span(axes), keep);
    }
    Tensor argmin(std::span<const int> axes = {}, bool keep = false) const {
        return reduce(ReduceOp::Argmin, {{axes.begin(), axes.end()}, keep});
    }
    Tensor argmin(int axis, bool keep = false) const {
        return argmin(std::span(&axis, 1), keep);
    }
    Tensor argmin(std::initializer_list<int> axes, bool keep = false) const {
        return argmin(std::span(axes), keep);
    }
    float sum_scalar() const {
        return sum().item();
    }
    float mean_scalar() const {
        return mean().item();
    }
    float max_scalar() const {
        return max().item();
    }
    float min_scalar() const {
        return min().item();
    }
    float std_scalar(bool unbiased = true) const {
        return std({}, false, unbiased).item();
    }
    float var_scalar(bool unbiased = true) const {
        return var({}, false, unbiased).item();
    }
    Tensor operator-() const {
        return neg();
    }
    Tensor operator!() const {
        return logical_not();
    }
};
class TensorIndexer {
    Tensor* tensor_;
    std::vector<Tensor> indices_;

  public:
    TensorIndexer(Tensor* t, std::vector<Tensor> list) : tensor_(t), indices_(std::move(list)) {
    }
    void operator=(float);
    void operator=(const Tensor&);
    operator Tensor() const;
};
class MaskedTensorProxy {
    const Tensor* tensor_;
    Tensor mask_;

  public:
    MaskedTensorProxy(const Tensor* t, Tensor mask) : tensor_(t), mask_(std::move(mask)) {
    }
    void operator=(float);
    void operator=(const Tensor&);
    operator Tensor() const;
};
struct MemoryInfo {
    size_t free_bytes{}, total_bytes{}, allocated_bytes{};
    int device_id{-1};
    static MemoryInfo cuda();
    static MemoryInfo cpu();
    void log() const;
};
} // namespace tinytensor
