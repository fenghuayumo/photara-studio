#include "photara_tensor/cuda/ops.hpp"
#include "core/logging.hpp"
#include "photara_tensor/tensor.hpp"
#include <cmath>
#include <fstream>
#include <sstream>
namespace photara_tensor {
namespace {
Tensor cumsum_host(const Tensor& input, int d) {
    if (input.dtype() == DataType::Float16)
        return input.to(DataType::Float32).cumsum(d).to(input.dtype());
    auto out = input.clone();
    if (!input.numel())
        return out;
    size_t step = out.stride(d);
    auto scan = [&]<class T>() {
        auto* p = out.ptr<T>();
        for (size_t i = 0; i < input.numel(); ++i)
            if (i / step % input.size(d))
                p[i] += p[i - step];
    };
    switch (input.dtype()) {
    case DataType::Int64:
        scan.template operator()<int64_t>();
        break;
    case DataType::Int32:
        scan.template operator()<int>();
        break;
    case DataType::Float32:
        scan.template operator()<float>();
        break;
    default:
        scan.template operator()<uint8_t>();
        break;
    }
    return out;
}
} // namespace

namespace {
template <class T> std::vector<T> read(const Tensor& tensor, DataType type) {
    if (!tensor.numel())
        return {};
    auto host = tensor.device() == Device::CPU ? tensor.contiguous() : tensor.cpu();
    auto converted = host.to(type);
    const T* start = converted.ptr<T>();
    return {start, start + tensor.numel()};
}
} // namespace
std::vector<float> Tensor::to_vector() const {
    return read<float>(*this, DataType::Float32);
}
std::vector<int> Tensor::to_vector_int() const {
    return read<int>(*this, DataType::Int32);
}
std::vector<int64_t> Tensor::to_vector_int64() const {
    return read<int64_t>(*this, DataType::Int64);
}
std::vector<uint8_t> Tensor::to_vector_uint8() const {
    return read<uint8_t>(*this, DataType::UInt8);
}
std::vector<bool> Tensor::to_vector_bool() const {
    auto bytes = read<uint8_t>(*this, DataType::Bool);
    return {bytes.begin(), bytes.end()};
}
float Tensor::item() const {
    if (numel() != 1)
        throw TensorError("item requires one element");
    return to_vector().front();
}
std::vector<float> Tensor::debug_values(size_t n) const {
    if (n == 0 || !numel())
        return {};
    return contiguous().reshape({-1}).slice(0, 0, std::min(numel(), n)).to_vector();
}
Tensor Tensor::cat(const Tensor& rhs, int axis) const {
    return cat({*this, rhs}, axis);
}
Tensor Tensor::operator~() const {
    return logical_not();
}
Tensor Tensor::operator|(const Tensor& rhs) const {
    return logical_or(rhs);
}
Tensor& Tensor::clamp_(float lo, float hi) {
    return copy_from(clamp(lo, hi));
}
Tensor& Tensor::clamp_min_(float x) {
    return clamp_(x, std::numeric_limits<float>::infinity());
}
Tensor& Tensor::clamp_max_(float x) {
    return clamp_(-std::numeric_limits<float>::infinity(), x);
}
Tensor Tensor::cumsum(int d) const {
    d = resolve_dim(d);
    if (d < 0 || size_t(d) >= ndim())
        return {};
#ifdef PHOTARA_TENSOR_HAS_VULKAN
    if (device() == Device::Vulkan)
        return vulkan::cumsum(*this, d);
#endif
#ifndef PHOTARA_TENSOR_NO_CUDA
    if (device() == Device::CUDA)
        return cuda::cumsum(*this, d);
#endif
    if (device() != Device::CPU)
        throw TensorError("Tensor backend unavailable");
    return cumsum_host(*this, d);
}
std::string TensorShape::str() const {
    std::string text = "[";
    for (size_t d = 0; d < rank(); ++d) {
        if (d)
            text += ", ";
        text += std::to_string((*this)[d]);
    }
    return text + "]";
}
std::string Tensor::str() const {
    return is_valid() ? std::format(
                            "Tensor({}, {}, {})", shape().str(), dtype_name(dtype()),
                            device_name(device()))
                      : "Tensor(invalid)";
}
TensorError::TensorError(const std::string& message, const Tensor* t)
    : std::runtime_error(message), tensor_info_(t ? t->str() : std::string{}) {
}
void Tensor::log_info(const std::string& name) const {
    photara::core::Logger::instance().info(name, ' ', str());
}
void Tensor::print_formatted(const std::string& name, size_t n) const {
    std::ostringstream line;
    line << name << " " << str();
    for (float v : debug_values(n))
        line << " " << v;
    photara::core::Logger::instance().info(line.str());
}
void Tensor::print_1d(size_t n) const {
    print_formatted(name(), n);
}
void Tensor::print_2d(size_t n) const {
    print_formatted(name(), n * n);
}
void Tensor::dump_diagnostic(const std::string& file) const {
    std::ofstream out(file);
    out << str() << '\n';
    for (auto v : debug_values(64))
        out << v << ' ';
}
std::optional<Tensor> Tensor::try_reshape(TensorShape s) const {
    if (!is_valid() || s.elements() != numel())
        return std::nullopt;
    return reshape(s);
}
std::vector<Tensor> Tensor::split_batch(const Tensor& t, size_t n) {
    if (!n)
        throw std::invalid_argument("batch size must be positive");
    std::vector<Tensor> result;
    if (t.ndim())
        for (size_t i = 0; i < t.size(0); i += n)
            result.push_back(t.slice(0, i, i + std::min(n, t.size(0) - i)));
    return result;
}
Tensor& Tensor::assert_shape(TensorShape s, const std::string& msg) {
    if (shape() != s)
        throw TensorError(msg, this);
    return *this;
}
Tensor& Tensor::assert_device(Device d) {
    if (device() != d)
        throw TensorError("device mismatch", this);
    return *this;
}
Tensor& Tensor::assert_dtype(DataType t) {
    if (dtype() != t)
        throw TensorError("dtype mismatch", this);
    return *this;
}
Tensor& Tensor::assert_finite() {
    if (has_nan() || has_inf())
        throw TensorError("non-finite tensor", this);
    return *this;
}
bool Tensor::has_nan() const {
    return isnan().any_scalar();
}
bool Tensor::has_inf() const {
    return isinf().any_scalar();
}
bool Tensor::all_close(const Tensor& rhs, float rtol, float atol) const {
    if (!is_valid() || !rhs.is_valid() || shape() != rhs.shape())
        return false;
    auto a = to_vector(), b = rhs.to_vector();
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i] != b[i] && !(std::abs(a[i] - b[i]) <= atol + rtol * std::abs(b[i])))
            return false;
    return true;
}
} // namespace photara_tensor
