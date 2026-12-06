#include "photara_tensor/tensor.hpp"
#include "photara_tensor/kernels.hpp"
#include "photara_tensor/device_storage.hpp"
#include "photara_tensor/host_storage.hpp"
#include "photara_tensor/random.hpp"
#include "photara_tensor/stream.hpp"
#include <cmath>
#include <random>

namespace tinytensor {
Tensor Tensor::load(LoadOp op, const LoadArgs& a) {
    namespace runtime = ::photara::tensor;
    if (op == LoadOp::FromCPU || op == LoadOp::FromCUDA) {
        Tensor source(
            std::get<void*>(a.args), a.shape, op == LoadOp::FromCPU ? Device::CPU : Device::CUDA,
            a.dtype);
        return source.device() == a.device ? source : source.to(a.device);
    }
    if (op == LoadOp::Multinomial) {
        auto [ptr, replace] = std::get<std::pair<void*, bool>>(a.args);
        return multinomial(*static_cast<const Tensor*>(ptr), int(a.shape.elements()), replace);
    }
    if (op == LoadOp::Arange) {
        auto [first, end, step] = std::get<std::tuple<float, float, float>>(a.args);
        if (!step)
            throw std::invalid_argument("arange requires a nonzero step");
        const auto count = size_t(std::max(0., std::ceil((double(end) - first) / step)));
#ifdef TINYTENSOR_HAS_VULKAN
        if (a.device == Device::Vulkan) {
            auto result = empty({count}, a.device, a.dtype);
            if (count)
                vulkan::arange(result, first, step);
            return result;
        }
#endif
        std::vector<float> numbers(count);
        for (size_t i = 0; i < count; ++i)
            numbers[i] = first + i * step;
        return from_vector(numbers, {count}, a.device).to(a.dtype);
    }
    if (op == LoadOp::Empty) {
#ifdef TINYTENSOR_HAS_VULKAN
        if (a.device == Device::Vulkan)
            return vulkan::TensorStorage::empty(a.shape, a.dtype);
#endif
        auto stream = runtime::current_stream();
        const size_t count = a.shape.elements();
        if (count > SIZE_MAX / dtype_size(a.dtype))
            throw std::bad_array_new_length();
        const size_t bytes = std::max<size_t>(1, count * dtype_size(a.dtype));
        std::shared_ptr<void> storage;
        if (a.device == Device::CPU)
            storage = runtime::host_storage(bytes, stream, a.use_pinned);
        else if (a.device == Device::CUDA) {
            auto address = runtime::allocate_device(bytes, stream);
            if (!address)
                throw std::bad_alloc();
            storage = {address, [stream](void* p) { runtime::release_device(p, stream); }};
        } else
            throw std::runtime_error("Vulkan backend unavailable");
        Tensor out(count ? storage.get() : nullptr, a.shape, a.device, a.dtype);
        out.data_owner_ = std::move(storage);
        out.is_view_ = false;
        out.set_stream(stream);
        return out;
    }
    if (op == LoadOp::Const) {
        auto out = empty(a.shape, a.device, a.dtype, a.use_pinned);
        return out.fill_(std::get<float>(a.args), out.stream());
    }
    if (op == LoadOp::Eye) {
        auto out = zeros(a.shape, a.device, a.dtype);
        const auto rows = a.shape[0], cols = a.shape[1];
#ifdef TINYTENSOR_HAS_VULKAN
        if (a.device == Device::Vulkan)
            vulkan::eye(out, rows, cols);
        else
#endif
            if (a.device == Device::CUDA)
            tensor_ops::launch_eye(out.ptr<float>(), rows, cols, out.stream());
        else
            for (size_t i = 0; i < std::min(rows, cols); ++i)
                out.ptr<float>()[i * cols + i] = 1.f;
        return out;
    }
    const bool integer = op == LoadOp::Randint;
    const auto type = integer ? DataType::Int32 : DataType::Float32;
    auto out = empty(a.shape, a.device, type);
    float lo{}, hi{};
    int first{}, last{};
    if (integer)
        std::tie(first, last) = std::get<std::pair<int, int>>(a.args);
    else if (op == LoadOp::Bernoulli)
        lo = std::get<float>(a.args);
    else
        std::tie(lo, hi) = std::get<std::pair<float, float>>(a.args);
    if (integer && last <= first)
        throw std::invalid_argument("empty randint interval");
    if (a.device == Device::CPU) {
        auto rng = runtime::host_random();
        auto generate = [&](auto distribution, auto* data) {
            for (size_t i = 0; i < out.numel(); ++i)
                data[i] = distribution(rng.engine);
        };
        if (integer)
            generate(std::uniform_int_distribution<int>(first, last - 1), out.ptr<int>());
        else if (op == LoadOp::Normal)
            generate(std::normal_distribution<float>(lo, hi), out.ptr<float>());
        else if (op == LoadOp::Bernoulli)
            generate(std::bernoulli_distribution(lo), out.ptr<float>());
        else
            generate(std::uniform_real_distribution<float>(lo, hi), out.ptr<float>());
    } else if (out.numel()) {
        auto seed = runtime::next_device_seed();
#ifdef TINYTENSOR_HAS_VULKAN
        if (a.device == Device::Vulkan) {
            if (integer)
                vulkan::random_randint(out, first, last, seed);
            else if (op == LoadOp::Normal)
                vulkan::random_normal(out, lo, hi, seed);
            else if (op == LoadOp::Bernoulli)
                vulkan::random_bernoulli(out, lo, seed);
            else
                vulkan::random_uniform(out, lo, hi, seed);
        } else
#endif
            if (integer)
            tensor_ops::launch_randint(
                out.ptr<int>(), out.numel(), first, last, seed, out.stream());
        else if (op == LoadOp::Normal)
            tensor_ops::launch_normal(out.ptr<float>(), out.numel(), lo, hi, seed, out.stream());
        else if (op == LoadOp::Bernoulli)
            tensor_ops::launch_bernoulli(out.ptr<float>(), out.numel(), lo, seed, out.stream());
        else
            tensor_ops::launch_uniform(out.ptr<float>(), out.numel(), lo, hi, seed, out.stream());
    }
    return a.dtype == type ? out : out.to(a.dtype);
}
Tensor Tensor::multinomial(const Tensor& weights, int samples, bool replacement) {
    if (samples < 0 || weights.ndim() != 1 || (!replacement && size_t(samples) > weights.numel()))
        throw std::invalid_argument("invalid multinomial sample count");
    auto probabilities = weights.to(DataType::Float32).contiguous();
#ifdef TINYTENSOR_HAS_VULKAN
    if (weights.device() == Device::Vulkan)
        return vulkan::multinomial(probabilities, samples, replacement);
#endif
    auto out = empty({size_t(samples)}, weights.device(), DataType::Int64);
    if (!samples)
        return out;
    if (weights.device() == Device::CUDA)
        tensor_ops::launch_multinomial(
            probabilities.ptr<float>(), out.ptr<int64_t>(), weights.numel(), samples, replacement,
            ::photara::tensor::next_device_seed(), out.stream());
    else {
        auto values = probabilities.to_vector();
        auto random = ::photara::tensor::host_random();
        std::discrete_distribution<size_t> draw(values.begin(), values.end());
        for (int i = 0; i < samples; ++i) {
            auto k = draw(random.engine);
            out.ptr<int64_t>()[i] = k;
            if (!replacement) {
                values[k] = 0;
                draw = std::discrete_distribution<size_t>(values.begin(), values.end());
            }
        }
    }
    return out;
}
} // namespace tinytensor
