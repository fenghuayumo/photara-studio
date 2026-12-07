#include "photara_tensor/tensor.hpp"
#include "photara_tensor/cuda/ops.hpp"
#include "photara_tensor/vulkan/backend.hpp"
#include "photara_tensor/vulkan/ops.hpp"

#include <array>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(const bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void require_near(const float actual, const float expected, const float eps, const char* message) {
    if (std::abs(actual - expected) > eps) {
        throw std::runtime_error(
            std::string(message) + " actual=" + std::to_string(actual) +
            " expected=" + std::to_string(expected));
    }
}

void require_vector_near(const std::vector<float>& actual, const std::vector<float>& expected,
                         const float eps, const char* message) {
    require(actual.size() == expected.size(), message);
    for (std::size_t i = 0; i < actual.size(); ++i) {
        require_near(actual[i], expected[i], eps, message);
    }
}

void test_cpu_float16_conversion() {
    using namespace photara_tensor;
    const float subnormal = std::ldexp(1.0f, -24);
    const float infinity = std::numeric_limits<float>::infinity();
    const auto input = Tensor::from_vector(
        {0.0f, -0.0f, subnormal, subnormal / 2, 1.0f + std::ldexp(1.0f, -11),
         65504.0f, 65520.0f, -infinity, std::numeric_limits<float>::quiet_NaN()},
        {9}, Device::CPU);
    const auto values = input.to(DataType::Float16).to_vector();
    require(values[0] == 0.0f && !std::signbit(values[0]), "positive half zero");
    require(values[1] == 0.0f && std::signbit(values[1]), "negative half zero");
    require(values[2] == subnormal && values[3] == 0.0f, "half subnormal rounding");
    require(values[4] == 1.0f, "half ties round to even");
    require(values[5] == 65504.0f && values[6] == infinity, "half finite range");
    require(values[7] == -infinity && std::isnan(values[8]), "half special values");
}

void test_creation(photara_tensor::Device device) {
    using namespace photara_tensor;
    require_vector_near(Tensor::arange(3.0f, -1.0f, -2.0f, device).to_vector(),
                        {3.0f, 1.0f}, 0.0f, "arange with a negative step");
    require_vector_near(Tensor::eye(2, 3, device).to_vector(), {1, 0, 0, 0, 1, 0},
                        0.0f, "rectangular identity");
    const auto integer = Tensor::randint({64}, -3, 2, device);
    const auto values = integer.to_vector_int();
    require(integer.dtype() == DataType::Int32 && values.size() == 64,
            "integer sampling dtype and shape");
    require(std::all_of(values.begin(), values.end(), [](int x) { return x >= -3 && x < 2; }),
            "integer sampling interval");
    const float infinity = std::numeric_limits<float>::infinity();
    const auto scores = Tensor::from_vector(
        {0.0f, -0.0f, 0.5f, -0.625f, std::numeric_limits<float>::denorm_min(),
         std::numeric_limits<float>::max(), infinity, -infinity,
         std::numeric_limits<float>::quiet_NaN()}, {9}, device);
    require(scores.isfinite().to_vector_bool() ==
                std::vector<bool>{true, true, true, true, true, true, false, false, false},
            "classify finite values, including fractions and zeros");
    require(scores.isinf().to_vector_bool() ==
                std::vector<bool>{false, false, false, false, false, false, true, true, false},
            "classify signed infinities");
    require(scores.isnan().to_vector_bool() ==
                std::vector<bool>{false, false, false, false, false, false, false, false, true},
            "classify NaN");
}

void test_factory_and_roundtrip() {
    using namespace photara_tensor;
    auto zeros = Tensor::zeros({4, 3}, Device::Vulkan, DataType::Float32);
    require(zeros.device() == Device::Vulkan, "zeros device");
    require(zeros.numel() == 12, "zeros numel");
    const auto zero_values = zeros.to_vector();
    require(zero_values.size() == 12, "zeros download size");
    for (float value : zero_values) {
        require_near(value, 0.0F, 1e-6F, "zeros value");
    }

    const std::vector<float> host{1.F, 2.F, 3.F, 4.F, 5.F, 6.F};
    auto tensor = Tensor::from_vector(host, {2, 3}, Device::Vulkan);
    require(tensor.to_vector() == host, "from_vector roundtrip");
    const auto handles = vulkan::device_handles();
    require(handles.instance != VK_NULL_HANDLE && handles.physical_device != VK_NULL_HANDLE &&
                handles.device != VK_NULL_HANDLE && handles.queue != VK_NULL_HANDLE &&
                handles.queue_family != VK_QUEUE_FAMILY_IGNORED,
            "Vulkan device interop handles");
    const auto view = vulkan::buffer_view(tensor);
    require(view.buffer != VK_NULL_HANDLE && view.offset == 0 && view.bytes == host.size() * 4,
            "Vulkan tensor buffer view");

    auto cloned = tensor.clone();
    require(cloned.to_vector() == host, "clone");

    auto cpu = tensor.to(Device::CPU);
    require(cpu.device() == Device::CPU, "to cpu device");
    require(cpu.to_vector() == host, "to cpu values");
    auto back = cpu.to(Device::Vulkan);
    require(back.to_vector() == host, "cpu->vulkan");
}

void check_cat_index_squeeze(photara_tensor::Device device) {
    using namespace photara_tensor;
    auto a = Tensor::from_vector(std::vector<float>{1.F, 2.F, 3.F}, {1, 3}, device);
    auto b = Tensor::from_vector(std::vector<float>{4.F, 5.F, 6.F}, {1, 3}, device);
    auto cat = Tensor::cat({a, b}, 0);
    require(cat.shape() == TensorShape({2, 3}), "cat shape");
    const auto cat_values = cat.to_vector();
    require(cat_values == std::vector<float>({1.F, 2.F, 3.F, 4.F, 5.F, 6.F}), "cat values");

    auto indices = Tensor::from_vector(std::vector<int>{1, 0}, {2}, device);
    auto selected = cat.index_select(0, indices);
    require(selected.to_vector() == std::vector<float>({4.F, 5.F, 6.F, 1.F, 2.F, 3.F}),
            "index_select");

    auto row = Tensor::from_vector(std::vector<float>{7.F, 8.F, 9.F}, {1, 3}, device);
    auto squeezed = row.squeeze(0);
    require(squeezed.ndim() == 1, "squeeze rank");
    require(squeezed.to_vector() == std::vector<float>({7.F, 8.F, 9.F}), "squeeze values");
}

void check_mask_and_convert(photara_tensor::Device device) {
    using namespace photara_tensor;
    auto mask = Tensor::from_vector(
        std::vector<bool>{true, false, true, false, true}, {5}, device);
    auto inverted = !mask;
    require(inverted.to_vector_bool() == std::vector<bool>({false, true, false, true, false}),
            "logical_not");

    auto other = Tensor::from_vector(
        std::vector<bool>{true, true, false, false, true}, {5}, device);
    auto both = mask.logical_and(other);
    require(both.to_vector_bool() == std::vector<bool>({true, false, false, false, true}),
            "logical_and");

    auto nz = mask.nonzero().squeeze(1).to(DataType::Int32);
    require(nz.to_vector_int() == std::vector<int>({0, 2, 4}), "nonzero");

    auto values = Tensor::from_vector(std::vector<float>{0.F, 1.F, 2.F, 0.F, 4.F}, {5}, device);
    require(values.gt(0.F).to_vector_bool() ==
                std::vector<bool>({false, true, true, false, true}),
            "gt scalar");
}

// The packed RGBA expander is the Vulkan counterpart of the CUDA training-image
// decode: the loader uploads the packed words and the device writes the planar
// float planes, so both the value scaling and the optional gray/mask outputs
// have to match the host conversion exactly.
void test_unpack_training_pixels() {
    using namespace photara_tensor;
    constexpr std::uint32_t pixels = 5;
    const std::vector<int> packed{
        static_cast<int>(0xFF000000u),  // r=0,   g=0,   b=0,   a=1
        static_cast<int>(0x00FF8040u),  // r=64,  g=128, b=255, a=0
        static_cast<int>(0xFFFFFFFFu),  // r=g=b=a=1
        static_cast<int>(0x00000000u),  // all zero
        static_cast<int>(0x7F0101FEu)}; // r=254, g=1,   b=1,   a=0.498
    auto device_packed = Tensor::from_vector(
        packed, {std::size_t{1}, pixels}, Device::Vulkan);
    auto rgb = Tensor::empty({std::size_t{3}, std::size_t{1}, pixels}, Device::Vulkan);
    auto gray = Tensor::empty({std::size_t{1}, pixels}, Device::Vulkan);
    auto mask = Tensor::empty({std::size_t{1}, pixels}, Device::Vulkan);
    vulkan::unpack_training_pixels(device_packed, rgb, &gray, &mask);

    constexpr float inverse_255 = 1.F / 255.F;
    const std::vector<float> expected_rgb{
        0.F, 64.F * inverse_255, 1.F, 0.F, 254.F * inverse_255,
        0.F, 128.F * inverse_255, 1.F, 0.F, 1.F * inverse_255,
        0.F, 255.F * inverse_255, 1.F, 0.F, 1.F * inverse_255};
    const std::vector<float> expected_mask{
        1.F, 0.F, 1.F, 0.F, float(0x7F) * inverse_255};
    const std::vector<float> expected_gray{
        0.F,
        0.299F * 64.F * inverse_255 + 0.587F * 128.F * inverse_255 + 0.114F,
        1.F, 0.F,
        0.299F * 254.F * inverse_255 + 0.587F * inverse_255 + 0.114F * inverse_255};
    require_vector_near(rgb.to_vector(), expected_rgb, 1e-6F, "unpack rgb");
    require_vector_near(mask.to_vector(), expected_mask, 1e-6F, "unpack mask");
    require_vector_near(gray.to_vector(), expected_gray, 1e-5F, "unpack gray");

    // The optional planes stay unwritten when the caller does not ask for them.
    auto rgb_only =
        Tensor::empty({std::size_t{3}, std::size_t{1}, pixels}, Device::Vulkan);
    vulkan::unpack_training_pixels(device_packed, rgb_only, nullptr, nullptr);
    require_vector_near(rgb_only.to_vector(), expected_rgb, 1e-6F, "unpack rgb only");
}

void test_async_upload_ring() {
    using namespace photara_tensor;
    const std::array<std::vector<int>, 3> host{{
        {static_cast<int>(0xFF0000FFu), static_cast<int>(0xFF00FF00u)},
        {static_cast<int>(0xFFFF0000u), static_cast<int>(0xFFFFFFFFu)},
        {static_cast<int>(0xFF332211u), static_cast<int>(0xFF665544u)},
    }};
    std::array<Tensor, 3> packed;
    std::array<Tensor, 3> rgb;
    for (std::size_t index = 0; index < packed.size(); ++index) {
        packed[index] = Tensor::empty(
            {std::size_t{1}, std::size_t{2}}, Device::Vulkan,
            DataType::Int32);
        vulkan::upload_async(
            packed[index], host[index].data(),
            host[index].size() * sizeof(int));
        rgb[index] = Tensor::empty(
            {std::size_t{3}, std::size_t{1}, std::size_t{2}},
            Device::Vulkan);
        vulkan::unpack_training_pixels(
            packed[index], rgb[index], nullptr, nullptr);
    }
    constexpr float inverse_255 = 1.F / 255.F;
    require_vector_near(
        rgb[0].to_vector(),
        {1.F, 0.F, 0.F, 1.F, 0.F, 0.F},
        1e-6F, "async upload slot 0");
    require_vector_near(
        rgb[1].to_vector(),
        {0.F, 1.F, 0.F, 1.F, 1.F, 1.F},
        1e-6F, "async upload slot 1");
    require_vector_near(
        rgb[2].to_vector(),
        {17.F * inverse_255, 68.F * inverse_255,
         34.F * inverse_255, 85.F * inverse_255,
         51.F * inverse_255, 102.F * inverse_255},
        1e-6F, "async upload slot reuse");

    // The packed temporary dies before its unpack is submitted. A following
    // immediate upload may acquire that pooled allocation; it must not
    // overwrite the previous unpack's input before that reader executes.
    std::array<Tensor, 3> retained_rgb;
    for (std::size_t index = 0; index < host.size(); ++index) {
        auto temporary = Tensor::empty({std::size_t{1}, std::size_t{2}},
                                      Device::Vulkan, DataType::Int32);
        vulkan::upload_async(temporary, host[index].data(), host[index].size() * sizeof(int));
        retained_rgb[index] = Tensor::empty(
            {std::size_t{3}, std::size_t{1}, std::size_t{2}}, Device::Vulkan);
        vulkan::unpack_training_pixels(temporary, retained_rgb[index], nullptr, nullptr);
    }
    for (std::size_t index = 0; index < host.size(); ++index)
        require_vector_near(retained_rgb[index].to_vector(), rgb[index].to_vector(),
                            1e-6F, "async upload after pooled reader");
}

void test_compute_submission_ring() {
    using namespace photara_tensor;
    std::vector<Tensor> outputs;
    std::vector<std::vector<float>> expected;
    for (std::size_t batch = 0; batch < 19; ++batch) {
        // Two differently sized uploads before submission force staging growth
        // while earlier copies and pooled-input readers may still be pending.
        for (const std::size_t count : {std::size_t{257}, 4097 + batch * 37}) {
            std::vector<float> host(count);
            for (std::size_t i = 0; i < host.size(); ++i)
                host[i] = static_cast<float>(batch * 10000 + i);
            auto input = Tensor::from_vector(host, {host.size()}, Device::Vulkan);
            outputs.push_back(input * 2.F + 3.F);
            for (float& value : host) value = value * 2.F + 3.F;
            expected.push_back(std::move(host));
        }
        vulkan::submit_async();
    }
    for (std::size_t index = 0; index < outputs.size(); ++index) {
        const auto actual = outputs[index].to_vector();
        for (std::size_t i = 0; i < actual.size(); ++i)
            require_near(actual[i], expected[index][i],
                         0.F, "compute ring staging/recycled-input lifetime");
    }
}

void test_compute_pool_pressure() {
    using namespace photara_tensor;
    std::vector<Tensor> sums;
    for (std::size_t mb = 1; mb <= 19; ++mb) {
        const std::size_t count = mb * (1u << 18);
        auto input = Tensor::full({count}, 1.F, Device::Vulkan);
        sums.push_back(input.sum());
        vulkan::submit_async();
    }
    for (std::size_t i = 0; i < sums.size(); ++i)
        require_near(sums[i].to_vector()[0], static_cast<float>((i + 1) * (1u << 18)),
                     0.F, "pool pressure freed an in-flight input");
    vulkan::synchronize();
    const auto pool = vulkan::buffer_pool_stats();
    require(pool.free_bytes <= pool.budget_bytes, "retired compute slots retained excess cache");
}

void check_multinomial(photara_tensor::Device device) {
    using namespace photara_tensor;
    auto weights = Tensor::from_vector(std::vector<float>{0.F, 1.F, 0.F, 0.F}, {4}, device);
    auto samples = Tensor::multinomial(weights, 8, true);
    require(samples.dtype() == DataType::Int64, "multinomial dtype");
    require(samples.numel() == 8, "multinomial count");
    for (const auto index : samples.to_vector_int64()) {
        require(index == 1, "multinomial should sample the only nonzero bin");
    }

    auto unique = Tensor::multinomial(
        Tensor::from_vector(std::vector<float>{1.F, 1.F, 1.F}, {3}, device), 3, false);
    auto picked = unique.to_vector_int64();
    require(picked.size() == 3, "without-replacement size");
    std::vector<int> seen(3, 0);
    for (const auto index : picked) {
        require(index >= 0 && index < 3, "without-replacement range");
        seen[static_cast<int>(index)] += 1;
    }
    require(seen[0] == 1 && seen[1] == 1 && seen[2] == 1, "without-replacement unique");
}

void check_elementwise_and_where(photara_tensor::Device device) {
    using namespace photara_tensor;
    auto a = Tensor::from_vector(std::vector<float>{-1.F, 0.F, 1.F, 2.F}, {2, 2}, device);
    auto b = Tensor::from_vector(std::vector<float>{2.F, 3.F}, {1, 2}, device);
    require_vector_near((a + b).to_vector(), {1.F, 3.F, 3.F, 5.F}, 1e-5F, "broadcast add");
    require_vector_near(a.abs().to_vector(), {1.F, 0.F, 1.F, 2.F}, 1e-5F, "abs");
    require_vector_near(a.exp().log().to_vector(), a.to_vector(), 2e-5F, "exp/log");
    require_vector_near(a.clamp(0.F, 1.F).to_vector(), {0.F, 0.F, 1.F, 1.F}, 1e-5F,
                        "clamp");
    auto condition = a.gt(0.F);
    auto selected = Tensor::where(condition, a, Tensor::zeros(a.shape(), device));
    require_vector_near(selected.to_vector(), {0.F, 0.F, 1.F, 2.F}, 1e-5F, "where");
}

void check_reduce_and_cumsum(photara_tensor::Device device) {
    using namespace photara_tensor;
    auto a = Tensor::from_vector(std::vector<float>{1.F, 2.F, 3.F, 4.F, 5.F, 6.F},
                                 {2, 3}, device);
    require_vector_near(a.sum(1).to_vector(), {6.F, 15.F}, 1e-5F, "sum dim1");
    require_vector_near(a.mean(0).to_vector(), {2.5F, 3.5F, 4.5F}, 1e-5F, "mean dim0");
    require_vector_near(a.max(1).to_vector(), {3.F, 6.F}, 1e-5F, "max dim1");
    require_vector_near(a.var(1).to_vector(), {1.F, 1.F}, 1e-5F, "var dim1");
    require_vector_near(a.std(1).to_vector(), {1.F, 1.F}, 1e-5F, "std dim1");
    require_vector_near(a.cumsum(1).to_vector(), {1.F, 3.F, 6.F, 4.F, 9.F, 15.F}, 1e-5F,
                        "cumsum");
    constexpr std::array<int, 1> axis{1};
    require(a.argmax(axis).to_vector_int64() == std::vector<std::int64_t>({2, 2}), "argmax");

    auto empty = Tensor::empty({0, 3}, device);
    require_vector_near(empty.sum(0).to_vector(), {0.F, 0.F, 0.F}, 1e-5F, "empty sum");
    auto scalar = Tensor::from_vector(std::vector<float>{7.F}, {}, device);
    require_vector_near(scalar.sum().to_vector(), {7.F}, 1e-5F, "scalar sum");

    constexpr std::size_t large_count = 1U << 20;
    auto large = Tensor::from_vector(std::vector<float>(large_count, 1.F), {large_count},
                                     device);
    require_near(large.sum().to_vector()[0], static_cast<float>(large_count), 1e-3F,
                 "hierarchical full sum");
    require_near(large.mean().to_vector()[0], 1.F, 1e-6F, "hierarchical full mean");
}

void test_fused_pointwise() {
    using namespace photara_tensor;
    constexpr std::size_t count = 300000;
    Tensor value = Tensor::from_vector(std::vector<float>(count, 2.F), {count}, Device::Vulkan);
    float expected = 2.F;
    // More than one 16-op recipe chunk verifies the long-chain path as well as
    // the ordinary single-dispatch fusion path.
    for (int i = 0; i < 20; ++i) {
        value = value.add(1.F).mul(0.5F);
        expected = (expected + 1.F) * 0.5F;
    }
    const auto result = value.to_vector();
    require_near(result.front(), expected, 1e-5F, "fused pointwise first");
    require_near(result.back(), expected, 1e-5F, "fused pointwise last");
}

void test_fused_adam() {
    using namespace photara_tensor;
    auto parameter = Tensor::from_vector(std::vector<float>{1.F, 1.F, 1.F, 1.F}, {4}, Device::Vulkan);
    auto gradient = Tensor::from_vector(std::vector<float>{0.5F, 0.5F, 0.5F, 0.5F}, {4}, Device::Vulkan);
    auto first = Tensor::zeros({4}, Device::Vulkan);
    auto second = Tensor::zeros({4}, Device::Vulkan);
    vulkan::AdamStepOptions options;
    options.learning_rate = 0.01F;
    options.secondary_learning_rate = 0.02F;
    options.group_stride = 4;
    options.correction1 = 0.1F;
    options.correction2 = 0.001F;
    vulkan::adam_step(parameter, gradient, first, second, options);
    require_vector_near(parameter.to_vector(), {0.99F, 0.99F, 0.99F, 0.98F}, 2e-5F,
                        "fused Adam parameter");
    require_vector_near(first.to_vector(), {0.05F, 0.05F, 0.05F, 0.05F}, 1e-6F,
                        "fused Adam first moment");
    require_vector_near(second.to_vector(), {0.00025F, 0.00025F, 0.00025F, 0.00025F}, 1e-7F,
                        "fused Adam second moment");

    auto bad_parameter = Tensor::from_vector(
        std::vector<float>{std::numeric_limits<float>::quiet_NaN(), 2.F}, {2}, Device::Vulkan);
    auto bad_gradient = Tensor::from_vector(
        std::vector<float>{1.F, std::numeric_limits<float>::infinity()}, {2}, Device::Vulkan);
    auto bad_first = Tensor::from_vector(std::vector<float>{3.F, 3.F}, {2}, Device::Vulkan);
    auto bad_second = Tensor::from_vector(std::vector<float>{4.F, 4.F}, {2}, Device::Vulkan);
    options.group_stride = 0;
    options.clamp_min = -1.F;
    options.clamp_max = 1.F;
    vulkan::adam_step(bad_parameter, bad_gradient, bad_first, bad_second, options);
    require_vector_near(bad_parameter.to_vector(), {0.F, 1.F}, 1e-6F,
                        "fused Adam non-finite parameter guard");
    require_vector_near(bad_first.to_vector(), {0.F, 0.F}, 1e-6F,
                        "fused Adam non-finite first guard");
    require_vector_near(bad_second.to_vector(), {0.F, 0.F}, 1e-6F,
                        "fused Adam non-finite second guard");

    auto prefix_parameter = Tensor::from_vector(
        std::vector<float>{1.F, 2.F, 3.F, 4.F, 5.F, 6.F,
                           7.F, 8.F, 9.F, 10.F, 11.F, 12.F},
        {2, 6}, Device::Vulkan);
    auto prefix_gradient = Tensor::from_vector(
        std::vector<float>(12, 0.5F), {2, 6}, Device::Vulkan);
    auto prefix_first = Tensor::zeros({2, 6}, Device::Vulkan);
    auto prefix_second = Tensor::zeros({2, 6}, Device::Vulkan);
    vulkan::AdamStepOptions prefix_options;
    prefix_options.learning_rate = 0.01F;
    prefix_options.secondary_learning_rate = 0.02F;
    prefix_options.group_stride = 6;
    prefix_options.active_row_stride = 3;
    prefix_options.correction1 = 0.1F;
    prefix_options.correction2 = 0.001F;
    vulkan::adam_step(prefix_parameter, prefix_gradient, prefix_first,
                      prefix_second, prefix_options);
    require_vector_near(
        prefix_parameter.to_vector(),
        {0.99F, 1.99F, 2.99F, 4.F, 5.F, 6.F,
         6.99F, 7.99F, 8.99F, 10.F, 11.F, 12.F},
        2e-5F, "active-prefix Adam parameter");
    require_vector_near(
        prefix_first.to_vector(),
        {0.05F, 0.05F, 0.05F, 0.F, 0.F, 0.F,
         0.05F, 0.05F, 0.05F, 0.F, 0.F, 0.F},
        1e-6F, "active-prefix Adam first moment");
    require_vector_near(
        prefix_second.to_vector(),
        {0.00025F, 0.00025F, 0.00025F, 0.F, 0.F, 0.F,
         0.00025F, 0.00025F, 0.00025F, 0.F, 0.F, 0.F},
        1e-7F, "active-prefix Adam second moment");
}

void test_matmul_cat_and_indexing() {
    using namespace photara_tensor;
    auto a = Tensor::from_vector(std::vector<float>{1.F, 2.F, 3.F, 4.F, 5.F, 6.F},
                                 {2, 3}, Device::Vulkan);
    auto b = Tensor::from_vector(std::vector<float>{7.F, 8.F, 9.F, 10.F, 11.F, 12.F},
                                 {3, 2}, Device::Vulkan);
    require_vector_near(a.mm(b).to_vector(), {58.F, 64.F, 139.F, 154.F}, 1e-4F, "mm");

    std::vector<Device> devices{Device::CPU, Device::Vulkan};
#ifndef PHOTARA_TENSOR_NO_CUDA
    int cuda_devices = 0;
    if (cudaGetDeviceCount(&cuda_devices) == cudaSuccess && cuda_devices > 0)
        devices.push_back(Device::CUDA);
#endif
    for (const auto device : devices) {
        auto vector = Tensor::from_vector(std::vector<float>{1.F, 2.F, 3.F}, {3}, device);
        auto dot = vector.dot(vector);
        require(dot.ndim() == 0, "dot returns a scalar");
        require_vector_near(dot.to_vector(), {14.F}, 1e-5F, "dot product");
        require_vector_near(a.to(device).matmul(vector).to_vector(), {14.F, 32.F}, 1e-5F,
                            "matrix times vector");
    }

    // Exercise tiled SGEMM boundaries (non-multiples of 64/16), batch broadcasting,
    // and transposed RHS against CPU reference.
    {
        auto fill_values = [](std::size_t count, float scale, float offset) {
            std::vector<float> out(count);
            for (std::size_t i = 0; i < count; ++i)
                out[i] = std::sin(static_cast<float>(i) * scale + offset);
            return out;
        };
        const std::size_t m = 73, k = 85, n = 67;
        auto lhs_cpu = Tensor::from_vector(fill_values(m * k, 0.13F, 0.2F), {m, k}, Device::CPU);
        auto rhs_cpu = Tensor::from_vector(fill_values(k * n, 0.17F, -0.4F), {k, n}, Device::CPU);
        const auto ref_2d = lhs_cpu.mm(rhs_cpu).to_vector();

        const std::size_t batch = 3;
        auto lhs_b_cpu =
            Tensor::from_vector(fill_values(batch * m * k, 0.11F, 0.1F), {batch, m, k}, Device::CPU);
        auto rhs_b_cpu =
            Tensor::from_vector(fill_values(batch * k * n, 0.19F, -0.3F), {batch, k, n}, Device::CPU);
        const auto ref_bmm = lhs_b_cpu.bmm(rhs_b_cpu).to_vector();
        const auto ref_bcast_l = lhs_b_cpu.matmul(rhs_cpu).to_vector();
        const auto ref_bcast_r = lhs_cpu.matmul(rhs_b_cpu).to_vector();

        for (const auto device : devices) {
            if (device == Device::CPU)
                continue;
            require_vector_near(lhs_cpu.to(device).mm(rhs_cpu.to(device)).to_vector(), ref_2d,
                                1e-3F, "tiled 2D mm parity");
            require_vector_near(lhs_b_cpu.to(device).bmm(rhs_b_cpu.to(device)).to_vector(), ref_bmm,
                                1e-3F, "tiled batched bmm parity");
            require_vector_near(lhs_b_cpu.to(device).matmul(rhs_cpu.to(device)).to_vector(),
                                ref_bcast_l, 1e-3F, "tiled broadcast lhs matmul parity");
            require_vector_near(lhs_cpu.to(device).matmul(rhs_b_cpu.to(device)).to_vector(),
                                ref_bcast_r, 1e-3F, "tiled broadcast rhs matmul parity");
        }

#ifndef PHOTARA_TENSOR_NO_CUDA
        if (cuda_devices > 0) {
            auto rhs_t_cpu = rhs_cpu.t().contiguous();
            auto out_tn = cuda::matmul(lhs_cpu.to(Device::CUDA), rhs_t_cpu.to(Device::CUDA), true, 1);
            require_vector_near(out_tn.to_vector(), ref_2d, 1e-3F, "CUDA transpose_b=true 2D");

            auto rhs_bt_cpu = rhs_b_cpu.permute({0, 2, 1}).contiguous();
            auto out_btn =
                cuda::matmul(lhs_b_cpu.to(Device::CUDA), rhs_bt_cpu.to(Device::CUDA), true, batch);
            require_vector_near(out_btn.to_vector(), ref_bmm, 1e-3F,
                                "CUDA transpose_b=true batched");
        }
#endif
    }

    auto batch_a = a.reshape({1, 2, 3});
    auto batch_b = b.reshape({1, 3, 2});
    auto batch_product = batch_a.bmm(batch_b);
    require(batch_product.shape() == TensorShape({1, 2, 2}), "bmm batch-one shape");
    require_vector_near(batch_product.to_vector(), {58.F, 64.F, 139.F, 154.F}, 1e-4F,
                        "bmm batch-one values");

    auto left = Tensor::from_vector(std::vector<float>{1.F, 2.F, 3.F, 4.F}, {2, 2}, Device::Vulkan);
    auto right = Tensor::from_vector(std::vector<float>{5.F, 6.F}, {2, 1}, Device::Vulkan);
    auto joined = Tensor::cat({left, right}, 1);
    require_vector_near(joined.to_vector(), {1.F, 2.F, 5.F, 3.F, 4.F, 6.F}, 1e-5F, "cat dim1");

    auto indices = Tensor::from_vector(std::vector<int>{2, 0}, {2}, Device::Vulkan);
    auto filled = Tensor::zeros({2, 3}, Device::Vulkan);
    filled.index_fill_(1, indices, 7.F);
    require_vector_near(filled.to_vector(), {7.F, 0.F, 7.F, 7.F, 0.F, 7.F}, 1e-5F,
                        "index_fill dim1");
    auto source = Tensor::from_vector(std::vector<float>{1.F, 2.F, 3.F, 4.F}, {2, 2}, Device::Vulkan);
    filled.scatter_(1, indices, source);
    require_vector_near(filled.to_vector(), {2.F, 0.F, 1.F, 4.F, 0.F, 3.F}, 1e-5F, "scatter");
}

void check_mask_factory_and_pool(photara_tensor::Device device) {
    using namespace photara_tensor;
    auto values = Tensor::from_vector(std::vector<float>{1.F, 2.F, 3.F, 4.F}, {4}, device);
    auto mask = Tensor::from_vector(std::vector<bool>{true, false, true, false}, {4}, device);
    require_vector_near(values.masked_select(mask).to_vector(), {1.F, 3.F}, 1e-5F,
                        "masked_select");
    values.masked_fill_(mask, -2.F);
    require_vector_near(values.to_vector(), {-2.F, 2.F, -2.F, 4.F}, 1e-5F, "masked_fill");

    auto random = Tensor::uniform({128}, -2.F, 3.F, device);
    for (float value : random.to_vector()) require(value >= -2.F && value < 3.F, "uniform range");
    require_vector_near(Tensor::eye(3, device).to_vector(),
                        {1.F, 0.F, 0.F, 0.F, 1.F, 0.F, 0.F, 0.F, 1.F}, 1e-5F, "eye");
    auto diagonal = Tensor::from_vector(std::vector<float>{2.F, 3.F}, {2}, device);
    require_vector_near(Tensor::diag(diagonal).to_vector(), {2.F, 0.F, 0.F, 3.F}, 1e-5F,
                        "diag");

    auto image = Tensor::from_vector(
        std::vector<float>{1.F, 2.F, 3.F, 4.F, 5.F, 6.F, 7.F, 8.F, 9.F},
        {1, 1, 3, 3}, device);
    require_vector_near(image.max_pool2d(2, 1).to_vector(), {5.F, 6.F, 8.F, 9.F}, 1e-5F,
                        "max_pool2d");
    require_vector_near(image.adaptive_avg_pool2d(1, 1).to_vector(), {5.F}, 1e-5F,
                        "adaptive_avg_pool2d");
}

void check_backend_fallbacks(photara_tensor::Device device) {
    using namespace photara_tensor;
    auto values = Tensor::from_vector<int>({4, 1, 4, 3, 2, 1}, {2, 3}, device);
    auto [sorted, order] = values.sort(1);
    require(sorted.device() == device && order.device() == device, "sort stays on its backend");
    require(sorted.to_vector_int() == std::vector<int>({1, 4, 4, 1, 2, 3}), "axis sort values");
    require(order.to_vector_int64() == std::vector<int64_t>({1, 0, 2, 2, 1, 0}), "stable axis sort");

    auto sparse = Tensor::from_vector<int>({0, 1, 2, 0}, {2, 2}, device);
    require(sparse.nonzero().to_vector_int64() == std::vector<int64_t>({0, 1, 1, 0}),
            "multidimensional nonzero");
    auto keys = Tensor::from_vector<int>({1, 0, 0, 1}, {2, 2}, device);
    require(values.gather(1, keys).to_vector_int() == std::vector<int>({1, 4, 3, 2}),
            "multidimensional gather");
    sparse.scatter_(0, keys, Tensor::full_like(sparse, 3), ScatterMode::Multiply);
    require(sparse.to_vector_int() == std::vector<int>({0, 3, 6, 0}), "scatter multiply");

    auto wide = Tensor::from_vector<int>({10, 20, 30}, {3}, device).to(DataType::Int64);
    auto ids = Tensor::from_vector<int>({1, 1}, {2}, device);
    auto increments = Tensor::from_vector<int>({2, 3}, {2}, device).to(DataType::Int64);
    wide.index_add_(0, ids, increments);
    require(wide.to_vector_int64() == std::vector<int64_t>({10, 25, 30}), "int64 scatter add");

    auto base = Tensor::from_vector<float>(
        {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, {3, 2, 2, 1, 1, 1, 1, 1, 1}, device);
    auto view = base.slice(0, 1, 3).transpose(1, 2);
    require_vector_near(view.to_vector(), {4, 6, 5, 7, 8, 10, 9, 11}, 0.F, "rank-nine pack");
    view.copy_from(Tensor::from_vector<float>({12, 13, 14, 15, 16, 17, 18, 19}, view.shape(), device));
    require_vector_near(base.to_vector(), {0, 1, 2, 3, 12, 14, 13, 15, 16, 18, 17, 19}, 0.F,
                        "rank-nine strided copy with offset");
    view.slice(1, 1, 2).fill_(7.F);
    require_vector_near(base.to_vector(), {0, 1, 2, 3, 12, 7, 13, 7, 16, 7, 17, 7}, 0.F,
                        "rank-nine strided fill");

    auto matrix = Tensor::zeros({3, 3}, device);
    auto column = matrix.slice(1, 1, 2);
    auto source = values.to(DataType::Float32).slice(0, 1, 2).reshape({3, 1});
    column.copy_from(source);
    require_vector_near(matrix.to_vector(), {0, 3, 0, 0, 2, 0, 0, 1, 0}, 0.F,
                        "strided copy with source and destination offsets");

    auto mask = Tensor::zeros_bool({2, 3}, device);
    mask.transpose(0, 1).set_bool({1, 0}, true);
    require(mask.to_vector_bool() == std::vector<bool>({false, true, false, false, false, false}),
            "single boolean write on a view");
}

#ifndef PHOTARA_TENSOR_NO_CUDA
void check_cuda_cross_stream_fallbacks() {
    using namespace photara_tensor;
    struct Stream {
        cudaStream_t value{};
        Stream() { require(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking) == cudaSuccess,
                           "create CUDA test stream"); }
        ~Stream() { cudaStreamDestroy(value); }
    } producer;
    Tensor indices, selection;
    {
        ::photara::tensor::StreamScope scope(producer.value);
        indices = Tensor::from_vector<int>({2, 0}, {2}, Device::CUDA);
        selection = Tensor::from_vector<bool>({true, false, true}, {3}, Device::CUDA);
    }
    auto values = Tensor::from_vector<float>({3.F, 5.F, 7.F}, {3}, Device::CUDA);
    auto zeros = Tensor::zeros_like(values);
    require(indices.stream() != values.stream() && selection.stream() != values.stream(),
            "test operands use distinct CUDA streams");
    require_vector_near(values.index_select(0, indices).to_vector(), {7.F, 3.F}, 0.F,
                        "cross-stream index select");
    require_vector_near(Tensor::where(selection, values, zeros).to_vector(),
                        {3.F, 0.F, 7.F}, 0.F, "cross-stream where");
}
#endif

void check_mask_selection(photara_tensor::Device device) {
    using namespace photara_tensor;
    auto count_masks = vulkan::count_masks;
    auto compact = static_cast<Tensor(*)(const Tensor&, std::size_t, DataType)>(vulkan::nonzero);
    auto select = vulkan::select_nth_value;
#ifndef PHOTARA_TENSOR_NO_CUDA
    if (device == Device::CUDA) {
        count_masks = cuda::count_masks;
        compact = cuda::nonzero;
        select = cuda::select_nth_value;
    }
#endif
    constexpr std::size_t n = 131075;
    std::vector<float> values(n);
    std::vector<bool> flags(n);
    std::vector<int> indices;
    std::vector<float> selected;
    for (std::size_t i = 0; i < n; ++i) {
        values[i] = (i % 11 == 0) ? -17.F : float((i * 73) % 387) / 13.F;
        flags[i] = i % 4 != 2;
        if (flags[i]) {
            indices.push_back(static_cast<int>(i));
            selected.push_back(values[i]);
        }
    }
    const auto input = Tensor::from_vector(values, {n}, device);
    const auto mask = Tensor::from_vector(flags, {n}, device);
    const auto off = Tensor::zeros_bool({n}, device);
    auto filled = input.masked_fill(mask, -99.F).to_vector();
    for (std::size_t i = 0; i < n; ++i) {
        require(filled[i] == (flags[i] ? -99.F : values[i]), "out-of-place masked fill result");
    }
    require(input.to_vector() == values, "out-of-place masked fill preserves input");
    require(count_masks({mask, mask.logical_not(), off}) ==
                std::vector<std::size_t>{selected.size(), n - selected.size(), 0},
            "batched Boolean mask counts");
    require(count_masks({off, mask}) == std::vector<std::size_t>{0, selected.size()},
            "batched counts with two masks");
    const auto narrow = compact(mask, indices.size(), DataType::Int32);
    require(narrow.dtype() == DataType::Int32 && narrow.shape() == TensorShape{indices.size(), 1} &&
                narrow.to_vector_int() == indices,
            "compact mask directly to ordered Int32 indices");
    require(compact(off, 0, DataType::Int32).numel() == 0, "empty Int32 mask compaction");
    for (const bool descending : {false, true}) {
        std::sort(selected.begin(), selected.end(), [descending](float a, float b) {
            return descending ? a > b : a < b;
        });
        for (const auto rank : {1u, static_cast<unsigned>(selected.size() / 2),
                                static_cast<unsigned>(selected.size() + 1)}) {
            float result = 0.F;
            require(select(input, mask, rank, descending, &result) &&
                        result == selected[std::min<std::size_t>(rank, selected.size()) - 1],
                    "exact masked rank with ties and clamping");
        }
    }
    float result = 9.F;
    require(!select(input, off, 1, false, &result) && result == 9.F, "empty selection leaves result alone");
    require(select(input, {}, 1, false, &result) && result == -17.F, "unmasked selection");
}

void test_shared_backend_ops() {
    auto check = [](photara_tensor::Device device) {
        check_cat_index_squeeze(device);
        check_mask_and_convert(device);
        check_multinomial(device);
        check_elementwise_and_where(device);
        check_reduce_and_cumsum(device);
        check_mask_factory_and_pool(device);
        check_backend_fallbacks(device);
        check_mask_selection(device);
    };
    check(photara_tensor::Device::Vulkan);
#ifndef PHOTARA_TENSOR_NO_CUDA
    int count = 0;
    if (cudaGetDeviceCount(&count) == cudaSuccess && count > 0) {
        check(photara_tensor::Device::CUDA);
        check_cuda_cross_stream_fallbacks();
        using namespace photara_tensor;
        auto cuda_values = Tensor::from_vector<float>({2.F, 7.F}, {2}, Device::CUDA);
        auto vulkan_values = cuda_values.to(Device::Vulkan);
        require_vector_near(vulkan_values.to(Device::CUDA).to_vector(), {2.F, 7.F}, 0.F,
                            "CUDA/Vulkan transfer through host storage");
        std::cout << "  shared CUDA operator checks passed\n";
    }
#endif
}

void test_sort_1d() {
    using namespace photara_tensor;
    const std::vector<float> input{3.F, -2.F, 3.F, 0.F, 8.F, -1.F, 5.F};
    const auto tensor = Tensor::from_vector(input, {input.size()}, Device::Vulkan);
    for (bool descending : {false, true}) {
        const auto [sorted, indices] = tensor.sort(0, descending);
        require(sorted.device() == Device::Vulkan && indices.device() == Device::Vulkan,
                "sort stays on Vulkan");
        const auto values = sorted.to_vector();
        const auto order = indices.to_vector_int64();
        require(values.size() == input.size() && order.size() == input.size(), "sort size");
        for (std::size_t i = 0; i < input.size(); ++i) {
            require(values[i] == input[static_cast<std::size_t>(order[i])], "sort index");
            if (i > 0) {
                require(descending ? values[i - 1] >= values[i] : values[i - 1] <= values[i],
                        "sort order");
            }
        }
    }
    const auto padded = Tensor::from_vector(
        std::vector<float>{9.F, 4.F, 1.F, 7.F, 3.F}, {5}, Device::Vulkan);
    const auto [values, indices] = padded.sort(0, false);
    require_vector_near(values.to_vector(), {1.F, 3.F, 4.F, 7.F, 9.F}, 0.F,
                        "sort power-of-two padding");
    require(indices.to_vector_int64() == std::vector<int64_t>({2, 4, 1, 3, 0}),
            "sort padded indices");

    constexpr std::size_t million = 1'000'003;
    std::vector<float> large(million);
    for (std::size_t i = 0; i < million; ++i) {
        large[i] = static_cast<float>((i * 48271U) % 2'147'483'647U);
    }
    const auto large_tensor = Tensor::from_vector(large, {million}, Device::Vulkan);
    const auto started = std::chrono::steady_clock::now();
    const auto [large_sorted, large_indices] = large_tensor.sort(0, false);
    const auto sorted_values = large_sorted.to_vector();
    const auto sorted_indices = large_indices.to_vector_int64();
    const auto elapsed = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - started).count();
    for (std::size_t i = 0; i < million; ++i) {
        require(sorted_indices[i] >= 0 && static_cast<std::size_t>(sorted_indices[i]) < million,
                "million sort index bounds");
        require(sorted_values[i] == large[static_cast<std::size_t>(sorted_indices[i])],
                "million sort index value");
        if (i > 0) require(sorted_values[i - 1] <= sorted_values[i], "million sort order");
    }
    std::cout << "    million_sort_ms=" << elapsed << "\n";
}

void test_panorama_sizes() {
    using namespace photara_tensor;
    const auto means = Tensor::from_vector(
        std::vector<float>{0.F, 0.F, 2.F, 2.F, 0.F, 0.F, 0.F, 0.F, 0.F},
        {3, 3}, Device::Vulkan);
    const auto scales = Tensor::from_vector(
        std::vector<float>{std::log(0.1F), std::log(0.2F), std::log(0.3F),
                           std::log(0.1F), std::log(0.2F), std::log(0.3F),
                           0.F, 0.F, 0.F},
        {3, 3}, Device::Vulkan);
    const auto rotations = Tensor::from_vector(
        std::vector<float>{1.F, 0.F, 0.F, 0.F,
                           2.F, 0.F, 0.F, 0.F,
                           1.F, 0.F, 0.F, 0.F},
        {3, 4}, Device::Vulkan);
    auto result = Tensor::empty({3}, Device::Vulkan);
    vulkan::panorama_sizes(means, scales, rotations, result,
                           0.F, 0.F, 0.F, 2.F, 1.F);
    const auto values = result.to_vector();
    require(std::abs(values[0] - 2.F*std::atan2(0.6F, 2.F)) < 1e-5F,
            "panorama forward tangent size");
    require(std::abs(values[1] - 2.F*std::atan2(0.9F, 2.F)) < 1e-5F,
            "panorama side tangent size");
    require(values[2] == 0.F, "panorama camera-center guard");
}



void test_radix_selection_and_remap() {
    using namespace photara_tensor;
    for (const std::size_t n : {1U, 19U, 257U, 65539U}) {
        std::vector<float> values(n);
        std::vector<int> flags(n);
        std::vector<std::size_t> ordered;
        for (std::size_t i = 0; i < n; ++i) {
            values[i] = float((i * 73) % 37) - 18.F;
            flags[i] = i % 3 != 0;
            if (flags[i]) ordered.push_back(i);
        }
        auto input = Tensor::from_vector(values, {n}, Device::Vulkan);
        auto mask = Tensor::from_vector(flags, {n}, Device::Vulkan).to(DataType::Bool);
        const auto counts = vulkan::count_masks({mask, mask.logical_not(), mask});
        require(counts == std::vector<std::size_t>{ordered.size(), n - ordered.size(), ordered.size()},
            "batched mask counts");
        for (const bool descending : {false, true}) {
            std::sort(ordered.begin(), ordered.end(), [&](auto a, auto b) {
                if (values[a] == values[b]) return a < b;
                return descending ? values[a] > values[b] : values[a] < values[b];
            });
            for (const auto k : {1U, 7U, 65540U}) {
                std::uint32_t emitted = 0;
                auto picked = vulkan::select_topk_indices(input, mask, k, descending, &emitted);
                const auto expected_count = std::min<std::size_t>(k, ordered.size());
                require(emitted == expected_count, "radix selection count");
                if (expected_count) {
                    auto got = picked.to_vector_int();
                    std::vector<int> expected(ordered.begin(), ordered.begin() + expected_count);
                    std::sort(got.begin(), got.end()); std::sort(expected.begin(), expected.end());
                    require(got == expected, "radix threshold/tie selection");
                }
                float nth = 0.F;
                const auto found = vulkan::select_nth_value(input, mask, k, descending, &nth);
                require(found == !ordered.empty(), "radix nth empty mask");
                if (found) require(nth == values[ordered[expected_count - 1]], "radix nth value");
            }
        }
        auto empty_mask = Tensor::zeros_bool({n}, Device::Vulkan);
        require(!vulkan::select_topk_indices(input, empty_mask, 7, true).is_valid(), "radix empty topk");
    }
    auto src = Tensor::from_vector(std::vector<float>{1,2,3,4,5,6}, {3,2}, Device::Vulkan);
    auto indices = Tensor::from_vector(std::vector<int>{2,0}, {2}, Device::Vulkan);
    auto added = Tensor::from_vector(std::vector<float>{7,8}, {1,2}, Device::Vulkan);
    const auto raw_bytes = [](const std::vector<std::uint8_t>& values, const TensorShape& shape) {
        auto host = Tensor::empty(shape, Device::CPU, DataType::UInt8);
        std::copy(values.begin(), values.end(), host.ptr<std::uint8_t>());
        return host.to(Device::Vulkan);
    };
    const auto check = [&](const Tensor& result, const std::vector<float>& expected, const char* message) {
        if (result.dtype() == DataType::UInt8) {
            const auto host = result.to(Device::CPU);
            for (std::size_t i = 0; i < expected.size(); ++i)
                require(host.ptr<std::uint8_t>()[i] == std::uint8_t(expected[i]), message);
        } else require_vector_near(result.to(DataType::Float32).to_vector(), expected, 0, message);
    };
    for (const auto dtype : {DataType::Float32, DataType::Float16, DataType::UInt8}) {
        auto typed = dtype == DataType::UInt8
            ? raw_bytes({1,2,3,4,5,6}, {3,2}) : src.to(dtype);
        auto typed_added = dtype == DataType::UInt8
            ? raw_bytes({7,8}, {1,2}) : added.to(dtype);
        const auto result = vulkan::remap_append_rows(typed, indices, typed_added, 1);
        check(result, {5,6,1,2,7,8}, "fused remap/append values");
        const auto moments = vulkan::remap_append_rows(typed, indices, {}, 1);
        check(moments, {5,6,1,2,0,0}, "fused remap/zero moments");
        const auto identity = vulkan::remap_append_rows(typed, {}, {}, 1);
        check(identity, {1,2,3,4,5,6,0,0}, "identity append");
    }
    auto sparse = raw_bytes({1,3,5}, {3,1});
    const auto one_byte_rows = vulkan::remap_append_rows(sparse, indices, {}, 1);
    check(one_byte_rows, {5,1,0}, "unaligned packed rows");
    auto ordered = Tensor::from_vector(std::vector<int>{0, 2}, {2}, Device::Vulkan);
    require(!vulkan::try_compact_append_rows_(sparse, ordered, {}, 1),
            "unaligned rows require out-of-place compaction");
    require(!vulkan::try_compact_append_rows_(src, ordered, {}, 2),
            "growth requires out-of-place compaction");
    auto packed = raw_bytes({1,2,3,4,5,6,7,8,9,10,11,12}, {3,4});
    auto packed_child = raw_bytes({13,14,15,16}, {1,4});
    require(vulkan::try_compact_append_rows_(packed, ordered, packed_child, 1),
            "aligned packed rows reuse storage");
    check(packed, {1,2,3,4,9,10,11,12,13,14,15,16}, "packed rows keep stable order");

    // Cross a scratch-chunk boundary with overlapping source/destination
    // rows, then reuse scratch in the same batch before any readback.
    constexpr std::size_t rows = 90'000;
    constexpr std::size_t width = 48;
    std::vector<float> values(rows * width);
    std::iota(values.begin(), values.end(), 1.F);
    auto many = Tensor::from_vector(values, {rows, width}, Device::Vulkan);
    std::vector<int> retained(rows - 1);
    std::iota(retained.begin(), retained.end(), 1);
    auto keep = Tensor::from_vector(retained, {retained.size()}, Device::Vulkan);
    auto child = Tensor::full({1, width}, -7.F, Device::Vulkan);
    const auto* storage = many.storage_ptr();
    require(vulkan::try_compact_append_rows_(many, keep, child, 1),
            "multi-chunk rows reuse storage");
    require(vulkan::try_compact_append_rows_(many, keep, {}, 1),
            "multi-chunk moments reuse storage");
    require(many.storage_ptr() == storage, "compaction preserves the original allocation");
    const auto compacted = many.to_vector();
    require(std::equal(values.begin() + 2 * width, values.end(), compacted.begin()),
            "multi-chunk rows preserve source values and order");
    require(std::all_of(compacted.end() - 2 * width, compacted.end() - width,
                        [](float v) { return v == -7.F; }),
            "multi-chunk rows preserve appended values");
    require(std::all_of(compacted.end() - width, compacted.end(),
                        [](float v) { return v == 0.F; }),
            "multi-chunk moments append zeros");
}

void test_tensor_storage_and_indexing() {
    using namespace photara_tensor;
    for (const auto device : {Device::CPU, Device::Vulkan}) {
        auto data = Tensor::from_vector({0.f, 1.f, 2.f, 3.f, 4.f, 5.f}, {2, 3}, device);
        auto column = data.slice(1, 1, 2);
        column.copy_from(Tensor::from_vector({7.f, 8.f}, {2, 1}, device));
        require_vector_near(data.to_vector(), {0, 7, 2, 3, 8, 5}, 0, "strided write preserves adjacent columns");
        auto keys = Tensor::from_vector({1, 0, 1}, {3}, device);
        auto rows = data.index_select(0, keys);
        require_vector_near(rows.sum(1).to_vector(), {16, 9, 16}, 0, "index select with repeated Int32 rows");
        auto extrema = data.max_with_indices(1, false);
        require(extrema.second.to_vector_int64() == std::vector<int64_t>{1, 1}, "axis maximum indices");
    }
    auto reserved = Tensor::from_vector({2.f, 5.f}, {2, 1}, Device::CPU);
    auto stale = reserved.slice(0, 0, 1);
    reserved.reserve(4);
    bool rejected = false;
    try { (void)stale.ptr<float>(); } catch (const TensorError&) { rejected = true; }
    require(rejected, "storage reallocation invalidates old views");
    const void* allocation = reserved.storage_ptr();
    reserved.append_gather(Tensor::from_vector({1, 0}, {2}, Device::CPU));
    require(reserved.storage_ptr() == allocation, "appending reuses reserved memory");
    require_vector_near(reserved.to_vector(), {2, 5, 5, 2}, 0, "append selected rows");
}

} // namespace

int main() {
    try {
        test_cpu_float16_conversion();
        test_creation(photara_tensor::Device::CPU);
#ifndef PHOTARA_TENSOR_NO_CUDA
        int cuda_devices = 0;
        if (cudaGetDeviceCount(&cuda_devices) == cudaSuccess && cuda_devices > 0)
            test_creation(photara_tensor::Device::CUDA);
#endif
        if (!photara_tensor::vulkan::available()) {
            std::cout << "photara_tensor vulkan backend unavailable; skipping\n";
            return 0;
        }
        test_creation(photara_tensor::Device::Vulkan);
        test_tensor_storage_and_indexing();
        const auto& info = photara_tensor::vulkan::device_info();
        std::cout << "photara_tensor vulkan device=" << info.name
                  << " subgroup=" << info.subgroup_size
                  << " atomic_f32=" << (info.buffer_atomic_f32 ? "yes" : "no")
                  << " subgroup32_control=" << (info.compute_subgroup_size32 ? "yes" : "no")
                  << "\n";
        const auto run = [](const char* name, auto&& test) {
            std::cout << "  " << name << "\n";
            test();
        };
        run("factory_and_roundtrip", test_factory_and_roundtrip);
        run("unpack_training_pixels", test_unpack_training_pixels);
        run("async_upload_ring", test_async_upload_ring);
        run("compute_submission_ring", test_compute_submission_ring);
        run("compute_pool_pressure", test_compute_pool_pressure);
        run("fused_pointwise", test_fused_pointwise);
        run("fused_adam", test_fused_adam);
        run("matmul_cat_and_indexing", test_matmul_cat_and_indexing);
        run("shared_backend_ops", test_shared_backend_ops);
        run("sort_1d", test_sort_1d);
        run("radix_selection_and_remap", test_radix_selection_and_remap);
        run("panorama_sizes", test_panorama_sizes);
        std::cout << "photara_tensor vulkan tests passed\n";
        photara_tensor::vulkan::shutdown();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "photara_tensor vulkan test failed: " << error.what() << "\n";
        return 1;
    }
}
