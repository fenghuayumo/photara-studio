#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace photara_tensor {

// These values are shared with the Vulkan shaders and checkpoint metadata.
enum class DataType : std::uint8_t { Bool, UInt8, Int32, Int64, Float16, Float32 };
enum class Device : std::uint8_t { CPU, CUDA, Vulkan };

constexpr std::size_t dtype_size(DataType type) noexcept {
    constexpr std::array<std::size_t, 6> widths{1, 1, 4, 8, 2, 4};
    const auto index = static_cast<std::size_t>(type);
    return index < widths.size() ? widths[index] : 4;
}

constexpr const char* dtype_name(DataType type) noexcept {
    constexpr std::array names{"bool", "uint8", "int32", "int64", "float16", "float32"};
    const auto index = static_cast<std::size_t>(type);
    return index < names.size() ? names[index] : "unknown";
}

constexpr const char* device_name(Device device) noexcept {
    constexpr std::array names{"cpu", "cuda", "vulkan"};
    const auto index = static_cast<std::size_t>(device);
    return index < names.size() ? names[index] : "unknown";
}

constexpr bool is_bool_like(DataType type) noexcept {
    return type == DataType::Bool || type == DataType::UInt8;
}

} // namespace photara_tensor
