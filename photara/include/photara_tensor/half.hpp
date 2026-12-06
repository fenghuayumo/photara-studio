#pragma once

#ifndef PHOTARA_TENSOR_NO_CUDA
#include <cuda_fp16.h>
#else
#include <bit>
#include <cmath>
#include <cstdint>
#endif

namespace photara_tensor {

#ifndef PHOTARA_TENSOR_NO_CUDA
using Half = __half;
#else
class Half {
  public:
    Half() = default;
    explicit Half(float value) noexcept : bits_(encode(value)) {
    }

    explicit operator float() const noexcept {
        const auto sign = std::uint32_t(bits_ & 0x8000) << 16;
        const auto exponent = std::uint32_t(bits_ >> 10) & 31;
        const auto fraction = std::uint32_t(bits_) & 1023;
        if (exponent == 0) {
            const float magnitude = std::ldexp(static_cast<float>(fraction), -24);
            return sign ? -magnitude : magnitude;
        }
        const auto float_exponent = exponent == 31 ? 255 : exponent + 112;
        return std::bit_cast<float>(sign | (float_exponent << 23) | (fraction << 13));
    }

  private:
    static std::uint16_t encode(float value) noexcept {
        const auto bits = std::bit_cast<std::uint32_t>(value);
        const auto sign = (bits >> 16) & 0x8000;
        const auto fraction = bits & 0x7fffff;
        const int exponent = static_cast<int>((bits >> 23) & 255) - 112;
        if (exponent >= 31) {
            const bool nan = exponent == 143 && fraction != 0;
            return static_cast<std::uint16_t>(sign | (nan ? 0x7e00 : 0x7c00));
        }
        if (exponent < -10)
            return static_cast<std::uint16_t>(sign);

        const auto significand = exponent <= 0 ? fraction | 0x800000 : fraction;
        const int shift = exponent <= 0 ? 14 - exponent : 13;
        const auto retained = significand >> shift;
        const auto midpoint = std::uint32_t{1} << (shift - 1);
        const auto remainder = significand & ((midpoint << 1) - 1);
        const bool round_up = remainder > midpoint || (remainder == midpoint && (retained & 1));
        const auto magnitude =
            (exponent > 0 ? std::uint32_t(exponent) << 10 : 0) + retained + round_up;
        return static_cast<std::uint16_t>(sign | magnitude);
    }

    std::uint16_t bits_{};
};
static_assert(sizeof(Half) == 2);
#endif

} // namespace photara_tensor
