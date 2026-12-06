#pragma once
#include "photara_tensor/vulkan/ops.hpp"
#include "photara_tensor/cuda_runtime.hpp"
#include <bit>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace photara::tensor {
using Operation = photara_tensor::vulkan::ElementwiseOp;

inline __host__ __device__ std::uint32_t float_magnitude_bits(float value) {
#ifdef __CUDA_ARCH__
    return __float_as_uint(value) & 0x7fffffffU;
#else
    return std::bit_cast<std::uint32_t>(value) & 0x7fffffffU;
#endif
}

template<class T> __host__ __device__ T evaluate(Operation op, T x, T y) {
    switch (op) {
    case Operation::Add: return x + y;
    case Operation::Sub: return x - y;
    case Operation::Mul: return x * y;
    case Operation::Div:
        if constexpr (std::is_integral_v<T>) {
            if (!y) return 0;
        }
        return x / y;
    case Operation::Mod:
        if constexpr (std::is_integral_v<T>) return y ? x % y : 0;
        else return fmodf(x, y);
    case Operation::Minimum: return x < y ? x : y;
    case Operation::Maximum: return x > y ? x : y;
    case Operation::Not: return !x;
    case Operation::And: return x && y;
    case Operation::Or: return x || y;
    case Operation::Xor: return bool(x) != bool(y);
    case Operation::Eq: return x == y;
    case Operation::Ne: return x != y;
    case Operation::Lt: return x < y;
    case Operation::Le: return x <= y;
    case Operation::Gt: return x > y;
    case Operation::Ge: return x >= y;
    case Operation::Abs: return x < 0 ? -x : x;
    case Operation::Neg: return -x;
    case Operation::Sign: return (x > 0) - (x < 0);
    case Operation::Square: return x * x;
    case Operation::Relu: return x > 0 ? x : T(0);
    case Operation::Pow: return powf(x, y);
    case Operation::Exp: return expf(x);
    case Operation::Exp2: return exp2f(x);
    case Operation::Log: return logf(x);
    case Operation::Log2: return log2f(x);
    case Operation::Log10: return log10f(x);
    case Operation::Log1p: return log1pf(x);
    case Operation::Sqrt: return sqrtf(x);
    case Operation::Rsqrt: return 1.f / sqrtf(x);
    case Operation::Reciprocal: return 1.f / x;
    case Operation::Sin: return sinf(x);
    case Operation::Cos: return cosf(x);
    case Operation::Tan: return tanf(x);
    case Operation::Asin: return asinf(x);
    case Operation::Acos: return acosf(x);
    case Operation::Atan: return atanf(x);
    case Operation::Sinh: return sinhf(x);
    case Operation::Cosh: return coshf(x);
    case Operation::Tanh: return tanhf(x);
    case Operation::Sigmoid: return 1.f / (1.f + expf(-float(x)));
    case Operation::Swish: return x / (1.f + expf(-float(x)));
    case Operation::Gelu: return 0.5f * x * (1.f + tanhf(0.79788456f * (x + 0.044715f * x*x*x)));
    case Operation::Floor: return floorf(x);
    case Operation::Ceil: return ceilf(x);
    case Operation::Round: return roundf(x);
    case Operation::Trunc: return truncf(x);
    case Operation::IsNan:
        if constexpr (std::is_same_v<T, float>)
            return float_magnitude_bits(x) > 0x7f800000U;
        return 0;
    case Operation::IsInf:
        if constexpr (std::is_same_v<T, float>)
            return float_magnitude_bits(x) == 0x7f800000U;
        return 0;
    case Operation::IsFinite:
        if constexpr (std::is_same_v<T, float>)
            return float_magnitude_bits(x) < 0x7f800000U;
        return 1;
    default: return x;
    }
}
template<class T, class Out> struct EvaluateAt {
    Operation op;
    const T* left;
    const T* right;
    Out* output;
    T scalar;
    __host__ __device__ void operator()(size_t i) const {
        output[i] = static_cast<Out>(evaluate(op, left[i], right ? right[i] : scalar));
    }
};
#ifndef PHOTARA_TENSOR_NO_CUDA
template<class T, class Out>
void evaluate_cuda(EvaluateAt<T, Out> operation, size_t count, cudaStream_t stream);
#endif
}
