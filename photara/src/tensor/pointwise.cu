#include "photara_tensor/pointwise.hpp"
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/system/cuda/execution_policy.h>

namespace photara::tensor {
template<class T, class Out>
void evaluate_cuda(EvaluateAt<T, Out> operation, size_t count, cudaStream_t stream) {
    thrust::for_each_n(thrust::cuda::par.on(stream), thrust::counting_iterator<size_t>{0}, count, operation);
}
#define EVALUATE(T, Out) template void evaluate_cuda(EvaluateAt<T, Out>, size_t, cudaStream_t);
EVALUATE(float, float)
EVALUATE(float, uint8_t)
EVALUATE(int, int)
EVALUATE(int, uint8_t)
EVALUATE(int64_t, int64_t)
EVALUATE(int64_t, uint8_t)
EVALUATE(uint8_t, uint8_t)
#undef EVALUATE
}
