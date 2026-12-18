#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

namespace photara::splat::test {
// Independent host ranking for both GPU backends, using double logarithms.
inline std::vector<int> gumbel_reference(const std::vector<float>& weights, std::size_t k,
                                         std::uint64_t seed) {
    std::vector<std::pair<double, int>> scores;
    for (std::size_t i = 0; i < weights.size(); ++i) {
        if (!std::isfinite(weights[i]) || !(weights[i] > 0))
            continue;
        auto x = seed + 0x9e3779b97f4a7c15ULL * (i + 1);
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        x ^= x >> 31;
        const float u = std::clamp((float(x >> 41) + .5F) * 0x1p-23F, 1e-7F, 1.F - 1e-7F);
        scores.emplace_back(std::log(double(weights[i])) - std::log(-std::log(double(u))), int(i));
    }
    std::sort(scores.begin(), scores.end(), std::greater<>());
    std::vector<int> indices(std::min(k, scores.size()));
    for (std::size_t i = 0; i < indices.size(); ++i)
        indices[i] = scores[i].second;
    return indices;
}
} // namespace photara::splat::test
