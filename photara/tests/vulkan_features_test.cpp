#include "features/features.hpp"
#include "features/vulkan_features.hpp"
#include "../src/features/vulkan/vk_context.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <future>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

namespace {

using namespace photara::features;

void test_buffer_pool() {
    if (!SiftVulkanExtractor::is_built()) return;
    using vulkan_backend::Context;
    auto& context = Context::get();
    const auto before = context.pool_stats();
    {
        std::vector<vulkan_backend::BufferRef> buffers;
        for (int i = 0; i < 12; ++i)
            buffers.push_back(context.allocate(1ULL << 20, false));
    }
    const auto after = context.pool_stats();
    if (after.device_live != before.device_live ||
        after.device_cached > Context::device_cache_limit ||
        after.host_cached > Context::host_cache_limit ||
        after.device_cached > before.device_cached + (2ULL << 20))
        throw std::runtime_error("Vulkan pool retained unbounded idle allocations");
    {
        // Oversized scratch must be freed rather than retained indefinitely.
        auto oversized = context.allocate(Context::device_cache_limit + 1, false);
    }
    const auto released = context.pool_stats();
    if (released.device_live != after.device_live ||
        released.device_cached != after.device_cached)
        throw std::runtime_error("Vulkan pool retained oversized scratch");
    // Distinct 16 MiB classes can share a power-of-two exponent. Returning
    // 48 MiB and then asking for 64 MiB must never reuse an undersized buffer.
    for (const auto mib : {17ULL, 33ULL, 49ULL, 129ULL, 157ULL, 261ULL}) {
        const auto bytes = mib << 20;
        const auto rounded = Context::allocation_size(bytes);
        if (rounded < bytes || rounded - bytes >= Context::large_allocation_granularity)
            throw std::runtime_error("Vulkan large allocation rounding wasted a size class");
        auto buffer = context.allocate(bytes, false);
        if (buffer->size_bytes() != rounded)
            throw std::runtime_error("Vulkan pool returned an incorrect size class");
    }
}

std::vector<std::uint8_t> make_image(
    std::uint32_t width, std::uint32_t height, std::uint32_t seed,
    std::uint32_t shift_x, std::uint32_t shift_y,
    std::vector<std::uint8_t>& reference) {
    std::mt19937 random(seed);
    reference.assign(static_cast<std::size_t>(width) * height, 0);
    for (auto& pixel : reference) pixel = static_cast<std::uint8_t>(random() & 0xffU);
    std::vector<std::uint8_t> shifted(reference.size(), 0);
    for (std::uint32_t y = shift_y; y < height; ++y) {
        for (std::uint32_t x = shift_x; x < width; ++x) {
            shifted[static_cast<std::size_t>(y) * width + x] =
                reference[static_cast<std::size_t>(y - shift_y) * width + x - shift_x];
        }
    }
    return shifted;
}

// Deterministic textured image (smooth structure + blobs + a little noise),
// matching the generator used by photara_vulkan_features_parity. Uniform noise
// is sensitive to floating-point differences near the DoG detection threshold.
// The current native CUDA engine uses guarded border reads; determinism is
// checked below separately from cross-backend numerical agreement.
std::vector<std::uint8_t> make_textured_image(std::uint32_t width,
                                              std::uint32_t height,
                                              std::uint32_t seed) {
    std::mt19937 random(seed);
    std::uniform_real_distribution<float> unit(0.0F, 1.0F);
    struct Blob {
        float x, y, radius, amplitude;
    };
    std::vector<Blob> blobs;
    for (int i = 0; i < 220; ++i) {
        Blob blob;
        blob.x = unit(random) * width;
        blob.y = unit(random) * height;
        blob.radius = 4.0F + unit(random) * 40.0F;
        blob.amplitude = (unit(random) - 0.5F) * 1.4F;
        blobs.push_back(blob);
    }
    std::vector<std::uint8_t> image(static_cast<std::size_t>(width) * height);
    for (std::uint32_t y = 0; y < height; ++y) {
        for (std::uint32_t x = 0; x < width; ++x) {
            const float fx = static_cast<float>(x);
            const float fy = static_cast<float>(y);
            float value = 0.5F + 0.10F * std::sin(fx * 0.021F) * std::cos(fy * 0.017F) +
                          0.06F * std::sin((fx + fy) * 0.045F);
            for (const auto& blob : blobs) {
                const float dx = fx - blob.x, dy = fy - blob.y;
                value += blob.amplitude *
                         std::exp(-(dx * dx + dy * dy) /
                                  (2.0F * blob.radius * blob.radius));
            }
            value += ((static_cast<int>(x / 37) + static_cast<int>(y / 41)) & 1)
                         ? 0.05F
                         : -0.05F;
            value += (unit(random) - 0.5F) * 0.02F;
            value = std::min(1.0F, std::max(0.0F, value));
            image[static_cast<std::size_t>(y) * width + x] =
                static_cast<std::uint8_t>(value * 255.0F + 0.5F);
        }
    }
    return image;
}

MatchSet oracle(const FeatureSet& query, const FeatureSet& train, bool mutual, float ratio = .8F) {
    auto direction = [ratio](const FeatureSet& a, const FeatureSet& b) {
        std::vector<int> out(a.keypoints.size(), -1);
        for (std::size_t i = 0; i < a.keypoints.size(); ++i) {
            int best = 0, second = 0, index = -1;
            for (std::size_t j = 0; j < b.keypoints.size(); ++j) {
                int dot = 0;
                for (int k = 0; k < 128; ++k)
                    dot += int(a.descriptors_u8[i * 128 + k]) *
                           int(b.descriptors_u8[j * 128 + k]);
                if (dot > best) {
                    second = best;
                    best = dot;
                    index = static_cast<int>(j);
                } else {
                    second = std::max(second, dot);
                }
            }
            const float d = static_cast<float>(std::acos(std::min(best / 262144.0, 1.0)));
            const float d2 =
                static_cast<float>(std::acos(std::min(second / 262144.0, 1.0)));
            if (d < 0.7F && d < ratio * d2) out[i] = index;
        }
        return out;
    };
    const auto rows = direction(query, train);
    const auto cols = direction(train, query);
    MatchSet out;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        if (rows[i] >= 0 && (!mutual || cols[rows[i]] == int(i)))
            out.matches.push_back({FeatureIndex(i), FeatureIndex(rows[i]), 1.0F});
    }
    return out;
}

void require_same_matches(const MatchSet& a, const MatchSet& b, const char* what) {
    auto keys = [](const MatchSet& m) {
        std::vector<std::pair<FeatureIndex, FeatureIndex>> v;
        for (const auto& x : m.matches) v.emplace_back(x.query, x.train);
        std::sort(v.begin(), v.end());
        return v;
    };
    if (keys(a) != keys(b)) {
        std::cerr << what << ": correspondence mismatch ("
                  << a.matches.size() << " vs " << b.matches.size() << ")\n";
        throw std::runtime_error(what);
    }
}

void test_match_wave_capabilities() {
    VkPhysicalDeviceLimits limits{};
    limits.maxComputeWorkGroupInvocations = limits.maxComputeWorkGroupSize[0] = 512;
    VkPhysicalDeviceSubgroupProperties subgroup{};
    subgroup.subgroupSize = 32;
    subgroup.supportedStages = VK_SHADER_STAGE_COMPUTE_BIT;
    subgroup.supportedOperations = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
                                   VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
    const auto check = [&](bool expected) {
        if (vulkan_backend::supports_match_wave(limits, subgroup) != expected)
            throw std::runtime_error("Incorrect SIFT wave matcher capability check");
    };
    check(true);
    limits.maxComputeWorkGroupInvocations = 256;
    check(false);
    limits.maxComputeWorkGroupInvocations = 512;
    limits.maxComputeWorkGroupSize[0] = 256;
    check(false);
    limits.maxComputeWorkGroupSize[0] = 512;
    subgroup.subgroupSize = 64;
    check(false);
    subgroup.subgroupSize = 32;
    for (const auto op : {VK_SUBGROUP_FEATURE_ARITHMETIC_BIT, VK_SUBGROUP_FEATURE_SHUFFLE_BIT}) {
        subgroup.supportedOperations ^= op;
        check(false);
        subgroup.supportedOperations ^= op;
    }
    subgroup.supportedStages = VK_SHADER_STAGE_FRAGMENT_BIT;
    check(false);
}

void test_matcher_ratio_boundary() {
    FeatureSet query;
    query.image_width = query.image_height = 512;
    query.descriptor_dimension = 128;
    query.storage = DescriptorStorage::uint8;
    query.keypoints.resize(1);
    query.descriptors_u8.resize(128);
    std::fill_n(query.descriptors_u8.begin(), 64, 64);
    query.descriptors_u8[64] = 1;
    FeatureSet train = query;
    train.keypoints.resize(2);
    train.descriptors_u8.resize(256);
    const auto check = [&](float ratio, int first, int second) {
        // 64 * sum(descriptor[0..63]) + descriptor[64] gives the exact desired dot product.
        int offset = 0;
        for (const int dot : {first, second}) {
            const int sum = dot / 64;
            for (int j = 0; j < 64; ++j)
                train.descriptors_u8[offset + j] = static_cast<std::uint8_t>(sum / 64 + (j < sum % 64));
            train.descriptors_u8[offset + 64] = static_cast<std::uint8_t>(dot % 64);
            offset += 128;
        }
        train.mark_descriptors_modified();
        VulkanMutualRatioMatcherOptions options;
        options.ratio_threshold = ratio;
        VulkanMutualRatioMatcher matcher(options);
        require_same_matches(matcher.match(query, train), oracle(query, train, true, ratio),
                             "CUDA angular threshold parity");
    };
    check(.8F, 200763, 168427);
    check(.8F, 200764, 168427);
    check(.85F, 200517, 178187);
    check(.85F, 200516, 178187);
    check(.8F, 262145, 262143); // Saturates the best angular distance to zero.
}

void test_matcher_float_tail() {
    // Put the only two valid matches on opposite sides of both tile boundaries.
    const auto make = [](std::size_t count) {
        FeatureSet features;
        features.image_width = features.image_height = 512;
        features.descriptor_dimension = 128;
        features.keypoints.resize(count);
        features.descriptors.resize(count * 128);
        std::fill_n(features.descriptors.end() - 192, 128, .125F);
        return features;
    };
    auto query = make(513);
    auto train = make(33);
    auto query_u8 = query;
    auto train_u8 = train;
    query_u8.compress_descriptors_u8();
    train_u8.compress_descriptors_u8();
    VulkanMutualRatioMatcher matcher;
    const std::vector<FeatureMatcher::Pair> pairs{
        {&query, &train}, {&query_u8, &train}, {&query, &train_u8}, {&query, &train}};
    const MatchSet expected{{{511, 31, 1.F}, {512, 32, 1.F}}};
    for (const auto& result : matcher.match_batch(pairs))
        require_same_matches(result, expected, "mixed float and byte descriptor tails");
    if (query.storage != DescriptorStorage::float32 || train.storage != DescriptorStorage::float32 ||
        query.descriptors != make(513).descriptors || train.descriptors != make(33).descriptors)
        throw std::runtime_error("Vulkan matcher changed the input descriptors");

    std::fill_n(query.descriptors.end() - 128, 64, 0.F);
    query.mark_descriptors_modified();
    require_same_matches(matcher.match(query, train), MatchSet{{{511, 31, 1.F}}},
                         "float descriptor cache invalidation");
    query.compress_descriptors_u8();
    std::fill(query.descriptors_u8.begin(), query.descriptors_u8.end(), 0);
    query.mark_descriptors_modified();
    require_same_matches(matcher.match(query, train), {}, "float to byte storage change");
}

void test_matcher() {
    if (!VulkanMutualRatioMatcher::is_built()) {
        std::cout << "vulkan matcher: backend not built\n";
        return;
    }
    test_matcher_ratio_boundary();
    test_matcher_float_tail();
    constexpr std::uint32_t width = 512, height = 384;
    std::vector<std::uint8_t> first;
    const auto second =
        make_image(width, height, 1234, 7, 5, first);

    FeatureSet query, train;
    if (SiftGpuExtractor::is_built()) {
        SiftGpuExtractor extractor;
        if (extractor.is_available()) {
            query = extractor.extract_gray(first, width, height);
            train = extractor.extract_gray(second, width, height);
        }
    }
    if (query.keypoints.empty()) {
        SiftOptions options;
        options.maximum_features = 3000;
        SiftExtractor extractor(options);
        query = extractor.extract_gray(first, width, height);
        train = extractor.extract_gray(second, width, height);
    }
    query.compress_descriptors_u8();
    train.compress_descriptors_u8();

    for (const bool mutual : {false, true}) {
        VulkanMutualRatioMatcherOptions options;
        options.mutual_check = mutual;
        VulkanMutualRatioMatcher matcher(options);
        require_same_matches(matcher.match(query, train),
                             oracle(query, train, mutual),
                             "vulkan matcher oracle parity");
    }

    VulkanMutualRatioMatcherOptions options;
    const auto matcher_baseline = vulkan_backend::Context::get().pool_stats();
    VulkanMutualRatioMatcher matcher(options);
    FeatureSet small = query, tail = train, empty = query;
    small.keypoints.resize(33);
    small.descriptors_u8.resize(33 * 128);
    small.mark_descriptors_modified();
    tail.keypoints.resize(65);
    tail.descriptors_u8.resize(65 * 128);
    tail.mark_descriptors_modified();
    empty.keypoints.clear();
    empty.descriptors_u8.clear();
    empty.mark_descriptors_modified();
    std::copy_n(small.descriptors_u8.begin(), 128, tail.descriptors_u8.begin());
    std::copy_n(small.descriptors_u8.begin(), 128, tail.descriptors_u8.begin() + 128);
    std::vector<FeatureMatcher::Pair> batch{
        {&small, &tail}, {&tail, &small}, {&empty, &small}, {&small, &empty}};
    for (int i = 0; i < 9; ++i) batch.emplace_back(&small, &tail);
    const auto out = matcher.match_batch(batch);
    for (std::size_t i = 0; i < batch.size(); ++i)
        require_same_matches(out[i], oracle(*batch[i].first, *batch[i].second, true),
                             "vulkan matcher batch parity");
    std::fill(small.descriptors_u8.begin(), small.descriptors_u8.end(), 0);
    small.mark_descriptors_modified();
    require_same_matches(matcher.match(small, tail), oracle(small, tail, true),
                         "vulkan matcher zero descriptors");
    // Worker clones must share one cache while generation changes and cache
    // clears remain serialized with GPU use. Keep clones alive when measuring
    // live memory so independent per-worker mirrors cannot pass this check.
    const auto expected = oracle(query, train, true);
    require_same_matches(matcher.match(query, train), expected, "shared matcher warmup");
    auto& context = vulkan_backend::Context::get();
    const auto before_clones = context.pool_stats().device_live;
    std::vector<std::unique_ptr<FeatureMatcher>> clones;
    std::vector<std::future<void>> jobs;
    for (int i = 0; i < 8; ++i) clones.push_back(matcher.clone());
    for (auto& clone : clones) {
        jobs.push_back(std::async(std::launch::async, [&, worker = clone.get()] {
            for (int pass = 0; pass < 3; ++pass) {
                worker->clear_prepared();
                require_same_matches(worker->match(query, train), expected,
                                     "concurrent shared matcher parity");
            }
        }));
    }
    for (auto& job : jobs) job.get();
    if (context.pool_stats().device_live != before_clones)
        throw std::runtime_error("Vulkan matcher clones duplicated descriptor cache");
    matcher.clear_prepared();
    const auto cleared = context.pool_stats();
    if (cleared.device_live != matcher_baseline.device_live ||
        cleared.host_live != matcher_baseline.host_live)
        throw std::runtime_error("Vulkan matcher retained a workspace or descriptor mirror");
    require_same_matches(matcher.match(query, train), expected,
                         "matcher workspace release/rebuild parity");
    // A partially populated 512-row workgroup must not emit column
    // partials for absent waves past the allocated per-pair workspace.
    FeatureSet partial = query;
    partial.keypoints.resize(513);
    partial.descriptors_u8.resize(513 * 128);
    partial.mark_descriptors_modified();
    const auto expected_partial = oracle(partial, partial, true);
    const std::vector<FeatureMatcher::Pair> repeated(8, {&partial, &partial});
    for (const auto& matched : matcher.match_batch(repeated))
        require_same_matches(matched, expected_partial, "vulkan partial query wave parity");

    std::cout << "vulkan matcher parity: ok (query=" << query.keypoints.size()
              << " train=" << train.keypoints.size() << ")\n";
}

void test_extractor() {
    if (!SiftVulkanExtractor::is_built()) {
        std::cout << "vulkan sift: backend not built\n";
        return;
    }
    SiftVulkanOptions options;
    options.maximum_features = 3000;
    SiftVulkanExtractor extractor(options);
    if (!extractor.is_available())
        throw std::runtime_error("vulkan_sift extractor unavailable");

    constexpr std::uint32_t width = 640, height = 480;
    std::vector<std::uint8_t> first;
    const auto second = make_image(width, height, 4321, 11, 8, first);
    {
        // Upright-descriptor control experiment: with orientation disabled,
        // corresponding descriptors must agree; otherwise the fault is in the
        // gradient/descriptor chain rather than orientation.
        SiftVulkanOptions upright_options;
        upright_options.maximum_features = 3000;
        upright_options.maximum_orientations = 0;
        SiftVulkanExtractor upright(upright_options);
        const auto u0 = upright.extract_gray(first, width, height);
        const auto u1 = upright.extract_gray(second, width, height);
        int pairs = 0;
        double similarity_sum = 0.0;
        for (std::size_t i = 0; i < u0.keypoints.size() && pairs < 200; ++i) {
            for (std::size_t j = 0; j < u1.keypoints.size(); ++j) {
                const auto& a = u0.keypoints[i];
                const auto& b = u1.keypoints[j];
                if (std::abs((b.x - a.x) - 11.0F) > 1.5F ||
                    std::abs((b.y - a.y) - 8.0F) > 1.5F)
                    continue;
                double dot = 0.0;
                for (int k = 0; k < 128; ++k)
                    dot += double(u0.descriptors[i * 128 + k]) *
                           double(u1.descriptors[j * 128 + k]);
                similarity_sum += dot;  // RootSIFT rows are L2 normalized.
                ++pairs;
                break;
            }
        }
        std::cout << "vulkan sift upright: pairs=" << pairs << " mean cosine="
                  << (pairs ? similarity_sum / pairs : 0.0) << '\n';
    }
    const auto begin = std::chrono::steady_clock::now();
    const auto features0 = extractor.extract_gray(first, width, height);
    const auto features1 = extractor.extract_gray(second, width, height);
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - begin)
                             .count();
    std::cout << "vulkan sift: features=" << features0.keypoints.size() << ","
              << features1.keypoints.size() << " (" << elapsed << " ms)\n";
    if (features0.keypoints.size() < 100 || features1.keypoints.size() < 100)
        throw std::runtime_error("vulkan sift produced too few features");
    if (features0.descriptor_dimension != 128 ||
        features0.descriptors.size() != features0.keypoints.size() * 128)
        throw std::runtime_error("vulkan sift descriptor layout mismatch");

    auto& context = vulkan_backend::Context::get();
    const auto workspace_bytes = context.pool_stats().device_live;
    std::vector<std::unique_ptr<FeatureExtractor>> clones;
    std::vector<std::future<void>> extraction_jobs;
    for (int i = 0; i < 4; ++i) clones.push_back(extractor.clone());
    for (auto& clone : clones) {
        extraction_jobs.push_back(std::async(std::launch::async, [&, worker = clone.get()] {
            const auto output = worker->extract_gray(first, width, height);
            if (output.descriptors != features0.descriptors ||
                output.keypoints.size() != features0.keypoints.size())
                throw std::runtime_error("Concurrent Vulkan extraction changed descriptors");
            for (std::size_t i = 0; i < output.keypoints.size(); ++i) {
                const auto& a = output.keypoints[i];
                const auto& b = features0.keypoints[i];
                if (a.x != b.x || a.y != b.y || a.scale != b.scale || a.orientation != b.orientation)
                    throw std::runtime_error("Concurrent Vulkan extraction changed keypoints");
            }
        }));
    }
    for (auto& job : extraction_jobs) job.get();
    if (context.pool_stats().device_live != workspace_bytes)
        throw std::runtime_error("Vulkan extractor clones duplicated rolling workspace");
    SiftVulkanExtractor::release_working_memory();
    if (context.pool_stats().device_live >= workspace_bytes)
        throw std::runtime_error("Vulkan SIFT workspace was retained between phases");
    if (extractor.extract_gray(first, width, height).descriptors != features0.descriptors)
        throw std::runtime_error("Releasing Vulkan SIFT scratch changed subsequent extraction");

    for (const auto& keypoint : features0.keypoints) {
        if (!(keypoint.x >= 0.F && keypoint.x < float(width)) ||
            !(keypoint.y >= 0.F && keypoint.y < float(height)) ||
            !(keypoint.scale > 0.F) ||
            !(keypoint.orientation >= 0.F && keypoint.orientation < 6.2831854F))
            throw std::runtime_error("vulkan sift keypoint out of range");
    }

    // Match the shifted pair with the Vulkan matcher; the displacement must
    // agree with the known shift.
    auto q = features0;
    auto t = features1;
    q.compress_descriptors_u8();
    t.compress_descriptors_u8();
    VulkanMutualRatioMatcher matcher;
    const auto self_matches = matcher.match(q, q);
    std::cout << "vulkan sift: self matches=" << self_matches.matches.size()
              << "/" << q.keypoints.size() << '\n';
    {
        // Descriptor-space diagnostic: for keypoint pairs at the known
        // displacement, compare descriptor cosine similarity.
        int pairs = 0;
        double similarity_sum = 0.0;
        double best = -1.0;
        double orientation_error = 0.0;
        double scale_ratio_sum = 0.0;
        for (std::size_t i = 0; i < q.keypoints.size() && pairs < 200; ++i) {
            for (std::size_t j = 0; j < t.keypoints.size(); ++j) {
                const auto& a = q.keypoints[i];
                const auto& b = t.keypoints[j];
                if (std::abs((b.x - a.x) - 11.0F) > 1.5F ||
                    std::abs((b.y - a.y) - 8.0F) > 1.5F ||
                    std::abs(b.scale - a.scale) > 0.15F * a.scale)
                    continue;
                double dot = 0.0;
                double na = 0.0;
                double nb = 0.0;
                for (int k = 0; k < 128; ++k) {
                    const double va = features0.descriptors[i * 128 + k];
                    const double vb = features1.descriptors[j * 128 + k];
                    dot += va * vb;
                    na += va * va;
                    nb += vb * vb;
                }
                const double similarity = dot / std::sqrt(std::max(na * nb, 1e-12));
                similarity_sum += similarity;
                best = std::max(best, similarity);
                double orientation_delta = std::abs(a.orientation - b.orientation);
                orientation_delta = std::min(orientation_delta,
                                             6.2831853 - orientation_delta);
                orientation_error += orientation_delta;
                scale_ratio_sum += b.scale / a.scale;
                ++pairs;
                break;
            }
        }
        std::cout << "vulkan sift: correspondence pairs=" << pairs
                  << " mean cosine=" << (pairs ? similarity_sum / pairs : 0.0)
                  << " best=" << best
                  << " mean orientation error=" << (pairs ? orientation_error / pairs : 0.0)
                  << " mean scale ratio=" << (pairs ? scale_ratio_sum / pairs : 0.0)
                  << '\n';
    }
    const auto matches = matcher.match(q, t);
    require_same_matches(matcher.match(features0, features1), matches,
                         "direct Vulkan SIFT float descriptor matching");
    std::cout << "vulkan sift: matches=" << matches.matches.size() << '\n';
    if (matches.matches.size() < 60)
        throw std::runtime_error("vulkan sift shift matching failed");
    int inliers = 0;
    for (const auto& match : matches.matches) {
        const auto& a = q.keypoints[match.query];
        const auto& b = t.keypoints[match.train];
        if (std::abs((b.x - a.x) - 11.0F) < 2.5F &&
            std::abs((b.y - a.y) - 8.0F) < 2.5F)
            ++inliers;
    }
    std::cout << "vulkan sift: shift inliers=" << inliers << "/"
              << matches.matches.size() << '\n';
    if (inliers < 50)
        throw std::runtime_error("vulkan sift shift geometry mismatch");
}

void test_against_siftgpu() {
    if (!SiftGpuExtractor::is_built() || !SiftVulkanExtractor::is_built()) return;
    SiftGpuExtractor cuda_extractor;
    if (!cuda_extractor.is_available()) return;
    SiftVulkanOptions options;
    SiftVulkanExtractor vulkan_extractor(options);
    if (!vulkan_extractor.is_available()) return;

    constexpr std::uint32_t width = 640, height = 480;
    std::vector<std::uint8_t> first;
    const auto second = make_image(width, height, 4321, 11, 8, first);
    const auto cuda0 = cuda_extractor.extract_gray(first, width, height);
    const auto vk0 = vulkan_extractor.extract_gray(first, width, height);
    const auto cuda1 = cuda_extractor.extract_gray(second, width, height);
    const auto vk1 = vulkan_extractor.extract_gray(second, width, height);
    std::cout << "siftgpu vs vulkan: " << cuda0.keypoints.size() << " vs "
              << vk0.keypoints.size() << " features\n";

    // Feature-level parity: the Vulkan translation must reproduce the SiftGPU
    // keypoint set (the same DoG extrema, sub-pixel offsets and orientations).
    // Both native backends guard pyramid-border reads. CUDA must reproduce
    // this fixture exactly across runs; cross-backend comparisons allow the
    // floating-point tolerances asserted below.
    {
        const auto counts = [](const FeatureSet& a, const FeatureSet& b) {
            return double(std::min(a.keypoints.size(), b.keypoints.size())) /
                   double((std::max)(std::size_t{1},
                                     (std::max)(a.keypoints.size(),
                                                b.keypoints.size())));
        };
        const auto textured = make_textured_image(width, height, 20260929);
        const auto cuda_textured = cuda_extractor.extract_gray(textured, width, height);
        const auto vulkan_textured =
            vulkan_extractor.extract_gray(textured, width, height);
        std::size_t reproduced = 0;
        for (const auto& key : vulkan_textured.keypoints) {
            for (const auto& other : cuda_textured.keypoints) {
                if (std::abs(other.scale - key.scale) > 0.02F * key.scale) continue;
                if (std::abs(other.x - key.x) <= 0.5F &&
                    std::abs(other.y - key.y) <= 0.5F) {
                    ++reproduced;
                    break;
                }
            }
        }
        const auto again = cuda_extractor.extract_gray(textured, width, height);
        if (again.keypoints.size() != cuda_textured.keypoints.size() ||
            again.descriptors != cuda_textured.descriptors)
            throw std::runtime_error("CUDA SIFT extraction is not deterministic");
        for (std::size_t i = 0; i < again.keypoints.size(); ++i) {
            const auto& a = again.keypoints[i];
            const auto& b = cuda_textured.keypoints[i];
            if (a.x != b.x || a.y != b.y || a.scale != b.scale ||
                a.orientation != b.orientation)
                throw std::runtime_error("CUDA SIFT keypoints are not deterministic");
        }
        if (cuda_textured.keypoints.size() != vulkan_textured.keypoints.size() ||
            cuda_textured.descriptors.size() != vulkan_textured.descriptors.size())
            throw std::runtime_error("CUDA SIFT feature count differs from Vulkan SIFT");
        std::size_t close = 0;
        double cosine_sum = 0.0;
        double worst_position = 0.0;
        for (std::size_t i = 0; i < vulkan_textured.keypoints.size(); ++i) {
            const auto& key = vulkan_textured.keypoints[i];
            const auto& other = cuda_textured.keypoints[i];
            const double dx = std::abs(other.x - key.x);
            const double dy = std::abs(other.y - key.y);
            worst_position = std::max(worst_position, std::max(dx, dy));
            const bool scale_ok =
                std::abs(other.scale - key.scale) <= 0.02F * std::abs(key.scale);
            if (dx <= 0.01 && dy <= 0.01 && scale_ok) ++close;
            double dot = 0.0, na = 0.0, nb = 0.0;
            const float* da = vulkan_textured.descriptors.data() + i * 128;
            const float* db = cuda_textured.descriptors.data() + i * 128;
            for (int column = 0; column < 128; ++column) {
                dot += static_cast<double>(da[column]) * db[column];
                na += static_cast<double>(da[column]) * da[column];
                nb += static_cast<double>(db[column]) * db[column];
            }
            cosine_sum += dot / std::sqrt(std::max(na * nb, 1e-24));
        }
        const double position_ratio =
            double(close) / double((std::max)(std::size_t{1},
                                              vulkan_textured.keypoints.size()));
        const double mean_cosine =
            cosine_sum / double((std::max)(std::size_t{1}, vulkan_textured.keypoints.size()));
        const double count_ratio = counts(vulkan_textured, cuda_textured);
        std::cout << "keypoint parity (textured): cuda "
                  << cuda_textured.keypoints.size() << " vulkan "
                  << vulkan_textured.keypoints.size() << ", count ratio "
                  << count_ratio << ", position agreement " << position_ratio
                  << ", mean cosine " << mean_cosine
                  << ", worst position " << worst_position << '\n';
        if (position_ratio < 0.99)
            throw std::runtime_error(
                "CUDA SIFT keypoint positions differ from Vulkan SIFT");
        if (mean_cosine < 0.999)
            throw std::runtime_error(
                "CUDA SIFT descriptors differ from Vulkan SIFT");
    }

    // Cross-backend matching: vulkan features of the reference against siftgpu
    // features of the shifted image. Both describe the same content, so the
    // matches must recover the shift.
    auto q = vk0;
    auto t = cuda1;
    q.compress_descriptors_u8();
    t.compress_descriptors_u8();
    VulkanMutualRatioMatcher matcher;
    const auto matches = matcher.match(q, t);
    int inliers = 0;
    for (const auto& match : matches.matches) {
        const auto& a = q.keypoints[match.query];
        const auto& b = t.keypoints[match.train];
        if (std::abs((b.x - a.x) - 11.0F) < 3.0F &&
            std::abs((b.y - a.y) - 8.0F) < 3.0F)
            ++inliers;
    }
    std::cout << "cross-backend matches=" << matches.matches.size()
              << " shift inliers=" << inliers << '\n';
    if (inliers < 40)
        throw std::runtime_error("vulkan/cuda cross-backend descriptor mismatch");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const bool growth = argc == 4 && std::string_view(argv[1]) == "--benchmark-matcher-growth";
        if (argc == 4 && (std::string_view(argv[1]) == "--benchmark-matcher" || growth)) {
            const auto count = std::stoul(argv[2]);
            const auto rounds = std::stoul(argv[3]);
            if (count < 2 || count > 40000 || rounds == 0)
                throw std::invalid_argument("Invalid matcher benchmark size/rounds");
            FeatureSet query;
            query.image_width = query.image_height = 1000;
            query.descriptor_dimension = 128;
            query.metric = DescriptorMetric::l2_root;
            query.storage = DescriptorStorage::uint8;
            query.keypoints.resize(count);
            query.descriptors_u8.resize(count * 128);
            std::mt19937 random(20261021);
            for (std::size_t i = 0; i < count; ++i) {
                float values[128], norm = 0;
                for (auto& v : values) { v = float(random() % 80); norm += v * v; }
                const float scale = 512.0F / std::sqrt(norm);
                for (std::size_t k = 0; k < 128; ++k)
                    query.descriptors_u8[i * 128 + k] =
                        static_cast<std::uint8_t>(std::round(values[k] * scale));
            }
            query.mark_descriptors_modified();
            FeatureSet train = query;
            VulkanMutualRatioMatcherOptions options;
            options.maximum_features = count;
            auto matcher = std::make_unique<VulkanMutualRatioMatcher>(options);
            std::vector<FeatureMatcher::Pair> pairs(8, {&query, &train});
            std::size_t shift = 0;
            const auto check = [&](const std::vector<MatchSet>& outputs) {
                for (const auto& output : outputs) {
                    if (output.matches.size() != count)
                        throw std::runtime_error("Benchmark self-match count changed");
                    for (const auto& match : output.matches)
                        if ((std::size_t(match.query) + shift) % count != std::size_t(match.train))
                            throw std::runtime_error("Benchmark self-match index changed");
                }
            };
            check(matcher->match_batch(pairs));
            for (int sample = 0; sample < 3; ++sample) {
                if (growth) matcher = std::make_unique<VulkanMutualRatioMatcher>(options);
                const auto start = std::chrono::steady_clock::now();
                for (std::size_t i = 0; i < rounds; ++i) {
                    if (growth) {
                        std::rotate(query.descriptors_u8.begin(), query.descriptors_u8.begin() + 128,
                                    query.descriptors_u8.end());
                        query.mark_descriptors_modified();
                        shift = (shift + 1) % count;
                    }
                    check(matcher->match_batch(pairs));
                }
                const auto elapsed = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - start).count();
                const auto stats = vulkan_backend::Context::get().pool_stats();
                std::cout << "matcher_benchmark count=" << count << " pairs=" << rounds * 8
                          << " sample=" << sample << " seconds=" << elapsed
                          << " device_live=" << stats.device_live
                          << " device_peak=" << stats.device_peak
                          << " device_cached=" << stats.device_cached << '\n';
            }
            return 0;
        }
        if (argc >= 4 && std::string_view(argv[1]) == "--snapshot") {
            SiftVulkanOptions options;
            options.maximum_features = std::stoul(argv[2]);
            SiftVulkanExtractor extractor(options);
            const auto hash = [](const void* data, std::size_t bytes) {
                auto* values = static_cast<const unsigned char*>(data);
                std::uint64_t value = 14695981039346656037ULL;
                for (std::size_t i = 0; i < bytes; ++i) {
                    value ^= values[i]; value *= 1099511628211ULL;
                }
                return value;
            };
            for (int i = 3; i < argc; ++i) {
                auto features = extractor.extract_file(std::filesystem::path(argv[i]));
                const auto floats = hash(features.descriptors.data(), features.descriptors.size()*sizeof(float));
                std::vector<float> keys;
                for (const auto& k : features.keypoints)
                    keys.insert(keys.end(), {k.x,k.y,k.scale,k.orientation,k.response});
                features.compress_descriptors_u8();
                std::cout << std::filesystem::path(argv[i]).filename().string() << ' '
                          << features.keypoints.size() << ' ' << hash(keys.data(),keys.size()*sizeof(float))
                          << ' ' << floats << ' ' << hash(features.descriptors_u8.data(),features.descriptors_u8.size()) << '\n';
            }
            return 0;
        }
        if (argc != 1) throw std::invalid_argument(
            "Use --snapshot MAX_FEATURES IMAGE... or --benchmark-matcher FEATURES ROUNDS");
        test_match_wave_capabilities();
        test_buffer_pool();
        test_matcher();
        test_extractor();
        test_against_siftgpu();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "vulkan features test failed: " << error.what() << '\n';
        return 1;
    }
}
