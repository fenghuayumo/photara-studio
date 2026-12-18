#include "features/vulkan_features.hpp"
#include "vk_context.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace photara::features {
namespace {

using vulkan_backend::BufferBinding;
using vulkan_backend::BufferRef;
using vulkan_backend::Context;
using vulkan_backend::Shader;

std::size_t padded(std::size_t count) { return (count + 31) / 32 * 32; }

struct TilesPush {
    std::uint32_t query_count;
    std::uint32_t train_count;
    std::uint32_t mutual;
    std::uint32_t pad0;
};

struct FinishPush {
    std::uint32_t query_count;
    std::uint32_t train_count;
    std::uint32_t row_chunks;
    std::uint32_t col_chunks;
    float ratio;
    float mutual;
    std::uint32_t output_offset;
    std::uint32_t pad1;
};

BufferBinding binding(const BufferRef& buffer, VkDeviceSize offset = 0) {
    return BufferBinding{buffer->handle(), offset, VK_WHOLE_SIZE};
}

}  // namespace

class VulkanMutualRatioMatcher::Impl {
public:
    explicit Impl(VulkanMutualRatioMatcherOptions value) : options(std::move(value)) {
        if (!(options.ratio_threshold > 0.0F && options.ratio_threshold <= 1.0F) ||
            options.maximum_features < 2)
            throw std::invalid_argument("Invalid Vulkan matcher options");
        context = &Context::get();
        const auto properties = context->memory_properties();
        std::uint64_t device_bytes = 0;
        for (std::uint32_t heap = 0; heap < properties.memoryHeapCount; ++heap) {
            if ((properties.memoryHeaps[heap].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0)
                device_bytes += properties.memoryHeaps[heap].size;
        }
        budget = std::min<std::uint64_t>(768ULL << 20, device_bytes / 8);
        const std::uint64_t minimum = 2ULL * padded(options.maximum_features) * 128;
        if (budget < minimum)
            throw std::runtime_error("Insufficient Vulkan descriptor cache memory");
        initial_capacity = std::min<std::uint64_t>(
            budget, std::max<std::uint64_t>(minimum, 4ULL << 20));
    }

    void prepare_angular_distances() {
        if (angular_distances.valid()) return;
        // CUDA rounds a double-precision acos to float. Quantized descriptors
        // have just 512² unsaturated dot products, even on devices without FP64.
        constexpr std::size_t scale = 512 * 512;
        constexpr auto bytes = scale * sizeof(float);
        auto upload = context->allocate(bytes, true);
        auto* angles = static_cast<float*>(upload->mapped_host());
        for (std::size_t dot = 0; dot < scale; ++dot)
            angles[dot] = static_cast<float>(std::acos(static_cast<double>(dot) / scale));
        upload->flush(0, bytes);
        auto table = context->allocate(bytes, false);
        context->begin();
        context->queue_upload(*upload, 0, bytes, *table, 0);
        context->submit_and_wait();
        angular_distances = std::move(table);
    }

    struct Entry {
        std::size_t offset;
        std::size_t bytes;
        std::uint64_t generation;
        DescriptorStorage storage;
    };

    // Grows the host-visible descriptor mirror so that `bytes` more descriptors
    // fit. Growth copies the used prefix, keeping every cached offset valid, and
    // happens before a batch is recorded, where the queue is idle. Allocating
    // the whole budget up front would reserve hundreds of megabytes even for
    // small scenes. All worker clones share this mirror and its device cache.
    void ensure_capacity(std::size_t bytes) {
        if (descriptors.valid() && used + bytes <= capacity) return;
        if (used + bytes > budget) {
            cache.clear();
            used = 0;
            pending_prefix_upload = 0;
            // Eviction invalidates offsets, not the allocation. Reuse the
            // mirror instead of allocating another full-capacity copy.
            if (descriptors.valid() && bytes <= capacity) return;
        }
        if (used + bytes > budget)
            throw std::invalid_argument(
                "Vulkan matching pair exceeds descriptor budget");
        std::size_t next = capacity != 0 ? capacity : initial_capacity;
        const std::size_t needed = used + bytes;
        while (next < needed) next = std::min<std::size_t>(budget, next * 2);
        // Cache growth temporarily needs both descriptor allocations. Drop
        // inactive partials first so their reuse does not increase that peak.
        row_partials = {};
        col_partials = {};
        BufferRef grown_staging = context->allocate(next, true);
        BufferRef grown_device = context->allocate(next, false);
        if (staging.valid() && used > 0) {
            std::memcpy(grown_staging->mapped_host(), staging->mapped_host(), used);
            grown_staging->flush(0, used);
        }
        staging = std::move(grown_staging);
        descriptors = std::move(grown_device);
        pending_prefix_upload = used;
        capacity = next;
    }

    struct Reservation {
        std::size_t offset{};
    };

    // Reserves (or reuses) a padded device range for one FeatureSet and stages
    // new descriptors for a transfer into the device-local cache.
    Reservation reserve(const FeatureSet& features) {
        const std::size_t payload = features.keypoints.size() * 128;
        const auto found = cache.find(features.descriptor_identity);
        if (found != cache.end() &&
            found->second.generation == features.descriptor_generation &&
            found->second.storage == features.storage &&
            found->second.bytes == payload)
            return {found->second.offset};
        const std::size_t bytes = padded(features.keypoints.size()) * 128;
        if (!staging.valid() || !descriptors.valid() || used + bytes > capacity)
            throw std::logic_error("Vulkan descriptor mirror is too small");
        const std::size_t offset = used;
        std::uint8_t* destination =
            static_cast<std::uint8_t*>(staging->mapped_host()) + offset;
        if (features.storage == DescriptorStorage::float32) {
            // Use the CUDA frontend's quantization once per cache miss, keeping
            // both the original float input and its cache identity intact.
            FeatureSet quantized = features;
            quantized.compress_descriptors_u8();
            std::memcpy(destination, quantized.descriptors_u8.data(), payload);
        } else {
            std::memcpy(destination, features.descriptors_u8.data(), payload);
        }
        std::memset(destination + payload, 0, bytes - payload);
        cache[features.descriptor_identity] =
            Entry{offset, payload, features.descriptor_generation, features.storage};
        used += bytes;
        return {offset};
    }

    VulkanMutualRatioMatcherOptions options;
    Context* context{};
    BufferRef angular_distances;
    std::uint64_t budget{};
    std::uint64_t initial_capacity{};
    std::size_t capacity{};
    mutable std::mutex mutex;
    mutable std::unordered_map<std::uint64_t, Entry> cache;
    mutable std::size_t used{};
    mutable std::size_t pending_prefix_upload{};
    mutable BufferRef staging;
    mutable BufferRef descriptors;
    // Match partials can exceed the idle-pool cap. Keep one shared workspace
    // through the matching phase instead of allocating it again every batch.
    mutable BufferRef row_partials, col_partials, output, readback;
};

VulkanMutualRatioMatcher::VulkanMutualRatioMatcher(
    VulkanMutualRatioMatcherOptions options)
    : impl_(std::make_shared<Impl>(std::move(options))) {}

VulkanMutualRatioMatcher::VulkanMutualRatioMatcher(std::shared_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

VulkanMutualRatioMatcher::~VulkanMutualRatioMatcher() = default;
VulkanMutualRatioMatcher::VulkanMutualRatioMatcher(
    VulkanMutualRatioMatcher&&) noexcept = default;
VulkanMutualRatioMatcher& VulkanMutualRatioMatcher::operator=(
    VulkanMutualRatioMatcher&&) noexcept = default;

bool VulkanMutualRatioMatcher::is_built() noexcept { return Context::available(); }

bool VulkanMutualRatioMatcher::is_available() const noexcept {
    return impl_ != nullptr && impl_->context != nullptr;
}

std::unique_ptr<FeatureMatcher> VulkanMutualRatioMatcher::clone() const {
    // GPU dispatches already synchronize per batch. Share their bounded cache
    // and mutex rather than allocating up to 768 MiB for every CPU worker.
    return std::unique_ptr<FeatureMatcher>(new VulkanMutualRatioMatcher(impl_));
}

void VulkanMutualRatioMatcher::clear_prepared() {
    std::lock_guard lock(impl_->mutex);
    impl_->cache.clear();
    impl_->used = 0;
    impl_->pending_prefix_upload = 0;
    impl_->row_partials = {};
    impl_->col_partials = {};
    impl_->output = {};
    impl_->readback = {};
    impl_->angular_distances = {};
    // This is a phase boundary, not just a lookup-table reset. In particular,
    // weak-view extraction and BA must not inherit an unused descriptor mirror.
    impl_->descriptors = {};
    impl_->staging = {};
    impl_->capacity = 0;
}

MatchSet VulkanMutualRatioMatcher::match(
    const FeatureSet& query, const FeatureSet& train) const {
    const Pair pair{&query, &train};
    return std::move(match_batch(std::span(&pair, 1))[0]);
}

std::vector<MatchSet> VulkanMutualRatioMatcher::match_batch(
    std::span<const Pair> pairs) const {
    std::vector<MatchSet> result(pairs.size());
    if (pairs.empty()) return result;
    // Extraction and matching are separate frontend phases. Reclaim their
    // shared scratch before growing the descriptor cache and match partials.
    SiftVulkanExtractor::release_working_memory();

    Context& context = *impl_->context;
    const Context::TilePlan plan = context.descriptor_tile_plan();
    // Size the descriptor cache once for the whole call. SfM submits a long
    // adjacency batch, and growing 16 -> 32 -> 64 -> 128 MiB would repeatedly
    // allocate and recopy the already prepared prefix.
    std::size_t call_bytes = 0;
    std::unordered_set<std::uint64_t> call_descriptors;
    for (const auto& [query, train] : pairs) {
        for (const auto* features : {query, train}) {
            if (call_descriptors.insert(features->descriptor_identity).second)
                call_bytes += padded(features->keypoints.size()) * 128;
        }
    }
    for (std::size_t begin = 0; begin < pairs.size();) {
        std::size_t batch_count = 0;
        std::size_t batch_bytes = 0;
        while (batch_count < 8 && begin + batch_count < pairs.size()) {
            const auto& [query, train] = pairs[begin + batch_count];
            const auto bytes =
                (padded(query->keypoints.size()) + padded(train->keypoints.size())) *
                128;
            if (bytes > impl_->budget)
                throw std::invalid_argument(
                    "Vulkan matching pair exceeds descriptor budget");
            if (batch_count != 0 && batch_bytes + bytes > impl_->budget) break;
            batch_bytes += bytes;
            ++batch_count;
        }
        const auto batch = pairs.subspan(begin, batch_count);

        std::size_t outputs = 0;
        std::size_t row_size = 0;
        std::size_t col_size = 0;
        for (const auto& [query, train] : batch) {
            for (const auto* features : {query, train}) {
                features->validate();
                if (features->descriptor_dimension != 128 ||
                    features->keypoints.size() > impl_->options.maximum_features)
                    throw std::invalid_argument(
                        "Vulkan matcher expects bounded 128D descriptors");
            }
            const auto query_count = query->keypoints.size();
            const auto train_count = train->keypoints.size();
            outputs += query_count;
            row_size = std::max(row_size, query_count * ((train_count + 31) / 32));
            col_size = std::max(col_size, train_count * ((query_count + 31) / 32));
        }

        std::lock_guard lock(impl_->mutex);
        if (row_size) impl_->prepare_angular_distances();
        // Grow before recording: the previous batch was synchronized, so no
        // queued work can still reference the old mirror.
        impl_->ensure_capacity(begin == 0 && impl_->used == 0 &&
                                       call_bytes <= impl_->budget
                                   ? call_bytes
                                   : batch_bytes);

        const auto ensure = [&](BufferRef& buffer, VkDeviceSize bytes, bool host,
                                bool cached = false) {
            if (!buffer.valid() || buffer->size_bytes() < bytes) {
                buffer = {};
                buffer = context.allocate(bytes, host, cached);
            }
        };
        ensure(impl_->row_partials, row_size * 12, false);
        if (impl_->options.mutual_check)
            ensure(impl_->col_partials, col_size * 12, false);
        ensure(impl_->output, outputs * 4 + 4, false);
        ensure(impl_->readback, outputs * 4 + 4, true, true);
        const auto& row_partials = impl_->row_partials;
        const auto& col_partials = impl_->col_partials;
        const auto& output = impl_->output;
        const auto& readback = impl_->readback;

        struct PairReservations {
            Impl::Reservation query;
            Impl::Reservation train;
        };
        std::vector<PairReservations> reservations(batch.size());
        const std::size_t new_upload_begin = impl_->used;
        for (std::size_t i = 0; i < batch.size(); ++i) {
            const auto& [query, train] = batch[i];
            if (!query->keypoints.empty() && !train->keypoints.empty()) {
                reservations[i].query = impl_->reserve(*query);
                reservations[i].train = impl_->reserve(*train);
            }
        }
        const bool upload_whole_prefix = impl_->pending_prefix_upload > 0;
        const std::size_t upload_offset =
            upload_whole_prefix ? 0 : new_upload_begin;
        const std::size_t upload_bytes = impl_->used - upload_offset;
        if (upload_bytes > 0) impl_->staging->flush(upload_offset, upload_bytes);

        context.begin();
        if (outputs > 0)
            context.fill_u32(*output, 0, outputs * 4, 0xFFFFFFFFU);
        if (upload_bytes > 0)
            context.queue_upload(*impl_->staging, upload_offset, upload_bytes,
                                 *impl_->descriptors, upload_offset);
        impl_->pending_prefix_upload = 0;

        std::size_t output_offset = 0;
        for (std::size_t pair_index = 0; pair_index < batch.size(); ++pair_index) {
            const auto& [query, train] = batch[pair_index];
            const auto query_count = query->keypoints.size();
            const auto train_count = train->keypoints.size();
            if (query_count > 0 && train_count > 0) {
                const auto& query_reservation = reservations[pair_index].query;
                const auto& train_reservation = reservations[pair_index].train;

                const TilesPush tiles_push{
                    static_cast<std::uint32_t>(query_count),
                    static_cast<std::uint32_t>(train_count),
                    impl_->options.mutual_check ? 1U : 0U, 0U};
                const std::array<BufferBinding, 4> tiles_bindings{
                    binding(impl_->descriptors, query_reservation.offset),
                    binding(impl_->descriptors, train_reservation.offset),
                    binding(row_partials),
                    binding(col_partials.valid() ? col_partials : row_partials)};
                // Every tile variant computes the same integers; the plan only
                // trades shared memory for fewer, fuller tiles.
                context.dispatch(plan.shader, tiles_bindings, &tiles_push,
                                 sizeof(tiles_push),
                                 static_cast<std::uint32_t>((train_count + 31) / 32),
                                 static_cast<std::uint32_t>(
                                     (query_count + plan.rows - 1) / plan.rows));

                const FinishPush finish_push{
                    static_cast<std::uint32_t>(query_count),
                    static_cast<std::uint32_t>(train_count),
                    static_cast<std::uint32_t>((train_count + 31) / 32),
                    static_cast<std::uint32_t>((query_count + 31) / 32),
                    impl_->options.ratio_threshold,
                    impl_->options.mutual_check ? 1.0F : 0.0F,
                    static_cast<std::uint32_t>(output_offset),
                    0U};
                const std::array<BufferBinding, 4> finish_bindings{
                    binding(row_partials),
                    binding(col_partials.valid() ? col_partials : row_partials),
                    binding(output), binding(impl_->angular_distances)};
                context.dispatch(Shader::MatchFinish, finish_bindings, &finish_push,
                                 sizeof(finish_push),
                                 static_cast<std::uint32_t>((query_count + 255) / 256));
            }
            output_offset += query_count;
        }

        if (outputs > 0)
            context.queue_download(*output, 0, outputs * 4, *readback, 0);
        context.submit_and_wait();

        if (outputs > 0) {
            const auto* matches =
                static_cast<const std::int32_t*>(readback->mapped_host());
            std::size_t offset = 0;
            for (std::size_t pair_index = 0; pair_index < batch.size(); ++pair_index) {
                const auto query_count =
                    batch[pair_index].first->keypoints.size();
                auto& matches_out = result[begin + pair_index].matches;
                matches_out.reserve(query_count / 4 + 1);
                for (std::size_t i = 0; i < query_count; ++i) {
                    const std::int32_t train_index = matches[offset + i];
                    if (train_index >= 0)
                        matches_out.push_back(
                            {static_cast<FeatureIndex>(i),
                             static_cast<FeatureIndex>(train_index), 1.0F});
                }
                offset += query_count;
            }
        }
        begin += batch_count;
    }
    return result;
}

}  // namespace photara::features
