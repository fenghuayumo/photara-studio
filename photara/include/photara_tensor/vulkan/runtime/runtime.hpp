#pragma once

#include "photara_vk/photara_vk.hpp"
#include "photara_tensor/vulkan/backend.hpp"
#include "photara_tensor/vulkan/runtime/check.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <unordered_map>
#include <vector>

#include <vulkan/vulkan.h>

namespace photara_tensor::vulkan::runtime {

enum class ShaderId : std::uint32_t {
    AdamF32 = 0,
    Elementwise,
    FusedPointwise,
    StridedCopy,
    IndexSelect,
    IndexFill,
    MaskFlags,
    ScanBlock,
    ScanAdd,
    Compact,
    Multinomial,
    Reduce,
    ReduceAllF32,
    Matmul,
    Random,
    Cumsum,
    Pool,
    Scatter,
    SelectCompact,
    Cat,
    UnpackRgba,
    SortBitonic,
    Prune,
    PanoramaSizes,
    Select,
    Gather,
    ReduceAllArg,
    ReduceAxis,
    CumsumScan,
    ShAdamQuant,
    QuantileBounds,
    CountMasks,
    RemapAppend,
    ShapeRegularizers,
    OversizePenalty,
    Count
};

struct BufferBinding {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    VkDeviceSize range = VK_WHOLE_SIZE;
};

// Where a buffer lives. The upload staging buffer is written by the CPU and
// read by the GPU, so plain host-visible (write-combined) memory is right for
// it; a readback buffer is read back by the CPU, where cached host memory is
// an order of magnitude faster to read.
enum class MemoryKind {
    device_local,
    host_visible,
    host_cached,
};

class Buffer {
  public:
    Buffer() = default;
    Buffer(
        VkPhysicalDevice physical,
        VkDevice logical,
        VkDeviceSize bytes,
        MemoryKind kind = MemoryKind::device_local);
    ~Buffer();
    Buffer(Buffer&& other) noexcept;
    Buffer& operator=(Buffer&& other) noexcept;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    [[nodiscard]] VkBuffer handle() const {
        return handle_;
    }
    [[nodiscard]] VkDeviceMemory memory() const {
        return memory_;
    }
    [[nodiscard]] VkDeviceSize size() const {
        return size_;
    }
    [[nodiscard]] bool host_visible() const {
        return mapped_ != nullptr;
    }
    [[nodiscard]] void* mapped() const {
        return mapped_;
    }
    [[nodiscard]] bool coherent() const {
        return coherent_;
    }
    // Non-coherent mapped memory has to be invalidated in whole atoms before
    // the host may read what the device wrote.
    [[nodiscard]] VkDeviceSize non_coherent_atom_size() const {
        return non_coherent_atom_size_;
    }
    [[nodiscard]] BufferBinding binding(VkDeviceSize offset = 0, VkDeviceSize range = VK_WHOLE_SIZE)
        const;

  private:
    VkDevice device_ = VK_NULL_HANDLE;
    VkBuffer handle_ = VK_NULL_HANDLE;
    VkDeviceMemory memory_ = VK_NULL_HANDLE;
    VkDeviceSize size_ = 0;
    void* mapped_ = nullptr;
    bool coherent_ = true;
    VkDeviceSize non_coherent_atom_size_ = 1;
};

class Context {
  public:
    static Context& get();
    static bool available();
    static void shutdown();

    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;
    ~Context();

    [[nodiscard]] const DeviceInfo& info() const {
        return info_;
    }
    [[nodiscard]] VkInstance instance() const {
        return instance_;
    }
    [[nodiscard]] VkPhysicalDevice physical_device() const {
        return physical_;
    }
    [[nodiscard]] VkDevice device() const {
        return device_;
    }
    [[nodiscard]] VkQueue queue() const {
        return queue_;
    }
    [[nodiscard]] std::uint32_t queue_family() const {
        return queue_family_;
    }

    [[nodiscard]] std::shared_ptr<Buffer> alloc(std::size_t bytes);
    void fill_zero(Buffer& buffer, std::size_t offset, std::size_t bytes);
    void copy(
        Buffer& dst,
        std::size_t dst_offset,
        const Buffer& src,
        std::size_t src_offset,
        std::size_t bytes);
    void upload(Buffer& dst, std::size_t dst_offset, const void* data, std::size_t bytes);
    // Submit one host-to-device copy immediately without draining the compute
    // batch. Intended for new, independent buffers whose first consumer is
    // recorded after this call (for example a packed training image).
    void upload_async(Buffer& dst, std::size_t dst_offset, const void* data, std::size_t bytes);
    void download(const Buffer& src, std::size_t src_offset, void* data, std::size_t bytes);

    void dispatch(
        ShaderId shader,
        std::span<const BufferBinding> bindings,
        const void* push_constants,
        std::uint32_t push_bytes,
        std::uint32_t groups_x,
        std::uint32_t groups_y = 1,
        std::uint32_t groups_z = 1);

    // Record a client kernel using this context's pooled tensor buffers. The
    // embedded SPIR-V must have static storage and one fixed pipeline layout.
    void dispatch_embedded(
        std::span<const std::byte> spirv,
        std::span<const photara::vk::BufferBinding> bindings,
        const void* push_constants,
        std::uint32_t push_bytes,
        std::uint32_t groups_x,
        std::uint32_t groups_y = 1,
        std::uint32_t groups_z = 1);

    // Submits every command recorded so far and waits for the queue to drain.
    // Ops record into one command buffer and submit once per flush instead of
    // once per op; a host readback (download) and shutdown flush implicitly.
    // Call it explicitly to bound how much work one submission carries.
    void flush();
    // Submit the current batch on the shared queue without blocking the host.
    // The next Photara Tensor batch or blocking flush retires its fence before
    // reusing the command buffer, descriptor arena, and upload staging.
    void submit_async();

    // Per-op GPU timing. Enabled with PHOTARA_TENSOR_VULKAN_PROFILE_OPS=1: every
    // recorded dispatch gets a timestamp pair, the deltas are accumulated per
    // shader and per element-count bucket (a shader run over 630k parameters
    // and one over 10M spherical-harmonic values are different costs), and a
    // table is printed to stderr every
    // PHOTARA_TENSOR_VULKAN_PROFILE_OPS_INTERVAL retired batches (default 200).
    // Disabled by default: two timestamp writes per op are not free.
    struct OpProfileEntry {
        const char* name = "";
        std::uint64_t element_bucket = 0;
        std::uint64_t calls = 0;
        double total_ms = 0.0;
    };
    [[nodiscard]] std::vector<OpProfileEntry> op_profile() const;
    [[nodiscard]] std::uint32_t op_profile_flushes() const {
        return op_profile_.flushes;
    }
    // Cumulative, always-on diagnostics: wall time the host spent blocked in
    // vkWaitForFences and the number of recorded dispatches. Cheap enough for
    // production runs and the only way to tell a GPU-bound phase from a
    // synchronization-bound one.
    [[nodiscard]] double device_wait_ms() const {
        return op_profile_.wait_ms;
    }
    [[nodiscard]] std::uint64_t dispatch_count() const {
        return op_profile_.dispatches;
    }
    // Sum of every shader's accumulated timestamp delta. Zero unless the
    // timestamp profiler is enabled, because that is what fills it.
    [[nodiscard]] double device_busy_ms() const {
        double total = 0.0;
        for (const double value : op_profile_.total_ms)
            total += value;
        return total;
    }
    struct PoolStats {
        std::uint64_t hits = 0;
        std::uint64_t misses = 0;
        std::uint64_t miss_bytes = 0;
        std::uint64_t drops = 0;
        std::uint64_t drop_bytes = 0;
        std::uint64_t reserved_bytes = 0;
        std::uint64_t free_bytes = 0;
        std::uint64_t live_bytes = 0;
        std::uint64_t budget_bytes = 0;
    };
    [[nodiscard]] PoolStats pool_stats() const {
        std::scoped_lock lock(mutex_);
        const auto reserved = op_profile_.pool_miss_bytes - op_profile_.pool_drop_bytes;
        const auto free = static_cast<std::uint64_t>(pooled_bytes_);
        return {
            op_profile_.pool_hits,
            op_profile_.pool_misses,
            op_profile_.pool_miss_bytes,
            op_profile_.pool_drops,
            op_profile_.pool_drop_bytes,
            reserved,
            free,
            reserved - free,
            static_cast<std::uint64_t>(pool_budget_bytes_)};
    }

    [[nodiscard]] Buffer& dummy();

  private:
    Context();

    void create_instance();
    void pick_device();
    void create_device();
    void create_pools();
    void create_pipelines();
    void destroy();

    static constexpr std::size_t kComputeSlotCount = 4;
    struct ComputeSlot {
        photara::vk::CommandEncoder encoder;
        std::unique_ptr<Buffer> staging;
        std::size_t staging_cursor = 0;
    };
    ComputeSlot& active_compute() {
        return compute_slots_[compute_slot_index_];
    }
    bool compute_pending_locked() const;
    void retire_compute_slot_locked(ComputeSlot& slot);

    // Batch recording and fence retirement for blocking and interop submits.
    void adopt_runtime();
    void begin_batch_locked();
    void flush_locked();
    void submit_async_locked();
    void retire_async_locked();
    void finish_dispatch_locked();
    void record_barrier_locked();
    [[nodiscard]] VkCommandBuffer command_buffer();

    // Buffer reuse: a released Buffer goes back to the pool instead of being
    // destroyed, so a repeated shape stops paying vkCreateBuffer and
    // vkAllocateMemory. Buffers are only destroyed while no batch is recording,
    // because a recorded command still holds their handle.
    [[nodiscard]] std::shared_ptr<Buffer> acquire_buffer_locked(std::size_t bytes);
    void recycle_locked(Buffer* buffer);
    void trim_pool_locked();

    void ensure_staging(std::size_t bytes);
    void ensure_readback_staging(std::size_t bytes);
    void retire_upload_slot_locked(std::size_t slot);
    void barrier_buffer(
        VkCommandBuffer cmd,
        VkBuffer buffer,
        VkAccessFlags src_access,
        VkAccessFlags dst_access,
        VkPipelineStageFlags src_stage,
        VkPipelineStageFlags dst_stage);
    void create_op_profile_locked();
    void collect_op_profile_locked();
    void report_op_profile_locked();

    DeviceInfo info_{};
    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice physical_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    std::uint32_t queue_family_ = 0;
    VkCommandPool upload_command_pool_ = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT debug_messenger_ = VK_NULL_HANDLE;
    bool validation_ = false;
    bool push_descriptors_ = false;

    // Declared before the encoder so the encoder is destroyed first if
    // destroy() does not run. Pipelines stay alive while a recorded batch
    // can still be submitted from the encoder destructor.
    photara::vk::Device runtime_;
    std::array<photara::vk::ComputePipeline, static_cast<std::size_t>(ShaderId::Count)>
        pipelines_{};
    std::unordered_map<const std::byte*, photara::vk::ComputePipeline> embedded_pipelines_;
    std::array<ComputeSlot, kComputeSlotCount> compute_slots_{};
    std::size_t compute_slot_index_ = 0;
    std::size_t compute_slot_count_ = kComputeSlotCount;

    std::unordered_map<std::size_t, std::vector<Buffer*>> free_buffers_;
    std::size_t pooled_bytes_ = 0;
    std::size_t pool_budget_bytes_ = 0;
    std::uint32_t batch_commands_ = 0;
    // Cleared by destroy(). A tensor that outlives the context then leaks its
    // buffer instead of touching a dead device.
    bool alive_ = true;
    std::unique_ptr<Buffer> readback_staging_;
    std::unique_ptr<Buffer> dummy_;

    struct UploadSlot {
        VkCommandBuffer command = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        std::unique_ptr<Buffer> staging;
        bool in_flight = false;
    };
    static constexpr std::size_t kUploadSlotCount = 2;
    std::array<UploadSlot, kUploadSlotCount> upload_slots_{};
    std::size_t next_upload_slot_ = 0;
    struct OpProfile {
        // Element-count buckets are powers of two: one entry per shader and
        // size class keeps the table readable.
        static constexpr std::uint32_t kElementBuckets = 26;
        bool enabled = false;
        // Always-on batch counters. The timestamp table needs the profile
        // switch, but the dispatch count and the time the host spends inside
        // vkWaitForFences are cheap enough to keep for every run: together
        // they separate "the GPU is behind" from "the CPU is behind".
        std::uint64_t dispatches = 0;
        std::uint64_t batches = 0;
        double wait_ms = 0.0;
        // Buffer pool traffic. A miss is a vkCreateBuffer + vkAllocateMemory +
        // vkBindBufferMemory on the host, a drop is the matching teardown, so
        // the pair says whether a phase is re-allocating its working set every
        // time instead of reusing it.
        std::uint64_t pool_hits = 0;
        std::uint64_t pool_misses = 0;
        std::uint64_t pool_miss_bytes = 0;
        std::uint64_t pool_drops = 0;
        std::uint64_t pool_drop_bytes = 0;
        VkQueryPool pool = VK_NULL_HANDLE;
        std::uint32_t interval = 200;
        std::uint32_t flushes = 0;
        // Timestamp pairs recorded into the batch that is currently open.
        std::uint32_t recorded = 0;
        std::vector<std::uint32_t> order;
        std::vector<std::uint64_t> calls;
        std::vector<double> total_ms;
        float period = 0.0F;
        std::uint32_t valid_bits = 0;
    };
    OpProfile op_profile_;
    mutable std::mutex mutex_;
};

} // namespace photara_tensor::vulkan::runtime
