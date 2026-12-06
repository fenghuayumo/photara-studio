#include "vulkan_backend.hpp"
#include "mesh_shaders.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>
#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace editor::gpu {
namespace {

std::vector<ComputeDevice> g_compute_devices;
std::string g_active_device_name;
bool g_active_cuda{true};
VkInstance g_instance{};
VkPhysicalDevice g_physical_device{};
VkDevice g_device{};
std::uint32_t g_queue_family = UINT32_MAX;
VkQueue g_queue{};
photara::vk::Device g_runtime;
VkDescriptorPool g_descriptor_pool{};
ImGui_ImplVulkanH_Window g_window{};
bool g_rebuild_swapchain{};
std::uint64_t g_device_luid{};
std::uint32_t g_device_node_mask{};
std::array<std::uint8_t, VK_UUID_SIZE> g_device_uuid{};
bool g_device_uuid_valid{};
bool g_memory_budget{};

// The active shared-image state consulted by present().
VkImage g_external_image{};
VkImage g_display_image{};
VkSemaphore g_external_timeline{};
std::uint32_t g_external_width{};
std::uint32_t g_external_height{};
std::uint64_t g_ready_value{};
std::uint64_t g_consumed_value{};
// Preview frames copied out of the shared image. Published to the trainer so it
// can skip a preview instead of waiting for the editor to catch up.
std::uint64_t g_copied_frames{};

void idle_queue() {
    if (g_device == VK_NULL_HANDLE) return;
    if (g_queue == VK_NULL_HANDLE) {
        check(vkDeviceWaitIdle(g_device));
        return;
    }
    photara::vk::QueueLock lock(g_queue);
    check(vkDeviceWaitIdle(g_device));
}

bool has_extension(
    const ImVector<VkExtensionProperties>& properties, const char* name) {
    for (const auto& property : properties)
        if (std::strcmp(property.extensionName, name) == 0) return true;
    return false;
}

// Hands the shared image to the external queue family and takes the display
// image for transfer. Shared by the present and headless copy paths.
std::array<VkImageMemoryBarrier, 2> acquire_barriers() {
    std::array<VkImageMemoryBarrier, 2> acquire{};
    acquire[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    acquire[0].srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    acquire[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    acquire[0].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    acquire[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    acquire[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
    acquire[0].dstQueueFamilyIndex = g_queue_family;
    acquire[0].image = g_external_image;
    acquire[0].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    acquire[1] = acquire[0];
    acquire[1].srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
    acquire[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    acquire[1].oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    acquire[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    acquire[1].srcQueueFamilyIndex = g_queue_family;
    acquire[1].image = g_display_image;
    return acquire;
}

std::array<VkImageMemoryBarrier, 2> release_barriers(
    const std::array<VkImageMemoryBarrier, 2>& acquire) {
    std::array<VkImageMemoryBarrier, 2> release{};
    release[0] = acquire[0];
    release[0].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    release[0].dstAccessMask = 0;
    release[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    release[0].newLayout = VK_IMAGE_LAYOUT_GENERAL;
    release[0].srcQueueFamilyIndex = g_queue_family;
    release[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
    release[1] = acquire[1];
    release[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    release[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    release[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    release[1].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    return release;
}

void record_shared_copy(VkCommandBuffer command) {
    const auto acquire = acquire_barriers();
    vkCmdPipelineBarrier(
        command, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr,
        static_cast<std::uint32_t>(acquire.size()), acquire.data());
    VkImageCopy copy{};
    copy.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.extent = {g_external_width, g_external_height, 1};
    vkCmdCopyImage(
        command, g_external_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        g_display_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
    const auto release = release_barriers(acquire);
    vkCmdPipelineBarrier(
        command, VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr,
        static_cast<std::uint32_t>(release.size()), release.data());
}

// One-shot copies must not steal the swapchain frame command pool. Present()
// records into Frames[FrameIndex] and submits it with a fence; UI-thread
// uploads (2D QA GT / error / thumbnails) run before the next acquire and
// would otherwise vkResetCommandPool a still-pending buffer. That race is
// much more likely while compare keeps the splat copy on the GPU.
class OneShotRecorder {
public:
    OneShotRecorder() {
        {
            photara::vk::QueueLock lock(g_queue);
            check(vkQueueWaitIdle(g_queue));
        }
        VkCommandPoolCreateInfo pool_info{
            VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pool_info.queueFamilyIndex = g_queue_family;
        check(vkCreateCommandPool(g_device, &pool_info, nullptr, &pool_));
        VkCommandBufferAllocateInfo cmd_info{
            VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cmd_info.commandPool = pool_;
        cmd_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cmd_info.commandBufferCount = 1;
        check(vkAllocateCommandBuffers(g_device, &cmd_info, &command_));
        VkCommandBufferBeginInfo begin{
            VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(vkBeginCommandBuffer(command_, &begin));
    }

    OneShotRecorder(const OneShotRecorder&) = delete;
    OneShotRecorder& operator=(const OneShotRecorder&) = delete;

    ~OneShotRecorder() {
        if (pool_ && g_device) vkDestroyCommandPool(g_device, pool_, nullptr);
    }

    [[nodiscard]] VkCommandBuffer command() const { return command_; }

    void submit(VkSubmitInfo submit = {VK_STRUCTURE_TYPE_SUBMIT_INFO}) {
        check(vkEndCommandBuffer(command_));
        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &command_;
        {
            photara::vk::QueueLock lock(g_queue);
            check(vkQueueSubmit(g_queue, 1, &submit, {}));
            check(vkQueueWaitIdle(g_queue));
        }
        vkDestroyCommandPool(g_device, pool_, nullptr);
        pool_ = {};
        command_ = {};
    }

private:
    VkCommandPool pool_{};
    VkCommandBuffer command_{};
};

}  // namespace

void check(const VkResult result) {
    if (result < 0) {
        std::fprintf(stderr, "Vulkan error: %d\n", result);
        std::abort();
    }
}

VkInstance instance() { return g_instance; }
const std::vector<ComputeDevice>& compute_devices() { return g_compute_devices; }
std::string active_device_name() { return g_active_device_name; }
bool active_device_supports_cuda() { return g_active_cuda; }

VkPhysicalDevice physical_device() { return g_physical_device; }
VkDevice device() { return g_device; }
std::uint32_t queue_family() { return g_queue_family; }
VkQueue queue() { return g_queue; }
const photara::vk::Device& runtime() { return g_runtime; }
void wait_idle() { idle_queue(); }
VkDescriptorPool descriptor_pool() { return g_descriptor_pool; }
ImGui_ImplVulkanH_Window& window() { return g_window; }
std::uint64_t device_luid() { return g_device_luid; }
std::uint32_t device_node_mask() { return g_device_node_mask; }

bool query_vram(std::uint64_t& used, std::uint64_t& total) {
    if (g_physical_device == VK_NULL_HANDLE || !g_memory_budget) return false;

    static std::uint64_t cached_used{};
    static std::uint64_t cached_total{};
    static bool cached_ok{};
    static auto cached_at = std::chrono::steady_clock::time_point{};
    const auto now = std::chrono::steady_clock::now();
    if (cached_ok && now - cached_at < std::chrono::milliseconds(250)) {
        used = cached_used;
        total = cached_total;
        return true;
    }

    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
    VkPhysicalDeviceMemoryProperties2 properties{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};
    properties.pNext = &budget;
    vkGetPhysicalDeviceMemoryProperties2(g_physical_device, &properties);

    std::uint32_t best = UINT32_MAX;
    VkDeviceSize best_budget = 0;
    const VkPhysicalDeviceMemoryProperties& heaps = properties.memoryProperties;
    for (std::uint32_t i = 0; i < heaps.memoryHeapCount; ++i) {
        if ((heaps.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) == 0)
            continue;
        if (budget.heapBudget[i] > best_budget) {
            best_budget = budget.heapBudget[i];
            best = i;
        }
    }
    if (best == UINT32_MAX || best_budget == 0) {
        cached_ok = false;
        return false;
    }

    cached_used = budget.heapUsage[best];
    cached_total = budget.heapBudget[best];
    if (cached_used > cached_total) cached_used = cached_total;
    cached_ok = cached_total > 0;
    cached_at = now;
    if (!cached_ok) return false;
    used = cached_used;
    total = cached_total;
    return true;
}

std::string device_uuid_hex() {
    if (!g_device_uuid_valid) return {};
    static constexpr char k_hex[] = "0123456789abcdef";
    std::string text(g_device_uuid.size() * 2, '0');
    for (std::size_t i = 0; i < g_device_uuid.size(); ++i) {
        text[i * 2] = k_hex[g_device_uuid[i] >> 4];
        text[i * 2 + 1] = k_hex[g_device_uuid[i] & 0x0F];
    }
    return text;
}
bool swapchain_needs_rebuild() { return g_rebuild_swapchain; }
void clear_swapchain_rebuild() { g_rebuild_swapchain = false; }
std::uint64_t consumed_timeline_value() { return g_consumed_value; }
std::uint64_t copied_preview_frames() { return g_copied_frames; }
std::uint64_t ready_timeline_value() { return g_ready_value; }

void create_context(ImVector<const char*> extensions, const std::string& preferred_uuid) {
    std::uint32_t count{};
    vkEnumerateInstanceExtensionProperties(nullptr, &count, nullptr);
    ImVector<VkExtensionProperties> properties;
    properties.resize(static_cast<int>(count));
    check(vkEnumerateInstanceExtensionProperties(
        nullptr, &count, properties.Data));
    if (has_extension(
            properties, VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME))
        extensions.push_back(
            VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME);

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "Photara Studio";
    app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo create{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
#ifdef VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME
    if (has_extension(properties, VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME)) {
        extensions.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
        create.flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
    }
#endif
    create.pApplicationInfo = &app;
    create.enabledExtensionCount = static_cast<std::uint32_t>(extensions.Size);
    create.ppEnabledExtensionNames = extensions.Data;
    check(vkCreateInstance(&create, nullptr, &g_instance));

    g_physical_device = ImGui_ImplVulkanH_SelectPhysicalDevice(g_instance);
    std::uint32_t gpu_count = 0;
    check(vkEnumeratePhysicalDevices(g_instance, &gpu_count, nullptr));
    std::vector<VkPhysicalDevice> candidates(gpu_count);
    check(vkEnumeratePhysicalDevices(g_instance, &gpu_count, candidates.data()));
    g_compute_devices.clear();
    const char* hex = "0123456789abcdef";
    for (std::uint32_t i = 0; i < gpu_count; ++i) {
        VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
        VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        properties.pNext = &id;
        vkGetPhysicalDeviceProperties2(candidates[i], &properties);
        std::uint32_t family_count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(candidates[i], &family_count, nullptr);
        std::vector<VkQueueFamilyProperties> families(family_count);
        vkGetPhysicalDeviceQueueFamilyProperties(candidates[i], &family_count, families.data());
        const bool usable = std::any_of(families.begin(), families.end(), [](const auto& f) {
            return (f.queueFlags & (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_GRAPHICS_BIT)) ==
                (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_GRAPHICS_BIT);
        });
        if (!usable || properties.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) continue;
        ComputeDevice entry{properties.properties.deviceName, {}, i, properties.properties.vendorID};
        for (const auto byte : id.deviceUUID) {
            entry.uuid += hex[byte >> 4]; entry.uuid += hex[byte & 15];
        }
        g_compute_devices.push_back(entry);
        if (!preferred_uuid.empty() && entry.uuid == preferred_uuid)
            g_physical_device = candidates[i];
    }
    for (const auto& entry : g_compute_devices) {
        if (candidates[entry.index] != g_physical_device) continue;
        g_active_device_name = entry.name;
        g_active_cuda = entry.vendor_id == 0x10de;
        // Apply before any compute runtime initializes. Children inherit this
        // selection; CUDA sees the chosen NVIDIA adapter as logical device 0.
        if (!preferred_uuid.empty()) {
            const auto index = std::to_string(entry.index);
            std::string cuda_uuid = "-1";
            if (g_active_cuda) cuda_uuid = "GPU-" + entry.uuid.substr(0,8) + "-" +
                entry.uuid.substr(8,4) + "-" + entry.uuid.substr(12,4) + "-" +
                entry.uuid.substr(16,4) + "-" + entry.uuid.substr(20);
#if defined(_WIN32)
            _putenv_s("PHOTARA_VULKAN_DEVICE_UUID", entry.uuid.c_str());
            _putenv_s("PHOTARA_TENSOR_VULKAN_DEVICE", index.c_str());
            _putenv_s("GGML_VK_VISIBLE_DEVICES", index.c_str());
            _putenv_s("CUDA_VISIBLE_DEVICES", cuda_uuid.c_str());
#else
            setenv("PHOTARA_VULKAN_DEVICE_UUID", entry.uuid.c_str(), 1);
            setenv("PHOTARA_TENSOR_VULKAN_DEVICE", index.c_str(), 1);
            setenv("GGML_VK_VISIBLE_DEVICES", index.c_str(), 1);
            setenv("CUDA_VISIBLE_DEVICES", cuda_uuid.c_str(), 1);
#endif
        }
    }
    g_queue_family =
        ImGui_ImplVulkanH_SelectQueueFamilyIndex(g_physical_device);

    VkPhysicalDeviceIDProperties id{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
    VkPhysicalDeviceProperties2 device_properties{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    device_properties.pNext = &id;
    vkGetPhysicalDeviceProperties2(g_physical_device, &device_properties);
    if (id.deviceLUIDValid) {
        static_assert(sizeof(g_device_luid) == VK_LUID_SIZE);
        std::memcpy(&g_device_luid, id.deviceLUID, sizeof(g_device_luid));
        g_device_node_mask = id.deviceNodeMask;
    }
    static_assert(sizeof(id.deviceUUID) == g_device_uuid.size());
    std::memcpy(g_device_uuid.data(), id.deviceUUID, g_device_uuid.size());
    g_device_uuid_valid = true;

    const float priority = 1.F;
    VkDeviceQueueCreateInfo queue_info{
        VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    queue_info.queueFamilyIndex = g_queue_family;
    queue_info.queueCount = 1;
    queue_info.pQueuePriorities = &priority;

    std::uint32_t advertised_count = 0;
    vkEnumerateDeviceExtensionProperties(
        g_physical_device, nullptr, &advertised_count, nullptr);
    std::vector<VkExtensionProperties> advertised(advertised_count);
    if (advertised_count != 0) {
        vkEnumerateDeviceExtensionProperties(
            g_physical_device, nullptr, &advertised_count, advertised.data());
    }
    const auto advertised_has = [&](const char* name) {
        for (const auto& property : advertised)
            if (std::strcmp(property.extensionName, name) == 0) return true;
        return false;
    };

    std::vector<const char*> required_device_extensions;
    required_device_extensions.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
    // The portability subset must be enabled when advertised (MoltenVK).
    if (advertised_has("VK_KHR_portability_subset"))
        required_device_extensions.push_back("VK_KHR_portability_subset");
#if defined(__APPLE__)
    if (!advertised_has("VK_EXT_metal_objects"))
        throw std::runtime_error("GPU preview requires VK_EXT_metal_objects");
    required_device_extensions.push_back("VK_EXT_metal_objects");
#elif defined(_WIN32)
    required_device_extensions.push_back(VK_KHR_EXTERNAL_MEMORY_EXTENSION_NAME);
    required_device_extensions.push_back(
        VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME);
    required_device_extensions.push_back(
        VK_KHR_EXTERNAL_SEMAPHORE_EXTENSION_NAME);
    required_device_extensions.push_back(
        VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME);
#else
    if (advertised_has(VK_KHR_EXTERNAL_MEMORY_EXTENSION_NAME))
        required_device_extensions.push_back(
            VK_KHR_EXTERNAL_MEMORY_EXTENSION_NAME);
    if (advertised_has(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME))
        required_device_extensions.push_back(
            VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
    if (advertised_has(VK_KHR_EXTERNAL_SEMAPHORE_EXTENSION_NAME))
        required_device_extensions.push_back(
            VK_KHR_EXTERNAL_SEMAPHORE_EXTENSION_NAME);
    if (advertised_has(VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME))
        required_device_extensions.push_back(
            VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME);
#endif
    required_device_extensions.push_back(
        VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME);
    g_memory_budget = advertised_has(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    if (g_memory_budget)
        required_device_extensions.push_back(
            VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);

    VkPhysicalDeviceTimelineSemaphoreFeatures timeline{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES};
    timeline.timelineSemaphore = VK_TRUE;
    VkDeviceCreateInfo device_info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    device_info.pNext = &timeline;
    device_info.queueCreateInfoCount = 1;
    device_info.pQueueCreateInfos = &queue_info;
    device_info.enabledExtensionCount =
        static_cast<std::uint32_t>(required_device_extensions.size());
    device_info.ppEnabledExtensionNames = required_device_extensions.data();
    check(vkCreateDevice(
        g_physical_device, &device_info, nullptr, &g_device));
    vkGetDeviceQueue(g_device, g_queue_family, 0, &g_queue);

    std::array<VkDescriptorPoolSize, 2> sizes{{
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1024},
        {VK_DESCRIPTOR_TYPE_SAMPLER, 128},
    }};
    VkDescriptorPoolCreateInfo pool{
        VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    pool.maxSets = 1024;
    pool.poolSizeCount = static_cast<std::uint32_t>(sizes.size());
    pool.pPoolSizes = sizes.data();
    check(vkCreateDescriptorPool(
        g_device, &pool, nullptr, &g_descriptor_pool));

    photara::vk::ExternalDevice external;
    external.instance = g_instance;
    external.physical = g_physical_device;
    external.device = g_device;
    external.queue = g_queue;
    external.queue_family = g_queue_family;
    external.enabled.present = true;
    external.enabled.timeline_semaphore = true;
#if defined(_WIN32)
    external.enabled.external_memory_win32 = true;
    external.enabled.external_semaphore_win32 = true;
#endif
    std::uint32_t family_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(
        g_physical_device, &family_count, nullptr);
    if (g_queue_family < family_count) {
        std::vector<VkQueueFamilyProperties> families(family_count);
        vkGetPhysicalDeviceQueueFamilyProperties(
            g_physical_device, &family_count, families.data());
        external.enabled.graphics =
            (families[g_queue_family].queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0;
    }
    try {
        g_runtime = photara::vk::Device::adopt(external);
    } catch (...) {
        vkDestroyDescriptorPool(g_device, g_descriptor_pool, nullptr);
        g_descriptor_pool = {};
        vkDestroyDevice(g_device, nullptr);
        g_device = {};
        g_queue = {};
        vkDestroyInstance(g_instance, nullptr);
        g_instance = {};
        g_physical_device = {};
        throw;
    }
}

void create_window(VkSurfaceKHR surface, const int width, const int height) {
    g_window.Surface = surface;
    VkBool32 supported{};
    vkGetPhysicalDeviceSurfaceSupportKHR(
        g_physical_device, g_queue_family, surface, &supported);
    if (!supported)
        throw std::runtime_error("Vulkan queue has no WSI support");
    const VkFormat formats[] = {
        VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM};
    g_window.SurfaceFormat = ImGui_ImplVulkanH_SelectSurfaceFormat(
        g_physical_device, surface, formats, 2,
        VK_COLORSPACE_SRGB_NONLINEAR_KHR);
    const VkPresentModeKHR present = VK_PRESENT_MODE_FIFO_KHR;
    g_window.PresentMode = ImGui_ImplVulkanH_SelectPresentMode(
        g_physical_device, surface, &present, 1);
    ImGui_ImplVulkanH_CreateOrResizeWindow(
        g_instance, g_physical_device, g_device, &g_window, g_queue_family,
        nullptr, width, height, k_min_images);
}

void resize_window(const int width, const int height) {
    ImGui_ImplVulkan_SetMinImageCount(k_min_images);
    ImGui_ImplVulkanH_CreateOrResizeWindow(
        g_instance, g_physical_device, g_device, &g_window, g_queue_family,
        nullptr, width, height, k_min_images);
    g_window.FrameIndex = 0;
    g_rebuild_swapchain = false;
}

void destroy_context() {
    ImGui_ImplVulkanH_DestroyWindow(g_instance, g_device, &g_window, nullptr);
    if (g_device != VK_NULL_HANDLE && g_descriptor_pool != VK_NULL_HANDLE)
        vkDestroyDescriptorPool(g_device, g_descriptor_pool, nullptr);
    g_descriptor_pool = {};
    // The adopted runtime may own a command pool. Drop it while VkDevice lives.
    g_runtime = {};
    if (g_device != VK_NULL_HANDLE) {
        if (g_queue != VK_NULL_HANDLE) {
            photara::vk::QueueLock lock(g_queue);
            vkDestroyDevice(g_device, nullptr);
        } else {
            vkDestroyDevice(g_device, nullptr);
        }
    }
    g_device = {};
    g_queue = {};
    if (g_instance != VK_NULL_HANDLE) vkDestroyInstance(g_instance, nullptr);
    g_instance = {};
    g_physical_device = {};
    g_memory_budget = false;
}

void present(ImDrawData* draw, const ImVec4& clear_colour) {
    auto& wd = g_window;
    wd.ClearValue.color = {
        {clear_colour.x, clear_colour.y, clear_colour.z, clear_colour.w}};
    VkSemaphore acquired =
        wd.FrameSemaphores[wd.SemaphoreIndex].ImageAcquiredSemaphore;
    VkSemaphore complete =
        wd.FrameSemaphores[wd.SemaphoreIndex].RenderCompleteSemaphore;
    VkResult result = vkAcquireNextImageKHR(
        g_device, wd.Swapchain, UINT64_MAX, acquired, {}, &wd.FrameIndex);
    if (result == VK_ERROR_OUT_OF_DATE_KHR || result == VK_SUBOPTIMAL_KHR)
        g_rebuild_swapchain = true;
    if (result == VK_ERROR_OUT_OF_DATE_KHR) return;
    if (result != VK_SUBOPTIMAL_KHR) check(result);

    auto& frame = wd.Frames[wd.FrameIndex];
    check(vkWaitForFences(g_device, 1, &frame.Fence, VK_TRUE, UINT64_MAX));
    check(vkResetFences(g_device, 1, &frame.Fence));
    check(vkResetCommandPool(g_device, frame.CommandPool, 0));
    VkCommandBufferBeginInfo begin{
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check(vkBeginCommandBuffer(frame.CommandBuffer, &begin));

    const bool copy_shared = g_external_image && g_display_image &&
                             g_external_timeline &&
                             g_ready_value > g_consumed_value;
    if (copy_shared) record_shared_copy(frame.CommandBuffer);

    VkRenderPassBeginInfo pass{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    pass.renderPass = wd.RenderPass;
    pass.framebuffer = frame.Framebuffer;
    pass.renderArea.extent = {
        static_cast<std::uint32_t>(wd.Width),
        static_cast<std::uint32_t>(wd.Height)};
    pass.clearValueCount = 1;
    pass.pClearValues = &wd.ClearValue;
    vkCmdBeginRenderPass(
        frame.CommandBuffer, &pass, VK_SUBPASS_CONTENTS_INLINE);
    ImGui_ImplVulkan_RenderDrawData(draw, frame.CommandBuffer);
    vkCmdEndRenderPass(frame.CommandBuffer);
    check(vkEndCommandBuffer(frame.CommandBuffer));

    const std::array<VkSemaphore, 2> waits{{acquired, g_external_timeline}};
    const std::array<VkPipelineStageFlags, 2> wait_stages{
        {VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
         VK_PIPELINE_STAGE_TRANSFER_BIT}};
    const std::array<VkSemaphore, 2> signals{{complete, g_external_timeline}};
    const std::array<std::uint64_t, 2> wait_values{{0, g_ready_value}};
    const std::array<std::uint64_t, 2> signal_values{{0, g_ready_value + 1}};
    VkTimelineSemaphoreSubmitInfo timeline{
        VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    if (copy_shared) {
        timeline.waitSemaphoreValueCount = 2;
        timeline.pWaitSemaphoreValues = wait_values.data();
        timeline.signalSemaphoreValueCount = 2;
        timeline.pSignalSemaphoreValues = signal_values.data();
        submit.pNext = &timeline;
    }
    submit.waitSemaphoreCount = copy_shared ? 2U : 1U;
    submit.pWaitSemaphores = waits.data();
    submit.pWaitDstStageMask = wait_stages.data();
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &frame.CommandBuffer;
    submit.signalSemaphoreCount = copy_shared ? 2U : 1U;
    submit.pSignalSemaphores = signals.data();
    {
        photara::vk::QueueLock lock(g_queue);
        check(vkQueueSubmit(g_queue, 1, &submit, frame.Fence));
        if (copy_shared) {
            g_consumed_value = g_ready_value;
            ++g_copied_frames;
        }

        VkPresentInfoKHR info{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
        info.waitSemaphoreCount = 1;
        info.pWaitSemaphores = &complete;
        info.swapchainCount = 1;
        info.pSwapchains = &wd.Swapchain;
        info.pImageIndices = &wd.FrameIndex;
        result = vkQueuePresentKHR(g_queue, &info);
    }
    if (result == VK_ERROR_OUT_OF_DATE_KHR || result == VK_SUBOPTIMAL_KHR)
        g_rebuild_swapchain = true;
    else
        check(result);
    wd.SemaphoreIndex = (wd.SemaphoreIndex + 1) % wd.SemaphoreCount;
}

std::uint32_t memory_type(
    const std::uint32_t bits, const VkMemoryPropertyFlags flags) {
    VkPhysicalDeviceMemoryProperties properties{};
    vkGetPhysicalDeviceMemoryProperties(g_physical_device, &properties);
    for (std::uint32_t i = 0; i < properties.memoryTypeCount; ++i)
        if ((bits & (1U << i)) &&
            (properties.memoryTypes[i].propertyFlags & flags) == flags)
            return i;
    throw std::runtime_error("No Vulkan memory type");
}

void PreviewTexture::reset() {
    if (!g_device) return;
    idle_queue();
    if (descriptor) ImGui_ImplVulkan_RemoveTexture(descriptor);
    if (sampler) vkDestroySampler(g_device, sampler, nullptr);
    if (view) vkDestroyImageView(g_device, view, nullptr);
    if (image) vkDestroyImage(g_device, image, nullptr);
    if (memory) vkFreeMemory(g_device, memory, nullptr);
    *this = {};
}

void PreviewTexture::upload(const photara::io::RgbImage& source) {
    if (source.width == 0 || source.height == 0) {
        reset();
        return;
    }
    const std::size_t pixels =
        static_cast<std::size_t>(source.width) * source.height;
    if (source.pixels.size() < pixels * 3) {
        reset();
        return;
    }
    std::vector<std::uint8_t> rgba(pixels * 4);
    for (std::size_t i = 0; i < pixels; ++i) {
        rgba[4 * i] = source.pixels[3 * i];
        rgba[4 * i + 1] = source.pixels[3 * i + 1];
        rgba[4 * i + 2] = source.pixels[3 * i + 2];
        rgba[4 * i + 3] = 255;
    }
    upload_rgba(rgba.data(), source.width, source.height);
}

void PreviewTexture::upload_rgba(
    const std::uint8_t* pixels, const std::uint32_t source_width,
    const std::uint32_t source_height) {
    if (pixels == nullptr || source_width == 0 || source_height == 0) {
        reset();
        return;
    }
    const bool recreate =
        image == nullptr || width != source_width || height != source_height;
    if (recreate) {
        reset();
        width = source_width;
        height = source_height;
    }
    const VkDeviceSize bytes =
        static_cast<VkDeviceSize>(width) * height * 4;

    VkBuffer staging{};
    VkDeviceMemory staging_memory{};
    VkBufferCreateInfo buffer{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    buffer.size = bytes;
    buffer.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    check(vkCreateBuffer(g_device, &buffer, nullptr, &staging));
    VkMemoryRequirements requirements{};
    vkGetBufferMemoryRequirements(g_device, staging, &requirements);
    VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    allocation.allocationSize = requirements.size;
    allocation.memoryTypeIndex = memory_type(
        requirements.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    check(vkAllocateMemory(g_device, &allocation, nullptr, &staging_memory));
    check(vkBindBufferMemory(g_device, staging, staging_memory, 0));
    void* mapped{};
    check(vkMapMemory(g_device, staging_memory, 0, bytes, 0, &mapped));
    std::memcpy(mapped, pixels, static_cast<std::size_t>(bytes));
    vkUnmapMemory(g_device, staging_memory);

    if (recreate) {
        VkImageCreateInfo image_info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        image_info.imageType = VK_IMAGE_TYPE_2D;
        image_info.format = VK_FORMAT_R8G8B8A8_UNORM;
        image_info.extent = {width, height, 1};
        image_info.mipLevels = 1;
        image_info.arrayLayers = 1;
        image_info.samples = VK_SAMPLE_COUNT_1_BIT;
        image_info.tiling = VK_IMAGE_TILING_OPTIMAL;
        image_info.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                           VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                           VK_IMAGE_USAGE_SAMPLED_BIT;
        image_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        check(vkCreateImage(g_device, &image_info, nullptr, &image));
        vkGetImageMemoryRequirements(g_device, image, &requirements);
        allocation.allocationSize = requirements.size;
        allocation.memoryTypeIndex = memory_type(
            requirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        check(vkAllocateMemory(g_device, &allocation, nullptr, &memory));
        check(vkBindImageMemory(g_device, image, memory, 0));
    }

    {
        OneShotRecorder recorder;
        VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        barrier.oldLayout = recreate ? VK_IMAGE_LAYOUT_UNDEFINED
                                     : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = image;
        barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        barrier.srcAccessMask =
            recreate ? VkAccessFlags{} : VK_ACCESS_SHADER_READ_BIT;
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(
            recorder.command(),
            recreate ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT
                     : VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1,
            &barrier);
        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {width, height, 1};
        vkCmdCopyBufferToImage(
            recorder.command(), staging, image,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
        barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(
            recorder.command(), VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr,
            1, &barrier);
        recorder.submit();
    }
    vkDestroyBuffer(g_device, staging, nullptr);
    vkFreeMemory(g_device, staging_memory, nullptr);
    if (!recreate) return;

    VkImageViewCreateInfo view_info{
        VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    view_info.image = image;
    view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view_info.format = VK_FORMAT_R8G8B8A8_UNORM;
    view_info.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    check(vkCreateImageView(g_device, &view_info, nullptr, &view));
    VkSamplerCreateInfo sampler_info{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sampler_info.magFilter = VK_FILTER_LINEAR;
    sampler_info.minFilter = VK_FILTER_LINEAR;
    sampler_info.addressModeU = sampler_info.addressModeV =
        sampler_info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampler_info.maxLod = 1.F;
    check(vkCreateSampler(g_device, &sampler_info, nullptr, &sampler));
    descriptor = ImGui_ImplVulkan_AddTexture(
        sampler, view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
}

bool PreviewTexture::download_rgb(
    photara::io::RgbImage& destination,
    const std::uint32_t max_long_edge) const {
    destination = {};
    if (!g_device || !image || width == 0 || height == 0) return false;

    // The QA metrics only read a small long edge, so scale here on the GPU: a
    // 1920 square costs 14.7 MB of transfer and 3.7 M host pixels to convert,
    // where the 640 square costs 1.2 MB and 0.3 M.
    std::uint32_t read_width = width;
    std::uint32_t read_height = height;
    if (max_long_edge != 0) {
        const std::uint32_t long_edge = std::max(width, height);
        if (long_edge > max_long_edge) {
            const double scale =
                static_cast<double>(max_long_edge) / long_edge;
            read_width = std::max<std::uint32_t>(
                1, static_cast<std::uint32_t>(
                       std::lround(static_cast<double>(width) * scale)));
            read_height = std::max<std::uint32_t>(
                1, static_cast<std::uint32_t>(
                       std::lround(static_cast<double>(height) * scale)));
        }
    }
    const bool scaled = read_width != width || read_height != height;

    VkImage scratch{};
    VkDeviceMemory scratch_memory{};
    if (scaled) {
        VkImageCreateInfo scratch_info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        scratch_info.imageType = VK_IMAGE_TYPE_2D;
        scratch_info.format = VK_FORMAT_R8G8B8A8_UNORM;
        scratch_info.extent = {read_width, read_height, 1};
        scratch_info.mipLevels = 1;
        scratch_info.arrayLayers = 1;
        scratch_info.samples = VK_SAMPLE_COUNT_1_BIT;
        scratch_info.tiling = VK_IMAGE_TILING_OPTIMAL;
        scratch_info.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                             VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        scratch_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        check(vkCreateImage(g_device, &scratch_info, nullptr, &scratch));
        VkMemoryRequirements scratch_requirements{};
        vkGetImageMemoryRequirements(
            g_device, scratch, &scratch_requirements);
        VkMemoryAllocateInfo scratch_allocation{
            VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        scratch_allocation.allocationSize = scratch_requirements.size;
        scratch_allocation.memoryTypeIndex = memory_type(
            scratch_requirements.memoryTypeBits,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        check(vkAllocateMemory(
            g_device, &scratch_allocation, nullptr, &scratch_memory));
        check(vkBindImageMemory(g_device, scratch, scratch_memory, 0));
    }

    const VkDeviceSize bytes =
        static_cast<VkDeviceSize>(read_width) * read_height * 4;
    VkBuffer staging{};
    VkDeviceMemory staging_memory{};
    VkBufferCreateInfo buffer{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    buffer.size = bytes;
    buffer.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    check(vkCreateBuffer(g_device, &buffer, nullptr, &staging));
    VkMemoryRequirements requirements{};
    vkGetBufferMemoryRequirements(g_device, staging, &requirements);
    VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    allocation.allocationSize = requirements.size;
    allocation.memoryTypeIndex = memory_type(
        requirements.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    check(vkAllocateMemory(g_device, &allocation, nullptr, &staging_memory));
    check(vkBindBufferMemory(g_device, staging, staging_memory, 0));

    OneShotRecorder recorder;
    VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    barrier.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    barrier.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(
        recorder.command(), VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1,
        &barrier);
    if (scaled) {
        VkImageMemoryBarrier scratch_barrier{
            VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        scratch_barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        scratch_barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        scratch_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        scratch_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        scratch_barrier.image = scratch;
        scratch_barrier.subresourceRange = {
            VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        scratch_barrier.srcAccessMask = 0;
        scratch_barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(
            recorder.command(), VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1,
            &scratch_barrier);
        VkImageBlit blit{};
        blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        blit.srcOffsets[1] = {
            static_cast<std::int32_t>(width),
            static_cast<std::int32_t>(height), 1};
        blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        blit.dstOffsets[1] = {
            static_cast<std::int32_t>(read_width),
            static_cast<std::int32_t>(read_height), 1};
        vkCmdBlitImage(
            recorder.command(), image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            scratch, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit,
            VK_FILTER_LINEAR);
        scratch_barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        scratch_barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        scratch_barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        scratch_barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(
            recorder.command(), VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1,
            &scratch_barrier);
    }
    VkBufferImageCopy copy{};
    copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.imageExtent = {read_width, read_height, 1};
    vkCmdCopyImageToBuffer(
        recorder.command(),
        scaled ? scratch : image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        staging, 1, &copy);
    barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(
        recorder.command(), VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1,
        &barrier);
    recorder.submit();

    void* mapped{};
    check(vkMapMemory(g_device, staging_memory, 0, bytes, 0, &mapped));
    const auto* rgba = static_cast<const std::uint8_t*>(mapped);
    destination.width = read_width;
    destination.height = read_height;
    destination.pixels.resize(
        static_cast<std::size_t>(read_width) * read_height * 3);
    const std::size_t pixels =
        static_cast<std::size_t>(read_width) * read_height;
    for (std::size_t i = 0; i < pixels; ++i) {
        destination.pixels[3 * i] = rgba[4 * i];
        destination.pixels[3 * i + 1] = rgba[4 * i + 1];
        destination.pixels[3 * i + 2] = rgba[4 * i + 2];
    }
    vkUnmapMemory(g_device, staging_memory);
    vkDestroyBuffer(g_device, staging, nullptr);
    vkFreeMemory(g_device, staging_memory, nullptr);
    if (scaled) {
        vkDestroyImage(g_device, scratch, nullptr);
        vkFreeMemory(g_device, scratch_memory, nullptr);
    }
    return !destination.pixels.empty();
}

void ExternalPreview::create(
    const std::uint32_t image_width, const std::uint32_t image_height) {
    reset();
    width = image_width;
    height = image_height;

    photara::io::RgbImage placeholder;
    placeholder.width = width;
    placeholder.height = height;
    placeholder.pixels.assign(
        static_cast<std::size_t>(width) * height * 3, 10);
    display.upload(placeholder);
    g_display_image = display.image;
#if defined(__APPLE__)
    {
        metal_preview_ = std::make_unique<photara::vk::IOSurfacePreview>();
        metal_preview_->create(width, height);
        metal_preview_->create_image(g_device, g_physical_device, width, height, image, memory);
        allocation_size = static_cast<VkDeviceSize>(width) * height * 4;
        VkCommandPoolCreateInfo pool{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pool.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pool.queueFamilyIndex = g_queue_family;
        check(vkCreateCommandPool(g_device, &pool, nullptr, &copy_pool_));
        VkCommandBufferAllocateInfo commands{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        commands.commandPool = copy_pool_;
        commands.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        commands.commandBufferCount = 1;
        check(vkAllocateCommandBuffers(g_device, &commands, &copy_command_));
        VkFenceCreateInfo fence{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        check(vkCreateFence(g_device, &fence, nullptr, &copy_fence_));
        renew_export_handles();
        g_external_image = image;
        g_external_width = width;
        g_external_height = height;
        OneShotRecorder recorder;
        VkImageMemoryBarrier release{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        release.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        release.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        release.srcQueueFamilyIndex = g_queue_family;
        release.dstQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
        release.image = image;
        release.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdPipelineBarrier(recorder.command(), VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
            VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 1, &release);
        recorder.submit();
        return;
    }
#endif

#if defined(_WIN32)
    constexpr auto k_memory_export = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
    constexpr auto k_semaphore_export =
        VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT;
#else
    constexpr auto k_memory_export = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
    constexpr auto k_semaphore_export =
        VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
#endif
    VkExternalMemoryImageCreateInfo external_image{
        VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO};
    external_image.handleTypes = k_memory_export;
    VkImageCreateInfo image_info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    image_info.pNext = &external_image;
    image_info.imageType = VK_IMAGE_TYPE_2D;
    image_info.format = VK_FORMAT_R8G8B8A8_UNORM;
    image_info.extent = {width, height, 1};
    image_info.mipLevels = 1;
    image_info.arrayLayers = 1;
    image_info.samples = VK_SAMPLE_COUNT_1_BIT;
    image_info.tiling = VK_IMAGE_TILING_OPTIMAL;
    image_info.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                       VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                       VK_IMAGE_USAGE_SAMPLED_BIT;
    image_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    check(vkCreateImage(g_device, &image_info, nullptr, &image));
    VkMemoryRequirements requirements{};
    vkGetImageMemoryRequirements(g_device, image, &requirements);
    allocation_size = requirements.size;

#if defined(_WIN32)
    SECURITY_ATTRIBUTES security{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
    VkExportMemoryWin32HandleInfoKHR win32_export{
        VK_STRUCTURE_TYPE_EXPORT_MEMORY_WIN32_HANDLE_INFO_KHR};
    win32_export.pAttributes = &security;
    win32_export.dwAccess = GENERIC_ALL;
#endif
    VkExportMemoryAllocateInfo export_info{
        VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
#if defined(_WIN32)
    export_info.pNext = &win32_export;
#endif
    export_info.handleTypes = k_memory_export;
    VkMemoryDedicatedAllocateInfo dedicated{
        VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
    dedicated.pNext = &export_info;
    dedicated.image = image;
    VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    allocation.pNext = &dedicated;
    allocation.allocationSize = requirements.size;
    allocation.memoryTypeIndex = memory_type(
        requirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    check(vkAllocateMemory(g_device, &allocation, nullptr, &memory));
    check(vkBindImageMemory(g_device, image, memory, 0));

#if defined(_WIN32)
    VkExportSemaphoreWin32HandleInfoKHR semaphore_win32{
        VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_WIN32_HANDLE_INFO_KHR};
    semaphore_win32.pAttributes = &security;
    semaphore_win32.dwAccess = GENERIC_ALL;
#endif
    VkExportSemaphoreCreateInfo semaphore_export{
        VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO};
#if defined(_WIN32)
    semaphore_export.pNext = &semaphore_win32;
#endif
    semaphore_export.handleTypes = k_semaphore_export;
    VkSemaphoreTypeCreateInfo timeline_type{
        VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    timeline_type.pNext = &semaphore_export;
    timeline_type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    timeline_type.initialValue = 0;
    VkSemaphoreCreateInfo semaphore_info{
        VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    semaphore_info.pNext = &timeline_type;
    check(vkCreateSemaphore(
        g_device, &semaphore_info, nullptr, &timeline));

    renew_export_handles();

    OneShotRecorder recorder;
    VkImageMemoryBarrier release{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    release.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    release.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    release.srcQueueFamilyIndex = g_queue_family;
    release.dstQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
    release.image = image;
    release.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(
        recorder.command(), VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
        VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 1,
        &release);
    recorder.submit();

    g_external_image = image;
    g_external_timeline = timeline;
    g_external_width = width;
    g_external_height = height;
    g_ready_value = 0;
    g_consumed_value = 0;
    g_copied_frames = 0;
}

void ExternalPreview::renew_export_handles() {
    close_export_handles();
#if defined(__APPLE__)
    if (!metal_preview_) return;
    memory_handle = metal_preview_->export_fd();
    semaphore_handle = metal_preview_->export_fd();
#elif defined(_WIN32)
    const auto get_memory = reinterpret_cast<PFN_vkGetMemoryWin32HandleKHR>(
        vkGetDeviceProcAddr(g_device, "vkGetMemoryWin32HandleKHR"));
    const auto get_semaphore =
        reinterpret_cast<PFN_vkGetSemaphoreWin32HandleKHR>(
            vkGetDeviceProcAddr(g_device, "vkGetSemaphoreWin32HandleKHR"));
    if (!get_memory || !get_semaphore)
        throw std::runtime_error("Vulkan Win32 export functions missing");
    VkMemoryGetWin32HandleInfoKHR memory_info{
        VK_STRUCTURE_TYPE_MEMORY_GET_WIN32_HANDLE_INFO_KHR};
    memory_info.memory = memory;
    memory_info.handleType =
        VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
    check(get_memory(g_device, &memory_info, &memory_handle));
    VkSemaphoreGetWin32HandleInfoKHR timeline_info{
        VK_STRUCTURE_TYPE_SEMAPHORE_GET_WIN32_HANDLE_INFO_KHR};
    timeline_info.semaphore = timeline;
    timeline_info.handleType =
        VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT;
    check(get_semaphore(g_device, &timeline_info, &semaphore_handle));
#else
    const auto get_memory = reinterpret_cast<PFN_vkGetMemoryFdKHR>(
        vkGetDeviceProcAddr(g_device, "vkGetMemoryFdKHR"));
    const auto get_semaphore = reinterpret_cast<PFN_vkGetSemaphoreFdKHR>(
        vkGetDeviceProcAddr(g_device, "vkGetSemaphoreFdKHR"));
    if (!get_memory || !get_semaphore)
        throw std::runtime_error("Vulkan fd export functions missing");
    VkMemoryGetFdInfoKHR memory_info{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
    memory_info.memory = memory;
    memory_info.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
    int memory_fd = -1;
    check(get_memory(g_device, &memory_info, &memory_fd));
    VkSemaphoreGetFdInfoKHR timeline_info{
        VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR};
    timeline_info.semaphore = timeline;
    timeline_info.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
    int semaphore_fd = -1;
    if (const VkResult semaphore_result =
            get_semaphore(g_device, &timeline_info, &semaphore_fd);
        semaphore_result != VK_SUCCESS) {
        ::close(memory_fd);
        check(semaphore_result);
    }
    // Vulkan exports these CLOEXEC. The trainer inherits the numbers, so the
    // bit has to be clear before posix_spawn.
    const auto inherit = [](const int fd) {
        const int flags = ::fcntl(fd, F_GETFD);
        if (flags >= 0) ::fcntl(fd, F_SETFD, flags & ~FD_CLOEXEC);
    };
    inherit(memory_fd);
    inherit(semaphore_fd);
    memory_handle = memory_fd;
    semaphore_handle = semaphore_fd;
#endif
}

void ExternalPreview::close_export_handles() {
#if defined(_WIN32)
    if (memory_handle) CloseHandle(std::exchange(memory_handle, nullptr));
    if (semaphore_handle)
        CloseHandle(std::exchange(semaphore_handle, nullptr));
#else
    if (memory_handle >= 0) ::close(std::exchange(memory_handle, -1));
    if (semaphore_handle >= 0) ::close(std::exchange(semaphore_handle, -1));
#endif
}

void ExternalPreview::poll() {
#if defined(__APPLE__)
    if (metal_preview_) {
        if (copying_frame_) {
            const auto status = vkGetFenceStatus(g_device, copy_fence_);
            if (status == VK_NOT_READY) return;
            check(status);
            g_consumed_value = 2 * copying_frame_ - 1;
            ++g_copied_frames;
            displayed_camera_revision_ = copying_camera_revision_;
            metal_preview_->consume(copying_frame_);
            copying_frame_ = 0;
        }
        const auto frame = metal_preview_->ready();
        if (frame == 0 || 2 * frame - 1 <= g_consumed_value) return;
        check(vkResetFences(g_device, 1, &copy_fence_));
        check(vkResetCommandBuffer(copy_command_, 0));
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(vkBeginCommandBuffer(copy_command_, &begin));
        record_shared_copy(copy_command_);
        check(vkEndCommandBuffer(copy_command_));
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &copy_command_;
        {
            photara::vk::QueueLock lock(g_queue);
            check(vkQueueSubmit(g_queue, 1, &submit, copy_fence_));
        }
        copying_frame_ = frame;
        copying_camera_revision_ = metal_preview_->camera_revision();
        return;
    }
#endif
    if (!timeline) return;
    // The protocol pins the counter: the trainer announces frame f by
    // signalling 2f-1 and cannot start frame f+1 until this editor answers
    // frame f with 2f, so after consuming frame f the only value that can
    // legitimately appear is 2f+1 (or 1 before anything is consumed). Anything
    // else -- a counter left behind by a trainer that exited mid-run (observed
    // as all ones), a recycled handle -- would otherwise be mistaken for a new
    // frame and make the editor copy an image that will never be written again.
    const std::uint64_t expected =
        g_consumed_value == 0 ? 1 : g_consumed_value + 2;
    std::uint64_t value{};
    if (vkGetSemaphoreCounterValue(g_device, timeline, &value) != VK_SUCCESS)
        return;
    if (value != expected) return;
    g_ready_value = value;
}

std::uint64_t ExternalPreview::camera_revision() const {
#if defined(__APPLE__)
    return displayed_camera_revision_;
#else
    return 0;
#endif
}

void ExternalPreview::consume_without_present() {
    if (g_ready_value <= g_consumed_value) return;
    OneShotRecorder recorder;
    record_shared_copy(recorder.command());

    const VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    const std::uint64_t signal_value = g_ready_value + 1;
    VkTimelineSemaphoreSubmitInfo timeline_info{
        VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
    timeline_info.waitSemaphoreValueCount = 1;
    timeline_info.pWaitSemaphoreValues = &g_ready_value;
    timeline_info.signalSemaphoreValueCount = 1;
    timeline_info.pSignalSemaphoreValues = &signal_value;
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.pNext = &timeline_info;
    submit.waitSemaphoreCount = 1;
    submit.pWaitSemaphores = &timeline;
    submit.pWaitDstStageMask = &wait_stage;
    submit.signalSemaphoreCount = 1;
    submit.pSignalSemaphores = &timeline;
    recorder.submit(submit);
    g_consumed_value = g_ready_value;
    ++g_copied_frames;
}

void ExternalPreview::reset() {
    if (!g_device) return;
    idle_queue();
    g_external_image = {};
    g_display_image = {};
    g_external_timeline = {};
    g_ready_value = g_consumed_value = g_copied_frames = 0;
    close_export_handles();
    if (timeline) vkDestroySemaphore(g_device, timeline, nullptr);
    if (image) vkDestroyImage(g_device, image, nullptr);
    if (memory) vkFreeMemory(g_device, memory, nullptr);
    timeline = {};
    image = {};
    memory = {};
    allocation_size = 0;
    width = height = 0;
#if defined(__APPLE__)
    if (copy_fence_) vkDestroyFence(g_device, copy_fence_, nullptr);
    if (copy_pool_) vkDestroyCommandPool(g_device, copy_pool_, nullptr);
    copy_fence_ = {};
    copy_pool_ = {};
    copy_command_ = {};
    copying_frame_ = copying_camera_revision_ = displayed_camera_revision_ = 0;
    metal_preview_.reset();
#endif
    display.reset();
}

namespace {

constexpr std::uint32_t k_thumb_long_edge = 320;
constexpr std::size_t k_max_inflight = 2;

photara::io::RgbImage load_camera_thumbnail(
    const std::filesystem::path& path) {
    // Ask the JPEG decoder for the largest DCT scale that still covers the
    // thumbnail: decoding the full capture to shrink it afterwards costs about
    // five times more and only the thumbnail pixels survive.
    photara::io::RgbImage rgb = photara::io::load_rgb_with_minimum_size(
        path, k_thumb_long_edge, k_thumb_long_edge);
    const std::uint32_t long_edge = std::max(rgb.width, rgb.height);
    if (long_edge <= k_thumb_long_edge || long_edge == 0) return rgb;
    const float scale =
        static_cast<float>(k_thumb_long_edge) / static_cast<float>(long_edge);
    const std::uint32_t width = std::max(
        1U, static_cast<std::uint32_t>(std::lround(
                static_cast<float>(rgb.width) * scale)));
    const std::uint32_t height = std::max(
        1U, static_cast<std::uint32_t>(std::lround(
                static_cast<float>(rgb.height) * scale)));
    photara::io::RgbImage thumb;
    thumb.width = width;
    thumb.height = height;
    thumb.pixels.resize(static_cast<std::size_t>(width) * height * 3);
    photara::io::resize_bilinear(
        rgb.pixels.data(), rgb.width, rgb.height, 3, thumb.pixels.data(),
        width, height);
    return thumb;
}

}  // namespace

void CameraPhotoCache::clear() {
    for (auto& slot : slots_) {
        if (!slot) continue;
        if (slot->pending.valid()) slot->pending.wait();
        slot->texture.reset();
    }
    slots_.clear();
    ids_.clear();
}

void CameraPhotoCache::resize(const std::size_t view_count) {
    if (view_count == slots_.size()) return;
    if (view_count < slots_.size()) {
        for (std::size_t i = view_count; i < slots_.size(); ++i) {
            if (!slots_[i]) continue;
            if (slots_[i]->pending.valid()) slots_[i]->pending.wait();
            slots_[i]->texture.reset();
        }
    }
    slots_.resize(view_count);
    ids_.resize(view_count);
}

std::size_t CameraPhotoCache::inflight() const {
    std::size_t count = 0;
    for (const auto& slot : slots_)
        if (slot && slot->loading) ++count;
    return count;
}

void CameraPhotoCache::request(
    const std::size_t index, const std::filesystem::path& path) {
    if (index >= slots_.size() || path.empty()) return;
    if (!slots_[index]) slots_[index] = std::make_unique<Slot>();
    Slot& slot = *slots_[index];
    if (slot.path != path) {
        if (slot.pending.valid()) slot.pending.wait();
        slot.texture.reset();
        ids_[index] = {};
        slot.pending = {};
        slot.loading = false;
        slot.failed = false;
        slot.path = path;
    }
    if (slot.failed || slot.loading || ids_[index]) return;
    if (inflight() >= k_max_inflight) return;
    slot.loading = true;
    slot.pending = std::async(std::launch::async, [path] {
        return load_camera_thumbnail(path);
    });
}

void CameraPhotoCache::poll() {
    for (std::size_t i = 0; i < slots_.size(); ++i) {
        Slot* slot = slots_[i].get();
        if (!slot || !slot->loading || !slot->pending.valid()) continue;
        if (slot->pending.wait_for(std::chrono::seconds(0)) !=
            std::future_status::ready)
            continue;
        try {
            const photara::io::RgbImage image = slot->pending.get();
            if (image.width == 0 || image.height == 0 || image.pixels.empty())
                throw std::runtime_error("empty camera thumbnail");
            slot->texture.upload(image);
            ids_[i] = reinterpret_cast<ImTextureID>(slot->texture.descriptor);
        } catch (...) {
            slot->failed = true;
            ids_[i] = {};
        }
        slot->loading = false;
        return;
    }
}

ImTextureID CameraPhotoCache::id(const std::size_t index) const {
    return index < ids_.size() ? ids_[index] : ImTextureID{};
}

namespace {


struct MeshPush {
    float world_to_clip[16];
    float cam0[4];
    float cam1[4];
    float cam2[4];
    float clay_flags[4];
};
static_assert(sizeof(MeshPush) == 128, "mesh push constants must fit in 128 bytes");

VkFormat mesh_depth_format() {
    const VkFormat candidates[] = {
        VK_FORMAT_D32_SFLOAT, VK_FORMAT_D32_SFLOAT_S8_UINT,
        VK_FORMAT_D24_UNORM_S8_UINT, VK_FORMAT_D16_UNORM};
    for (const VkFormat format : candidates) {
        VkFormatProperties properties{};
        vkGetPhysicalDeviceFormatProperties(g_physical_device, format, &properties);
        if (properties.optimalTilingFeatures &
            VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT)
            return format;
    }
    return VK_FORMAT_D32_SFLOAT;
}

[[nodiscard]] std::span<const std::byte> shader_bytes(
    const std::uint32_t* words, const std::size_t count) {
    return std::as_bytes(std::span<const std::uint32_t>(words, count));
}

void destroy_buffer(VkBuffer& buffer, VkDeviceMemory& memory) {
    if (buffer) vkDestroyBuffer(g_device, buffer, nullptr);
    if (memory) vkFreeMemory(g_device, memory, nullptr);
    buffer = {};
    memory = {};
}

bool create_buffer_with_data(
    VkBuffer& buffer, VkDeviceMemory& memory, const VkBufferUsageFlags usage,
    const void* data, const std::size_t bytes) {
    destroy_buffer(buffer, memory);
    if (bytes == 0 || data == nullptr) return true;
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = bytes;
    info.usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    check(vkCreateBuffer(g_device, &info, nullptr, &buffer));
    VkMemoryRequirements requirements{};
    vkGetBufferMemoryRequirements(g_device, buffer, &requirements);
    VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    allocation.allocationSize = requirements.size;
    allocation.memoryTypeIndex = memory_type(
        requirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    check(vkAllocateMemory(g_device, &allocation, nullptr, &memory));
    check(vkBindBufferMemory(g_device, buffer, memory, 0));

    VkBuffer staging{};
    VkDeviceMemory staging_memory{};
    info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    check(vkCreateBuffer(g_device, &info, nullptr, &staging));
    vkGetBufferMemoryRequirements(g_device, staging, &requirements);
    allocation.allocationSize = requirements.size;
    allocation.memoryTypeIndex = memory_type(
        requirements.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    check(vkAllocateMemory(g_device, &allocation, nullptr, &staging_memory));
    check(vkBindBufferMemory(g_device, staging, staging_memory, 0));
    void* mapped{};
    check(vkMapMemory(g_device, staging_memory, 0, bytes, 0, &mapped));
    std::memcpy(mapped, data, bytes);
    vkUnmapMemory(g_device, staging_memory);

    VkCommandPool pool{};
    VkCommandPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pool_info.queueFamilyIndex = g_queue_family;
    check(vkCreateCommandPool(g_device, &pool_info, nullptr, &pool));
    VkCommandBufferAllocateInfo cmd_info{
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cmd_info.commandPool = pool;
    cmd_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cmd_info.commandBufferCount = 1;
    VkCommandBuffer command{};
    check(vkAllocateCommandBuffers(g_device, &cmd_info, &command));
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check(vkBeginCommandBuffer(command, &begin));
    VkBufferCopy copy{};
    copy.size = bytes;
    vkCmdCopyBuffer(command, staging, buffer, 1, &copy);
    check(vkEndCommandBuffer(command));
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &command;
    {
        photara::vk::QueueLock lock(g_queue);
        check(vkQueueSubmit(g_queue, 1, &submit, {}));
        check(vkQueueWaitIdle(g_queue));
    }
    vkDestroyCommandPool(g_device, pool, nullptr);
    vkDestroyBuffer(g_device, staging, nullptr);
    vkFreeMemory(g_device, staging_memory, nullptr);
    return true;
}

void destroy_image(
    VkImage& image, VkDeviceMemory& memory, VkImageView& view) {
    if (view) vkDestroyImageView(g_device, view, nullptr);
    if (image) vkDestroyImage(g_device, image, nullptr);
    if (memory) vkFreeMemory(g_device, memory, nullptr);
    view = {};
    image = {};
    memory = {};
}

void create_sampled_image(
    VkImage& image, VkDeviceMemory& memory, VkImageView& view,
    const std::uint32_t width, const std::uint32_t height) {
    destroy_image(image, memory, view);
    VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    info.imageType = VK_IMAGE_TYPE_2D;
    info.format = VK_FORMAT_R8G8B8A8_UNORM;
    info.extent = {width, height, 1};
    info.mipLevels = 1;
    info.arrayLayers = 1;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    check(vkCreateImage(g_device, &info, nullptr, &image));
    VkMemoryRequirements requirements{};
    vkGetImageMemoryRequirements(g_device, image, &requirements);
    VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    allocation.allocationSize = requirements.size;
    allocation.memoryTypeIndex = memory_type(
        requirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    check(vkAllocateMemory(g_device, &allocation, nullptr, &memory));
    check(vkBindImageMemory(g_device, image, memory, 0));
    VkImageViewCreateInfo view_info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view_info.format = VK_FORMAT_R8G8B8A8_UNORM;
    view_info.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    view_info.image = image;
    check(vkCreateImageView(g_device, &view_info, nullptr, &view));
}

void upload_sampled_image(
    VkImage image, const std::uint32_t width, const std::uint32_t height,
    const std::uint8_t* rgba) {
    const VkDeviceSize bytes =
        static_cast<VkDeviceSize>(width) * height * 4U;
    VkBuffer staging{};
    VkDeviceMemory staging_memory{};
    VkBufferCreateInfo buffer{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    buffer.size = bytes;
    buffer.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    check(vkCreateBuffer(g_device, &buffer, nullptr, &staging));
    VkMemoryRequirements requirements{};
    vkGetBufferMemoryRequirements(g_device, staging, &requirements);
    VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    allocation.allocationSize = requirements.size;
    allocation.memoryTypeIndex = memory_type(
        requirements.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    check(vkAllocateMemory(g_device, &allocation, nullptr, &staging_memory));
    check(vkBindBufferMemory(g_device, staging, staging_memory, 0));
    void* mapped{};
    check(vkMapMemory(g_device, staging_memory, 0, bytes, 0, &mapped));
    std::memcpy(mapped, rgba, static_cast<std::size_t>(bytes));
    vkUnmapMemory(g_device, staging_memory);

    VkCommandPool pool{};
    VkCommandPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pool_info.queueFamilyIndex = g_queue_family;
    check(vkCreateCommandPool(g_device, &pool_info, nullptr, &pool));
    VkCommandBufferAllocateInfo cmd_info{
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cmd_info.commandPool = pool;
    cmd_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cmd_info.commandBufferCount = 1;
    VkCommandBuffer command{};
    check(vkAllocateCommandBuffers(g_device, &cmd_info, &command));
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check(vkBeginCommandBuffer(command, &begin));
    VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(
        command, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1,
        &barrier);
    VkBufferImageCopy copy{};
    copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.imageExtent = {width, height, 1};
    vkCmdCopyBufferToImage(
        command, staging, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
        &copy);
    barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(
        command, VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1,
        &barrier);
    check(vkEndCommandBuffer(command));
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &command;
    {
        photara::vk::QueueLock lock(g_queue);
        check(vkQueueSubmit(g_queue, 1, &submit, {}));
        check(vkQueueWaitIdle(g_queue));
    }
    vkDestroyCommandPool(g_device, pool, nullptr);
    vkDestroyBuffer(g_device, staging, nullptr);
    vkFreeMemory(g_device, staging_memory, nullptr);
}

}  // namespace

void MeshPreviewRenderer::destroy_mesh_buffers() {
    mesh_data_.reset();
    if (!g_device) {
        vertex_buffer_ = {};
        index_buffer_ = {};
        edge_buffer_ = {};
        vertex_memory_ = {};
        index_memory_ = {};
        edge_memory_ = {};
        index_count_ = 0;
        edge_count_ = 0;
        return;
    }
    idle_queue();
    destroy_buffer(vertex_buffer_, vertex_memory_);
    destroy_buffer(index_buffer_, index_memory_);
    destroy_buffer(edge_buffer_, edge_memory_);
    index_count_ = 0;
    edge_count_ = 0;
}

void MeshPreviewRenderer::destroy_frames() {
    if (!g_device) {
        for (Frame& frame : frames_) frame = {};
        width_ = 0;
        height_ = 0;
        display_ = -1;
        write_ = 0;
        return;
    }
    idle_queue();
    for (Frame& frame : frames_) {
        if (frame.descriptor)
            ImGui_ImplVulkan_RemoveTexture(frame.descriptor);
        if (frame.sampler) vkDestroySampler(g_device, frame.sampler, nullptr);
        if (frame.command && command_pool_)
            vkFreeCommandBuffers(g_device, command_pool_, 1, &frame.command);
        if (frame.fence) vkDestroyFence(g_device, frame.fence, nullptr);
        frame = {};
    }
    width_ = 0;
    height_ = 0;
    display_ = -1;
    write_ = 0;
}

void MeshPreviewRenderer::destroy_albedo() {
    if (!g_device) {
        albedo_image_ = {};
        albedo_memory_ = {};
        albedo_view_ = {};
        albedo_sampler_ = {};
        albedo_set_ = {};
        albedo_pool_ = {};
        albedo_layout_ = {};
        albedo_width_ = 0;
        albedo_height_ = 0;
        return;
    }
    idle_queue();
    if (albedo_view_) vkDestroyImageView(g_device, albedo_view_, nullptr);
    if (albedo_image_) vkDestroyImage(g_device, albedo_image_, nullptr);
    if (albedo_memory_) vkFreeMemory(g_device, albedo_memory_, nullptr);
    if (albedo_sampler_) vkDestroySampler(g_device, albedo_sampler_, nullptr);
    if (albedo_pool_) vkDestroyDescriptorPool(g_device, albedo_pool_, nullptr);
    if (albedo_layout_)
        vkDestroyDescriptorSetLayout(g_device, albedo_layout_, nullptr);
    albedo_view_ = {};
    albedo_image_ = {};
    albedo_memory_ = {};
    albedo_sampler_ = {};
    albedo_set_ = {};
    albedo_pool_ = {};
    albedo_layout_ = {};
    albedo_width_ = 0;
    albedo_height_ = 0;
}

void MeshPreviewRenderer::destroy_pipeline() {
    if (!g_device) {
        wire_pipeline_ = {};
        fill_pipeline_ = {};
        render_pass_ = {};
        command_pool_ = {};
        return;
    }
    idle_queue();
    // The wire pipeline borrows the fill pipeline's layout.
    wire_pipeline_ = {};
    fill_pipeline_ = {};
    render_pass_ = {};
    if (command_pool_)
        vkDestroyCommandPool(g_device, command_pool_, nullptr);
    command_pool_ = {};
}

void MeshPreviewRenderer::reset() {
    destroy_frames();
    destroy_mesh_buffers();
    destroy_pipeline();
    destroy_albedo();
    runtime_ = {};
}

bool MeshPreviewRenderer::ensure_runtime() {
    if (runtime_.valid()) return true;
    if (!g_runtime.valid()) return false;
    runtime_ = g_runtime;
    return true;
}

bool MeshPreviewRenderer::ensure_pipeline() {
    if (fill_pipeline_.valid() && wire_pipeline_.valid() && render_pass_.valid())
        return true;
    destroy_pipeline();
    if (!ensure_runtime()) return false;

    const VkFormat depth_format = mesh_depth_format();
    photara::vk::AttachmentDesc attachments[2]{};
    attachments[0].format = VK_FORMAT_R8G8B8A8_UNORM;
    attachments[1].format = depth_format;
    attachments[1].store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    attachments[1].final_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    attachments[1].depth = true;
    photara::vk::SubpassDependencyDesc dependencies[2]{};
    dependencies[0].src_stage = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    dependencies[0].dst_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
    dependencies[0].src_access = VK_ACCESS_SHADER_READ_BIT;
    dependencies[0].dst_access = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                 VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    dependencies[1].src_subpass = 0;
    dependencies[1].dst_subpass = VK_SUBPASS_EXTERNAL;
    dependencies[1].src_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dependencies[1].dst_stage = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    dependencies[1].src_access = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    dependencies[1].dst_access = VK_ACCESS_SHADER_READ_BIT;
    render_pass_ = runtime_.create_render_pass(attachments, dependencies);

    if (!ensure_albedo()) return false;

    const photara::vk::VertexAttribute attributes[] = {
        {0, VK_FORMAT_R32G32B32_SFLOAT, 0},
        {1, VK_FORMAT_R32G32B32_SFLOAT, 16},
        {2, VK_FORMAT_R32G32B32_SFLOAT, 32},
        {3, VK_FORMAT_R32G32_SFLOAT, 48},
    };
    photara::vk::GraphicsDesc fill;
    fill.vertex_spirv = shader_bytes(mesh_shaders::k_vert, std::size(mesh_shaders::k_vert));
    fill.fragment_spirv = shader_bytes(mesh_shaders::k_frag, std::size(mesh_shaders::k_frag));
    fill.set_layout = albedo_layout_;
    fill.push_bytes = sizeof(MeshPush);
    fill.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    fill.vertex_stride = sizeof(MeshGpuVertex);
    fill.attributes = attributes;
    fill.depth_test = true;
    fill.depth_write = true;
    fill.depth_compare = VK_COMPARE_OP_LESS;
    fill.render_pass = render_pass_.handle();
    fill_pipeline_ = runtime_.create_graphics(fill);

    photara::vk::GraphicsDesc wire = fill;
    wire.fragment_spirv = shader_bytes(
        mesh_shaders::k_wire_frag, std::size(mesh_shaders::k_wire_frag));
    wire.pipeline_layout = fill_pipeline_.layout();
    wire.topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
    wire.depth_write = false;
    wire.depth_compare = VK_COMPARE_OP_LESS_OR_EQUAL;
    wire.depth_bias = true;
    wire.depth_bias_constant = -1.F;
    wire.depth_bias_slope = -1.F;
    wire_pipeline_ = runtime_.create_graphics(wire);

    VkCommandPoolCreateInfo pool{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pool.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pool.queueFamilyIndex = g_queue_family;
    check(vkCreateCommandPool(g_device, &pool, nullptr, &command_pool_));
    return fill_pipeline_.valid() && wire_pipeline_.valid();
}

void MeshPreviewRenderer::bind_albedo_view(VkImageView view) {
    if (!albedo_set_ || !albedo_sampler_ || !view) return;
    VkDescriptorImageInfo image{};
    image.sampler = albedo_sampler_;
    image.imageView = view;
    image.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = albedo_set_;
    write.dstBinding = 0;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    write.pImageInfo = &image;
    vkUpdateDescriptorSets(g_device, 1, &write, 0, nullptr);
}

bool MeshPreviewRenderer::ensure_albedo() {
    if (albedo_set_ && albedo_view_) return true;
    if (!g_device) return false;

    if (!albedo_layout_) {
        VkDescriptorSetLayoutBinding binding{};
        binding.binding = 0;
        binding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        binding.descriptorCount = 1;
        binding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
        VkDescriptorSetLayoutCreateInfo layout{
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        layout.bindingCount = 1;
        layout.pBindings = &binding;
        check(vkCreateDescriptorSetLayout(
            g_device, &layout, nullptr, &albedo_layout_));
    }
    if (!albedo_pool_) {
        VkDescriptorPoolSize size{};
        size.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        size.descriptorCount = 1;
        VkDescriptorPoolCreateInfo pool{
            VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pool.maxSets = 1;
        pool.poolSizeCount = 1;
        pool.pPoolSizes = &size;
        check(vkCreateDescriptorPool(g_device, &pool, nullptr, &albedo_pool_));
    }
    if (!albedo_set_) {
        VkDescriptorSetAllocateInfo alloc{
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        alloc.descriptorPool = albedo_pool_;
        alloc.descriptorSetCount = 1;
        alloc.pSetLayouts = &albedo_layout_;
        check(vkAllocateDescriptorSets(g_device, &alloc, &albedo_set_));
    }
    if (!albedo_sampler_) {
        VkSamplerCreateInfo sampler{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sampler.magFilter = VK_FILTER_LINEAR;
        sampler.minFilter = VK_FILTER_LINEAR;
        sampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        sampler.addressModeU = sampler.addressModeV = sampler.addressModeW =
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sampler.maxLod = 1.F;
        check(vkCreateSampler(g_device, &sampler, nullptr, &albedo_sampler_));
    }
    if (!albedo_view_) {
        const std::uint8_t white[4] = {255, 255, 255, 255};
        create_sampled_image(albedo_image_, albedo_memory_, albedo_view_, 1, 1);
        upload_sampled_image(albedo_image_, 1, 1, white);
        albedo_width_ = 1;
        albedo_height_ = 1;
        bind_albedo_view(albedo_view_);
    }
    return albedo_set_ != VK_NULL_HANDLE;
}

void MeshPreviewRenderer::set_albedo(const MeshGpuTexture& atlas) {
    if (!g_device || !ensure_albedo()) return;
    if (atlas.width == 0 || atlas.height == 0 || atlas.pixels.size() <
            static_cast<std::size_t>(atlas.width) * atlas.height * 4U) {
        if (albedo_width_ != 1 || albedo_height_ != 1) {
            idle_queue();
            const std::uint8_t white[4] = {255, 255, 255, 255};
            create_sampled_image(
                albedo_image_, albedo_memory_, albedo_view_, 1, 1);
            upload_sampled_image(albedo_image_, 1, 1, white);
            albedo_width_ = 1;
            albedo_height_ = 1;
            bind_albedo_view(albedo_view_);
        }
        return;
    }
    idle_queue();
    create_sampled_image(
        albedo_image_, albedo_memory_, albedo_view_, atlas.width, atlas.height);
    upload_sampled_image(
        albedo_image_, atlas.width, atlas.height, atlas.pixels.data());
    albedo_width_ = atlas.width;
    albedo_height_ = atlas.height;
    bind_albedo_view(albedo_view_);
}

bool MeshPreviewRenderer::ensure_frames(
    const std::uint32_t width, const std::uint32_t height) {
    if (width_ == width && height_ == height && frames_[0].framebuffer.valid())
        return true;
    destroy_frames();
    if (!ensure_pipeline()) return false;
    width_ = width;
    height_ = height;
    const VkFormat depth_format = mesh_depth_format();
    VkCommandBufferAllocateInfo cmd_info{
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cmd_info.commandPool = command_pool_;
    cmd_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cmd_info.commandBufferCount = 1;
    for (Frame& frame : frames_) {
        photara::vk::ImageDesc color_desc;
        color_desc.width = width;
        color_desc.height = height;
        color_desc.format = VK_FORMAT_R8G8B8A8_UNORM;
        color_desc.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                           VK_IMAGE_USAGE_SAMPLED_BIT;
        frame.color = runtime_.create_image(color_desc);
        photara::vk::ImageDesc depth_desc = color_desc;
        depth_desc.format = depth_format;
        depth_desc.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
        frame.depth = runtime_.create_image(depth_desc);
        frame.color_view = runtime_.create_image_view(
            frame.color.handle(), VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT);
        frame.depth_view = runtime_.create_image_view(
            frame.depth.handle(), depth_format, VK_IMAGE_ASPECT_DEPTH_BIT);
        const VkImageView fb_views[] = {
            frame.color_view.handle(), frame.depth_view.handle()};
        frame.framebuffer = runtime_.create_framebuffer(
            render_pass_, fb_views, width, height);

        VkSamplerCreateInfo sampler{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sampler.magFilter = VK_FILTER_LINEAR;
        sampler.minFilter = VK_FILTER_LINEAR;
        sampler.addressModeU = sampler.addressModeV = sampler.addressModeW =
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sampler.maxLod = 1.F;
        check(vkCreateSampler(g_device, &sampler, nullptr, &frame.sampler));
        frame.descriptor = ImGui_ImplVulkan_AddTexture(
            frame.sampler, frame.color_view.handle(),
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

        check(vkAllocateCommandBuffers(g_device, &cmd_info, &frame.command));
        VkFenceCreateInfo fence{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        fence.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        check(vkCreateFence(g_device, &fence, nullptr, &frame.fence));
    }
    return true;
}

void MeshPreviewRenderer::set_mesh(std::shared_ptr<const MeshGpuData> data) {
    destroy_mesh_buffers();
    mesh_data_ = std::move(data);
    if (!mesh_data_ || mesh_data_->vertices.empty() || mesh_data_->indices.size() < 3) return;
    create_buffer_with_data(
        vertex_buffer_, vertex_memory_, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
        mesh_data_->vertices.data(), mesh_data_->vertices.size() * sizeof(MeshGpuVertex));
    create_buffer_with_data(
        index_buffer_, index_memory_, VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
        mesh_data_->indices.data(), mesh_data_->indices.size() * sizeof(std::uint32_t));
    index_count_ = static_cast<std::uint32_t>(mesh_data_->indices.size());
}

void MeshPreviewRenderer::ensure_wireframe() {
    if (edge_buffer_ || !mesh_data_) return;
    const auto& indices = mesh_data_->indices;
    std::vector<std::uint32_t> edges;
    edges.reserve(indices.size() * 2U);
    for (std::size_t i = 0; i + 2 < indices.size(); i += 3) {
        const auto a = indices[i], b = indices[i + 1], c = indices[i + 2];
        edges.insert(edges.end(), {a, b, b, c, c, a});
    }
    create_buffer_with_data(
        edge_buffer_, edge_memory_, VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
        edges.data(), edges.size() * sizeof(std::uint32_t));
    edge_count_ = static_cast<std::uint32_t>(edges.size());
}

bool MeshPreviewRenderer::draw(
    const std::uint32_t width, const std::uint32_t height,
    const MeshPreviewUniforms& uniforms) {
    if (!g_device || index_count_ == 0 || width == 0 || height == 0)
        return false;
    if (uniforms.wireframe) ensure_wireframe();
    if (!ensure_frames(width, height)) return false;
    Frame& frame = frames_[write_];
    check(vkWaitForFences(g_device, 1, &frame.fence, VK_TRUE, UINT64_MAX));
    check(vkResetFences(g_device, 1, &frame.fence));
    check(vkResetCommandBuffer(frame.command, 0));
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check(vkBeginCommandBuffer(frame.command, &begin));

    VkClearValue clears[2]{};
    clears[0].color = {{
        uniforms.background[0], uniforms.background[1], uniforms.background[2],
        1.F}};
    clears[1].depthStencil = {1.F, 0};
    VkRenderPassBeginInfo pass{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    pass.renderPass = render_pass_.handle();
    pass.framebuffer = frame.framebuffer.handle();
    pass.renderArea.extent = {width, height};
    pass.clearValueCount = 2;
    pass.pClearValues = clears;
    vkCmdBeginRenderPass(frame.command, &pass, VK_SUBPASS_CONTENTS_INLINE);
    VkViewport viewport{};
    viewport.width = static_cast<float>(width);
    viewport.height = static_cast<float>(height);
    viewport.maxDepth = 1.F;
    VkRect2D scissor{};
    scissor.extent = {width, height};
    vkCmdSetViewport(frame.command, 0, 1, &viewport);
    vkCmdSetScissor(frame.command, 0, 1, &scissor);

    MeshPush push{};
    std::memcpy(push.world_to_clip, uniforms.world_to_clip.data(), 16 * 4);
    const float* w2c = uniforms.world_to_camera.data();
    push.cam0[0] = w2c[0];
    push.cam0[1] = w2c[4];
    push.cam0[2] = w2c[8];
    push.cam1[0] = w2c[1];
    push.cam1[1] = w2c[5];
    push.cam1[2] = w2c[9];
    push.cam2[0] = w2c[2];
    push.cam2[1] = w2c[6];
    push.cam2[2] = w2c[10];
    push.clay_flags[0] = uniforms.clay[0];
    push.clay_flags[1] = uniforms.clay[1];
    push.clay_flags[2] = uniforms.clay[2];
    push.clay_flags[3] = uniforms.textured
        ? 2.F
        : (uniforms.vertex_colour ? 1.F : 0.F);
    vkCmdPushConstants(
        frame.command, fill_pipeline_.layout(),
        VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
        sizeof(push), &push);
    if (albedo_set_)
        vkCmdBindDescriptorSets(
            frame.command, VK_PIPELINE_BIND_POINT_GRAPHICS, fill_pipeline_.layout(),
            0, 1, &albedo_set_, 0, nullptr);

    const VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(frame.command, 0, 1, &vertex_buffer_, &offset);
    vkCmdBindIndexBuffer(
        frame.command, index_buffer_, 0, VK_INDEX_TYPE_UINT32);
    vkCmdBindPipeline(
        frame.command, VK_PIPELINE_BIND_POINT_GRAPHICS, fill_pipeline_.handle());
    vkCmdDrawIndexed(frame.command, index_count_, 1, 0, 0, 0);
    if (uniforms.wireframe && edge_count_ > 0) {
        vkCmdBindPipeline(
            frame.command, VK_PIPELINE_BIND_POINT_GRAPHICS, wire_pipeline_.handle());
        vkCmdBindIndexBuffer(
            frame.command, edge_buffer_, 0, VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexed(frame.command, edge_count_, 1, 0, 0, 0);
    }
    vkCmdEndRenderPass(frame.command);
    check(vkEndCommandBuffer(frame.command));
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &frame.command;
    {
        photara::vk::QueueLock lock(g_queue);
        check(vkQueueSubmit(g_queue, 1, &submit, frame.fence));
    }
    display_ = write_;
    write_ = (write_ + 1) % k_frames;
    return frame.descriptor != VK_NULL_HANDLE;
}

}  // namespace editor::gpu
