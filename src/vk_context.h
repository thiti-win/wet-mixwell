// Vulkan setup shared by the whole app: instance, chosen GPU, device and queue.
#pragma once
#include <VkBootstrap.h>
#include <vk_mem_alloc.h>
#include <vulkan/vk_enum_string_helper.h>

#include <stdexcept>
#include <string>

struct GLFWwindow;

// Stop with a readable message if a Vulkan call failed (e.g. "VK_ERROR_OUT_OF_DEVICE_MEMORY").
inline void check(VkResult result, const char* what) {
    if (result != VK_SUCCESS)
        throw std::runtime_error(std::string(what) + ": " + string_VkResult(result));
}

// vk-bootstrap returns either a value or an error. Stop with a clear message on error.
template <typename T>
T unwrap(vkb::Result<T> result, const char* what) {
    if (!result) throw std::runtime_error(std::string(what) + ": " + result.error().message());
    return result.value();
}

struct VkContext {
    vkb::Instance instance;                  // our connection to Vulkan (+ validation in Debug)
    VkSurfaceKHR surface = VK_NULL_HANDLE;   // the window, as Vulkan sees it
    vkb::PhysicalDevice gpu;                 // the physical GPU we picked
    vkb::Device device;                      // our logical connection to that GPU
    VkQueue queue = VK_NULL_HANDLE;          // one queue runs compute, copies and present
    uint32_t queueFamily = 0;                // which family that queue belongs to
    VmaAllocator allocator = VK_NULL_HANDLE; // hands out GPU memory for images and buffers (VMA)
    bool pipelineStats = false;              // the driver can report compiler statistics (profiling)
};

VkContext createContext(GLFWwindow* window);
void destroyContext(VkContext& ctx);

// Is the validation layer on (Debug build)? How many messages has it printed so far?
// The course target is zero.
bool validationEnabled();
int validationMessageCount();
