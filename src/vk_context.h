// Vulkan setup shared by the whole app: instance, chosen GPU, device and queue.
#pragma once
#include <VkBootstrap.h>

struct GLFWwindow;

struct VkContext {
    vkb::Instance instance;                  // our connection to Vulkan (+ validation in Debug)
    VkSurfaceKHR surface = VK_NULL_HANDLE;   // the window, as Vulkan sees it
    vkb::PhysicalDevice gpu;                 // the physical GPU we picked
    vkb::Device device;                      // our logical connection to that GPU
    VkQueue queue = VK_NULL_HANDLE;          // one queue runs compute, copies and present
    uint32_t queueFamily = 0;                // which family that queue belongs to
};

VkContext createContext(GLFWwindow* window);
void destroyContext(VkContext& ctx);

// How many validation messages were printed so far. The course target is zero.
int validationMessageCount();
