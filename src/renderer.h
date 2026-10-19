// Per-frame GPU work: record commands, submit them, show the result.
#pragma once
#include "swapchain.h"

#include <vector>

// The CPU may record frame N+1 while the GPU still runs frame N. Each of these
// "frames in flight" has its own command buffer and sync objects.
constexpr int kFramesInFlight = 2;

struct FrameData {
    VkCommandPool pool = VK_NULL_HANDLE;          // memory for this frame's commands
    VkCommandBuffer cmd = VK_NULL_HANDLE;         // the command list we record every frame
    VkFence done = VK_NULL_HANDLE;                // GPU -> CPU: "this frame's work is finished"
    VkSemaphore imageAcquired = VK_NULL_HANDLE;   // GPU -> GPU: "the swapchain image is free"
};

struct Renderer {
    FrameData frames[kFramesInFlight];
    std::vector<VkSemaphore> renderDone;   // GPU -> GPU: "image drawn, may be shown"; one per swapchain image
    uint64_t frameNumber = 0;
};

Renderer createRenderer(const VkContext& ctx);
void destroyRenderer(const VkContext& ctx, Renderer& r);

// Draws and shows one frame. Returns false when the swapchain must be rebuilt
// (the window changed size).
bool drawFrame(const VkContext& ctx, Swapchain& sc, Renderer& r, float timeSeconds);
