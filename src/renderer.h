// Per-frame GPU work: record commands, submit them, show the result.
#pragma once
#include "compute_pass.h"
#include "gpu_buffer.h"
#include "gpu_image.h"
#include "gpu_timer.h"
#include "scene.h"
#include "swapchain.h"

#include <vector>

// The picture is computed at a fixed size, then scaled to the window. That way GPU
// timings don't depend on the window size (the proposal's target is 1080p).
constexpr VkExtent2D kRenderSize = {1920, 1080};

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
    GpuImage display;          // what the walk shader draws into (RGBA, kRenderSize)
    GpuBuffer events;          // the scene's events, read by the walk shader
    uint32_t eventCount = 0;
    float baseColor[4] = {};   // paper color
    float view[4] = {};        // canvas area shown in the image: x0, y0, x1, y1
    ComputePass walk;          // the backward walk (shaders/walk.comp)
    GpuTimer timer;            // GPU time of each pass
    uint64_t frameNumber = 0;
};

Renderer createRenderer(const VkContext& ctx, const Scene& scene);
void destroyRenderer(const VkContext& ctx, Renderer& r);

struct ImDrawData;   // the UI panel's triangles, made by ImGui::Render()

// Draws and shows one frame, with the UI panel on top. Returns false when the swapchain
// must be rebuilt (the window changed size).
bool drawFrame(const VkContext& ctx, Swapchain& sc, Renderer& r, ImDrawData* ui);
