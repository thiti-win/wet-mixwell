// Per-frame GPU work: record commands, submit them, show the result.
#pragma once
#include "compute_pass.h"
#include "gpu_buffer.h"
#include "gpu_image.h"
#include "gpu_timer.h"
#include "scene.h"
#include "swapchain.h"

#include <string>
#include <vector>

// The picture is computed at a fixed size (chosen at startup, --size), then scaled to the
// window. That way GPU timings don't depend on the window size. The proposal's target is
// 1080p, so that is the default.
constexpr VkExtent2D kDefaultRenderSize = {1920, 1080};
constexpr float kDefaultStrokeCutoff = 20.0f;   // strokes move nothing beyond 20 eps from a segment
constexpr float kNoStrokeCutoff = 1e30f;        // "no cutoff": farther than anything on the canvas
// Where the waits' random numbers come from (an ablation; must match NOISE_* in walk.comp).
enum NoiseMode : uint32_t { kNoiseIndependent = 0, kNoiseShared = 1, kNoiseSequence = 2 };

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
    VkExtent2D renderSize{};   // pixels computed per frame
    GpuImage accum;            // running sum of samples (RGBA float: rgb = colors, a = count)
    GpuImage display;          // the average, 8 bits per channel, copied to the screen
    GpuBuffer events;          // the scene's events, read by the walk shader (room for kMaxEvents)
    uint32_t eventCount = 0;   // how many of them the next frame uses
    uint32_t slotEventCount[kFramesInFlight] = {};   // the count each frame slot was last submitted with
    float baseColor[4] = {};   // paper color
    float diffusivity = 0.0f;  // D: how fast ink spreads during waits
    float strokeCutoff = kDefaultStrokeCutoff;   // in units of the stroke's eps
    uint32_t noiseMode = kNoiseIndependent;      // see NoiseMode
    float view[4] = {};        // canvas area shown in the image: x0, y0 (top-left), x1, y1 (bottom-right)
    ComputePass walk;          // the backward walk, one sample per pixel (shaders/walk.comp)
    ComputePass resolve;       // sum / count -> display image (shaders/resolve.comp)
    GpuTimer timer;            // GPU time of each pass
    uint32_t sampleCount = 0;  // samples summed in accum since the last reset
    uint32_t maxSamples = 0;   // stop adding samples at this many (0 = no limit)
    uint64_t frameNumber = 0;
};

Renderer createRenderer(const VkContext& ctx, const Scene& scene, VkExtent2D renderSize);
void destroyRenderer(const VkContext& ctx, Renderer& r);

// Gives the walk a new event list (events[firstChanged...] are new or changed) and restarts
// the accumulation, since the picture changed. Adding events at the end is free: frames still
// on the GPU only read up to the count they were submitted with. Changing events they may
// still read (clear, undo, load) first waits for the GPU to finish.
void setEvents(const VkContext& ctx, Renderer& r, const std::vector<GpuEvent>& events, size_t firstChanged);

// Sets the diffusivity D the walk uses. If it changed, the average restarts (it's only a
// push constant, so nothing needs to be uploaded).
void setDiffusivity(Renderer& r, float diffusivity);

// Sets the canvas area shown (x0, y0, x1, y1). If it changed, the average restarts.
void setView(Renderer& r, const float view[4]);

// Copies the accumulated image back to the CPU and writes the average (sum / count) to a
// NumPy .npy file: height x width x 3 float32 RGB. Call after at least one frame, with
// the GPU idle.
void saveImage(const VkContext& ctx, const Renderer& r, const std::string& path);

struct ImDrawData;   // the UI panel's triangles, made by ImGui::Render()

// Draws and shows one frame, with the UI panel on top. Returns false when the swapchain
// must be rebuilt (the window changed size).
bool drawFrame(const VkContext& ctx, Swapchain& sc, Renderer& r, ImDrawData* ui);
