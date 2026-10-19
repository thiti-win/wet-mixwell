// GPU timestamps: the GPU writes its own clock before and after each pass, so we measure
// how long each pass really takes on the GPU (the course requires this; FPS alone doesn't count).
#pragma once
#include "vk_context.h"

#include <string>
#include <vector>

// Timings are reported as the median over this many frames (as promised in the proposal).
constexpr size_t kTimingHistory = 300;

struct GpuTimer {
    VkQueryPool pool = VK_NULL_HANDLE;           // slots the GPU writes timestamps into
    std::vector<std::string> passNames;          // pass i = time between timestamps i and i+1
    double msPerTick = 0.0;                      // length of one GPU clock tick, in milliseconds
    uint64_t tickMask = 0;                       // which bits of a timestamp are valid
    std::vector<bool> pending;                   // per frame slot: recorded, not yet read back
    std::vector<std::vector<float>> historyMs;   // historyMs[pass]: the last kTimingHistory times
    size_t historyNext = 0;                      // where the next time goes (ring buffer)
};

// frameSlots: one set of timestamps per frame in flight, so frames never overwrite each other.
GpuTimer createGpuTimer(const VkContext& ctx, std::vector<std::string> passNames, uint32_t frameSlots);
void destroyGpuTimer(const VkContext& ctx, GpuTimer& t);

// While recording a frame: timerFrameStart once, then timerPassEnd after each pass.
void timerFrameStart(GpuTimer& t, VkCommandBuffer cmd, uint32_t slot);
void timerPassEnd(GpuTimer& t, VkCommandBuffer cmd, uint32_t slot, uint32_t pass);

// Reads back a slot's timestamps. Call only after that slot's fence has signaled.
void timerCollect(GpuTimer& t, const VkContext& ctx, uint32_t slot);

float timerMedianMs(const GpuTimer& t, uint32_t pass);
size_t timerSampleCount(const GpuTimer& t);
std::string timerSummary(const GpuTimer& t);   // e.g. "test pattern 0.012 ms | copy to screen 0.031 ms"
