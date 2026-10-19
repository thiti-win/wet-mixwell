#include "gpu_timer.h"

#include <algorithm>
#include <cstdio>
#include <utility>

namespace {
uint32_t timestampsPerSlot(const GpuTimer& t) { return static_cast<uint32_t>(t.passNames.size()) + 1; }
}  // namespace

GpuTimer createGpuTimer(const VkContext& ctx, std::vector<std::string> passNames, uint32_t frameSlots) {
    GpuTimer t;
    t.passNames = std::move(passNames);

    // Not every queue can write timestamps; timestampValidBits says how many bits are real.
    uint32_t validBits = ctx.gpu.get_queue_families()[ctx.queueFamily].timestampValidBits;
    if (validBits == 0) throw std::runtime_error("this queue cannot write GPU timestamps");
    t.tickMask = validBits >= 64 ? ~0ull : (1ull << validBits) - 1;
    t.msPerTick = ctx.gpu.properties.limits.timestampPeriod / 1e6;   // timestampPeriod is in ns

    t.pending.assign(frameSlots, false);
    t.historyMs.resize(t.passNames.size());

    VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    info.queryType = VK_QUERY_TYPE_TIMESTAMP;
    info.queryCount = frameSlots * timestampsPerSlot(t);
    check(vkCreateQueryPool(ctx.device.device, &info, nullptr, &t.pool), "create query pool");
    return t;
}

void destroyGpuTimer(const VkContext& ctx, GpuTimer& t) {
    vkDestroyQueryPool(ctx.device.device, t.pool, nullptr);
}

void timerFrameStart(GpuTimer& t, VkCommandBuffer cmd, uint32_t slot) {
    uint32_t first = slot * timestampsPerSlot(t);
    vkCmdResetQueryPool(cmd, t.pool, first, timestampsPerSlot(t));   // clear this slot's old values
    // ALL_COMMANDS: the timestamp is written once all earlier GPU work has fully finished.
    vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, t.pool, first);
    t.pending[slot] = true;
}

void timerPassEnd(GpuTimer& t, VkCommandBuffer cmd, uint32_t slot, uint32_t pass) {
    vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, t.pool,
                         slot * timestampsPerSlot(t) + pass + 1);
}

void timerCollect(GpuTimer& t, const VkContext& ctx, uint32_t slot) {
    if (!t.pending[slot]) return;   // nothing recorded in this slot yet, or already read
    t.pending[slot] = false;

    uint32_t count = timestampsPerSlot(t);
    std::vector<uint64_t> ticks(count);
    check(vkGetQueryPoolResults(ctx.device.device, t.pool, slot * count, count,
                                count * sizeof(uint64_t), ticks.data(), sizeof(uint64_t),
                                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT),
          "read timestamps");

    for (size_t pass = 0; pass < t.passNames.size(); ++pass) {
        uint64_t elapsed = (ticks[pass + 1] - ticks[pass]) & t.tickMask;   // mask handles clock wrap-around
        float ms = static_cast<float>(elapsed * t.msPerTick);
        std::vector<float>& history = t.historyMs[pass];
        if (history.size() < kTimingHistory) history.push_back(ms);
        else history[t.historyNext] = ms;   // full: overwrite the oldest
    }
    t.historyNext = (t.historyNext + 1) % kTimingHistory;
}

float timerMedianMs(const GpuTimer& t, uint32_t pass) {
    std::vector<float> sorted = t.historyMs[pass];   // copy: nth_element reorders
    if (sorted.empty()) return 0.0f;
    auto middle = sorted.begin() + sorted.size() / 2;
    std::nth_element(sorted.begin(), middle, sorted.end());
    return *middle;
}

size_t timerSampleCount(const GpuTimer& t) { return t.historyMs.empty() ? 0 : t.historyMs[0].size(); }

std::string timerSummary(const GpuTimer& t) {
    std::string summary;
    char part[128];
    for (uint32_t pass = 0; pass < t.passNames.size(); ++pass) {
        std::snprintf(part, sizeof(part), "%s%s %.3f ms", pass > 0 ? " | " : "",
                      t.passNames[pass].c_str(), timerMedianMs(t, pass));
        summary += part;
    }
    return summary;
}
