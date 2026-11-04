#include "renderer.h"

#include "npy.h"

#include <imgui_impl_vulkan.h>

#include <algorithm>
#include <cmath>
#include <iterator>

namespace {

// The compiled shaders, embedded by CMake (glslc output: a list of 32-bit numbers).
const uint32_t kWalkSpirv[] = {
#include "walk.comp.inc"
};
const uint32_t kResolveSpirv[] = {
#include "resolve.comp.inc"
};

// Must match the push_constant block in walk.comp.
struct WalkPush {
    float view[4];
    float baseColor[4];
    float jitter[2];
    uint32_t eventCount;
    uint32_t sampleIndex;
    float diffusivity;
    float strokeCutoff;
    uint32_t noiseMode;
};
static_assert(sizeof(WalkPush) == 60, "must match the push_constant block in walk.comp");

// The passes we time, in the order they run (same order as the names given to the timer).
enum Pass : uint32_t { kPassWalk, kPassResolve, kPassCopyToScreen, kPassUi };

// Where inside every pixel sample s (= 1, 2, 3, ...) goes: the R2 sequence (Mixwell Sec. 6.1),
// exactly as render() in the Python reference. Computed in double precision, because in
// 32-bit floats s * 0.7548... loses its fractional digits once s gets large.
void r2Jitter(uint32_t s, float out[2]) {
    out[0] = static_cast<float>(std::fmod(0.5 + s * 0.7548776662466927, 1.0));
    out[1] = static_cast<float>(std::fmod(0.5 + s * 0.5698402909980532, 1.0));
}

VkSemaphore createSemaphore(VkDevice dev) {
    VkSemaphoreCreateInfo info{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    VkSemaphore s;
    check(vkCreateSemaphore(dev, &info, nullptr, &s), "create semaphore");
    return s;
}

// Records a pipeline barrier for one image: earlier work (srcStage, srcAccess) must finish
// before later work (dstStage, dstAccess) starts, and the image changes layout in between.
void transitionImage(VkCommandBuffer cmd, VkImage image, VkImageLayout from, VkImageLayout to,
                     VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
                     VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess) {
    VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    barrier.srcStageMask = srcStage;
    barrier.srcAccessMask = srcAccess;
    barrier.dstStageMask = dstStage;
    barrier.dstAccessMask = dstAccess;
    barrier.oldLayout = from;
    barrier.newLayout = to;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;   // not moving between queues
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};   // the whole image
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &dep);
}

}  // namespace

Renderer createRenderer(const VkContext& ctx, const Scene& scene, VkExtent2D renderSize) {
    VkDevice dev = ctx.device.device;
    Renderer r;
    for (FrameData& f : r.frames) {
        VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        poolInfo.queueFamilyIndex = ctx.queueFamily;
        check(vkCreateCommandPool(dev, &poolInfo, nullptr, &f.pool), "create command pool");

        VkCommandBufferAllocateInfo allocInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        allocInfo.commandPool = f.pool;
        allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocInfo.commandBufferCount = 1;
        check(vkAllocateCommandBuffers(dev, &allocInfo, &f.cmd), "allocate command buffer");

        VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        fenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT;   // starts "finished", so frame 0 doesn't wait forever
        check(vkCreateFence(dev, &fenceInfo, nullptr, &f.done), "create fence");

        f.imageAcquired = createSemaphore(dev);
    }

    // accum: 32-bit floats, so summing thousands of samples stays exact; STORAGE: shaders
    // read and write it; TRANSFER_SRC: copied to a buffer when saving.
    // display: 8 bits per channel; written by resolve, copied (TRANSFER_SRC) to the screen.
    r.renderSize = renderSize;
    r.accum = createImage(ctx, r.renderSize, VK_FORMAT_R32G32B32A32_SFLOAT,
                          VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    r.display = createImage(ctx, r.renderSize, VK_FORMAT_R8G8B8A8_UNORM,
                            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);

    // The event list lives in a storage buffer with room for kMaxEvents, written by the CPU.
    // CPU writes made before a submit are visible to the GPU work in that submit, so no
    // barrier is needed.
    r.events = createMappedBuffer(ctx, VkDeviceSize(kMaxEvents) * sizeof(GpuEvent), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    setEvents(ctx, r, scene.events, 0);
    std::copy(std::begin(scene.baseColor), std::end(scene.baseColor), r.baseColor);
    r.diffusivity = scene.diffusivity;

    // Show the canvas's full height (y from 0 to 1), centered; the width follows the
    // image's aspect ratio, so the sides show the (infinite) paper beyond the [0,1] square.
    float halfWidth = 0.5f * static_cast<float>(r.renderSize.width) / static_cast<float>(r.renderSize.height);
    float view[4] = {0.5f - halfWidth, 0.0f, 0.5f + halfWidth, 1.0f};
    std::copy(std::begin(view), std::end(view), r.view);

    r.walk = createComputePass(ctx, kWalkSpirv, {storageImage(r.accum.view), storageBuffer(r.events.buffer)},
                               sizeof(WalkPush));
    r.resolve = createComputePass(ctx, kResolveSpirv, {storageImage(r.accum.view), storageImage(r.display.view)}, 0);
    r.timer = createGpuTimer(ctx, {"walk", "resolve", "copy to screen", "UI overlay"}, kFramesInFlight);
    return r;
}

void setEvents(const VkContext& ctx, Renderer& r, const std::vector<GpuEvent>& events, size_t firstChanged) {
    if (events.size() > kMaxEvents) throw std::runtime_error("setEvents: more than kMaxEvents events");
    // Frames still on the GPU may read up to the largest count a slot was submitted with.
    // Writing below that would change data under their feet, so then wait for the GPU first.
    // (Only shortening the list, as undo and clear do, writes nothing and needn't wait.)
    uint32_t inUse = *std::max_element(std::begin(r.slotEventCount), std::end(r.slotEventCount));
    if (firstChanged < events.size() && firstChanged < inUse) {
        check(vkDeviceWaitIdle(ctx.device.device), "wait for GPU before changing events");
        std::fill(std::begin(r.slotEventCount), std::end(r.slotEventCount), 0u);   // nothing in flight now
    }
    if (firstChanged < events.size())
        writeBuffer(ctx, r.events, events.data() + firstChanged, (events.size() - firstChanged) * sizeof(GpuEvent),
                    firstChanged * sizeof(GpuEvent));
    r.eventCount = static_cast<uint32_t>(events.size());
    r.sampleCount = 0;   // the picture changed: start a new average
}

void setDiffusivity(Renderer& r, float diffusivity) {
    if (diffusivity == r.diffusivity) return;
    r.diffusivity = diffusivity;
    r.sampleCount = 0;   // the picture changed: start a new average
}

void setView(Renderer& r, const float view[4]) {
    if (std::equal(view, view + 4, r.view)) return;
    std::copy(view, view + 4, r.view);
    r.sampleCount = 0;   // different pixels now: start a new average
}

void saveImage(const VkContext& ctx, const Renderer& r, const std::string& path) {
    if (r.sampleCount == 0) throw std::runtime_error("saveImage: no sample has been rendered yet");
    VkDevice dev = ctx.device.device;
    uint32_t width = r.renderSize.width, height = r.renderSize.height;
    size_t pixels = size_t(width) * height;
    VkDeviceSize bytes = pixels * 4 * sizeof(float);   // RGBA, one 32-bit float per channel
    GpuBuffer readback = createMappedBuffer(ctx, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, CpuAccess::Read);

    // A one-off command buffer, from its own small pool.
    VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    poolInfo.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;   // short-lived command buffers
    poolInfo.queueFamilyIndex = ctx.queueFamily;
    VkCommandPool pool;
    check(vkCreateCommandPool(dev, &poolInfo, nullptr, &pool), "create command pool");
    VkCommandBufferAllocateInfo allocInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    allocInfo.commandPool = pool;
    allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocInfo.commandBufferCount = 1;
    VkCommandBuffer cmd;
    check(vkAllocateCommandBuffers(dev, &allocInfo, &cmd), "allocate command buffer");
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check(vkBeginCommandBuffer(cmd, &begin), "begin command buffer");

    // 1. The walk's last writes to the accumulation image must be visible to the copy. The
    //    image stays in GENERAL (a copy may read from it), so no layout change is needed.
    transitionImage(cmd, r.accum.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);

    // 2. Copy the image into the buffer, rows one after another.
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {width, height, 1};
    vkCmdCopyImageToBuffer(cmd, r.accum.image, VK_IMAGE_LAYOUT_GENERAL, readback.buffer, 1, &region);

    // 3. The copy's writes must be visible to the CPU ("host") before it reads them.
    VkBufferMemoryBarrier2 toHost{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
    toHost.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    toHost.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    toHost.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
    toHost.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
    toHost.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toHost.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toHost.buffer = readback.buffer;
    toHost.size = VK_WHOLE_SIZE;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.bufferMemoryBarrierCount = 1;
    dep.pBufferMemoryBarriers = &toHost;
    vkCmdPipelineBarrier2(cmd, &dep);
    check(vkEndCommandBuffer(cmd), "end command buffer");

    // 4. Submit and wait until the GPU is done.
    VkCommandBufferSubmitInfo cmdInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    cmdInfo.commandBuffer = cmd;
    VkSubmitInfo2 submit{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    submit.commandBufferInfoCount = 1;
    submit.pCommandBufferInfos = &cmdInfo;
    check(vkQueueSubmit2(ctx.queue, 1, &submit, VK_NULL_HANDLE), "submit readback");
    check(vkQueueWaitIdle(ctx.queue), "wait for readback");

    // 5. Average = sum / count (alpha holds the count), then write it as float32 RGB.
    const float* sum = static_cast<const float*>(readBuffer(ctx, readback));
    std::vector<float> average(pixels * 3);
    for (size_t i = 0; i < pixels; ++i)
        for (size_t c = 0; c < 3; ++c) average[i * 3 + c] = sum[i * 4 + c] / sum[i * 4 + 3];
    writeNpy(path, average.data(), "<f4", sizeof(float), {height, width, 3});

    vkDestroyCommandPool(dev, pool, nullptr);
    destroyBuffer(ctx, readback);
}

void destroyRenderer(const VkContext& ctx, Renderer& r) {
    VkDevice dev = ctx.device.device;
    destroyGpuTimer(ctx, r.timer);
    destroyComputePass(ctx, r.resolve);
    destroyComputePass(ctx, r.walk);
    destroyBuffer(ctx, r.events);
    destroyImage(ctx, r.display);
    destroyImage(ctx, r.accum);
    for (FrameData& f : r.frames) {
        vkDestroySemaphore(dev, f.imageAcquired, nullptr);
        vkDestroyFence(dev, f.done, nullptr);
        vkDestroyCommandPool(dev, f.pool, nullptr);   // also frees its command buffer
    }
    for (VkSemaphore s : r.renderDone) vkDestroySemaphore(dev, s, nullptr);
}

bool drawFrame(const VkContext& ctx, Swapchain& sc, Renderer& r, ImDrawData* ui) {
    VkDevice dev = ctx.device.device;
    uint32_t slot = static_cast<uint32_t>(r.frameNumber % kFramesInFlight);
    FrameData& f = r.frames[slot];

    // 1. Wait until the GPU finished the last frame that used this slot, so its
    //    command buffer and semaphore are free to reuse, and its timestamps are ready.
    check(vkWaitForFences(dev, 1, &f.done, VK_TRUE, UINT64_MAX), "wait for frame fence");
    timerCollect(r.timer, ctx, slot);

    // 2. Ask which swapchain image to draw into. It may still be on screen right now;
    //    the GPU signals f.imageAcquired once it is really free.
    uint32_t imageIndex = 0;
    VkResult acquired = vkAcquireNextImageKHR(dev, sc.vkb.swapchain, UINT64_MAX,
                                              f.imageAcquired, VK_NULL_HANDLE, &imageIndex);
    if (acquired == VK_ERROR_OUT_OF_DATE_KHR) return false;   // window resized: rebuild first
    if (acquired != VK_SUBOPTIMAL_KHR) check(acquired, "acquire swapchain image");
    check(vkResetFences(dev, 1, &f.done), "reset fence");     // only now we know we will submit

    // A resize can give the swapchain more images; each needs its own renderDone semaphore.
    while (r.renderDone.size() < sc.images.size()) r.renderDone.push_back(createSemaphore(dev));
    VkImage image = sc.images[imageIndex];

    // 3. Record this frame's commands.
    check(vkResetCommandPool(dev, f.pool, 0), "reset command pool");
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;   // recorded fresh every frame
    check(vkBeginCommandBuffer(f.cmd, &begin), "begin command buffer");
    timerFrameStart(r.timer, f.cmd, slot);

    // Add a sample this frame, unless the average already has maxSamples (0 = no limit).
    uint32_t groupsX = (r.renderSize.width + 7) / 8, groupsY = (r.renderSize.height + 7) / 8;
    bool addSample = r.maxSamples == 0 || r.sampleCount < r.maxSamples;
    r.slotEventCount[slot] = addSample ? r.eventCount : 0;   // this frame reads events [0, count)
    if (addSample) {
        // 3a. Accumulation image: this frame's walk adds to what the previous frame's walk
        //     wrote (and the previous resolve read), so that work must finish first. It was
        //     compute work, so this barrier doesn't make the walk wait for the swapchain
        //     image. For the first sample after a reset, the old contents don't matter.
        uint32_t sampleIndex = r.sampleCount + 1;
        transitionImage(f.cmd, r.accum.image, sampleIndex == 1 ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_GENERAL,
                        VK_IMAGE_LAYOUT_GENERAL,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

        // 3b. Walk: one new sample per pixel, added to the sum. Each workgroup covers 8 x 8
        //     pixels (local_size in the shader), so round the counts up to cover the edges.
        vkCmdBindPipeline(f.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, r.walk.pipeline);
        vkCmdBindDescriptorSets(f.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, r.walk.layout, 0, 1, &r.walk.set, 0, nullptr);
        WalkPush push{};
        std::copy(std::begin(r.view), std::end(r.view), push.view);
        std::copy(std::begin(r.baseColor), std::end(r.baseColor), push.baseColor);
        r2Jitter(sampleIndex, push.jitter);
        push.eventCount = r.eventCount;
        push.sampleIndex = sampleIndex;
        push.diffusivity = r.diffusivity;
        push.strokeCutoff = r.strokeCutoff;
        push.noiseMode = r.noiseMode;
        vkCmdPushConstants(f.cmd, r.walk.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
        vkCmdDispatch(f.cmd, groupsX, groupsY, 1);
        r.sampleCount = sampleIndex;
    }
    timerPassEnd(r.timer, f.cmd, slot, kPassWalk);   // about 0 ms on frames without a new sample

    // 3c. Resolve: average = sum / count, into the display image. The walk's writes must
    //     finish before resolve reads them. The display image's old contents don't matter,
    //     but last frame's copy must have finished reading it.
    transitionImage(f.cmd, r.accum.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
    transitionImage(f.cmd, r.display.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_NONE,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    vkCmdBindPipeline(f.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, r.resolve.pipeline);
    vkCmdBindDescriptorSets(f.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, r.resolve.layout, 0, 1, &r.resolve.set, 0, nullptr);
    vkCmdDispatch(f.cmd, groupsX, groupsY, 1);
    timerPassEnd(r.timer, f.cmd, slot, kPassResolve);

    // 3d. Resolve's writes must finish before the copy reads the display image.
    transitionImage(f.cmd, r.display.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);

    // 3e. Swapchain image: old contents don't matter; make it ready to be written.
    transitionImage(f.cmd, image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_NONE,
                    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);

    // 3f. Copy display -> swapchain image. A blit can also scale (1920x1080 -> window size,
    //     smoothed with linear filtering) and convert RGBA to the swapchain's BGRA order.
    VkImageBlit region{};
    region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.srcOffsets[1] = {static_cast<int32_t>(r.renderSize.width), static_cast<int32_t>(r.renderSize.height), 1};
    region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.dstOffsets[1] = {static_cast<int32_t>(sc.vkb.extent.width), static_cast<int32_t>(sc.vkb.extent.height), 1};
    vkCmdBlitImage(f.cmd, r.display.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, image,
                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region, VK_FILTER_LINEAR);
    timerPassEnd(r.timer, f.cmd, slot, kPassCopyToScreen);

    // 3g. UI overlay. The copy must finish before we draw on top of it; the image becomes
    //     a color attachment (a target that triangles are drawn into).
    transitionImage(f.cmd, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
    VkRenderingAttachmentInfo colorAttachment{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    colorAttachment.imageView = sc.views[imageIndex];
    colorAttachment.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    colorAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;      // keep the copied picture underneath
    colorAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;   // keep the result
    VkRenderingInfo rendering{VK_STRUCTURE_TYPE_RENDERING_INFO};
    rendering.renderArea = {{0, 0}, sc.vkb.extent};
    rendering.layerCount = 1;
    rendering.colorAttachmentCount = 1;
    rendering.pColorAttachments = &colorAttachment;
    vkCmdBeginRendering(f.cmd, &rendering);   // dynamic rendering: no render pass objects needed
    ImGui_ImplVulkan_RenderDrawData(ui, f.cmd);
    vkCmdEndRendering(f.cmd);
    timerPassEnd(r.timer, f.cmd, slot, kPassUi);

    // 3h. Finish drawing, then make the swapchain image ready to be shown.
    transitionImage(f.cmd, image, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE);
    check(vkEndCommandBuffer(f.cmd), "end command buffer");

    // 4. Submit. Transfer work waits for imageAcquired (the barrier in 3e starts at that
    //    same stage, so they chain; so does 3c's, so the cheap resolve may wait, the walk not). When all work is done: signal renderDone for the
    //    present step, and the fence for the CPU.
    VkSemaphoreSubmitInfo waitInfo{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    waitInfo.semaphore = f.imageAcquired;
    waitInfo.stageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    VkSemaphoreSubmitInfo signalInfo{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    signalInfo.semaphore = r.renderDone[imageIndex];
    signalInfo.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    VkCommandBufferSubmitInfo cmdInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    cmdInfo.commandBuffer = f.cmd;
    VkSubmitInfo2 submit{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    submit.waitSemaphoreInfoCount = 1;
    submit.pWaitSemaphoreInfos = &waitInfo;
    submit.commandBufferInfoCount = 1;
    submit.pCommandBufferInfos = &cmdInfo;
    submit.signalSemaphoreInfoCount = 1;
    submit.pSignalSemaphoreInfos = &signalInfo;
    check(vkQueueSubmit2(ctx.queue, 1, &submit, f.done), "submit");

    // 5. Present: show the image once renderDone is signaled.
    VkPresentInfoKHR present{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    present.waitSemaphoreCount = 1;
    present.pWaitSemaphores = &r.renderDone[imageIndex];
    present.swapchainCount = 1;
    present.pSwapchains = &sc.vkb.swapchain;
    present.pImageIndices = &imageIndex;
    VkResult presented = vkQueuePresentKHR(ctx.queue, &present);
    ++r.frameNumber;
    if (presented == VK_ERROR_OUT_OF_DATE_KHR || presented == VK_SUBOPTIMAL_KHR) return false;
    check(presented, "present");
    return true;
}
