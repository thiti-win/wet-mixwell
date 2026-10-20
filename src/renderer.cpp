#include "renderer.h"

#include "npy.h"

#include <imgui_impl_vulkan.h>

#include <algorithm>
#include <iterator>

namespace {

// The compiled walk shader, embedded by CMake (glslc output: a list of 32-bit numbers).
const uint32_t kWalkSpirv[] = {
#include "walk.comp.inc"
};

// Must match the push_constant block in walk.comp.
struct WalkPush {
    float view[4];
    float baseColor[4];
    uint32_t eventCount;
};
static_assert(sizeof(WalkPush) == 36, "must match the push_constant block in walk.comp");

// The passes we time, in the order they run (same order as the names given to the timer).
enum Pass : uint32_t { kPassWalk, kPassCopyToScreen, kPassUi };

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

    // STORAGE: the compute shader writes it. TRANSFER_SRC: we copy it to the swapchain
    // image, and to a buffer when saving it.
    r.renderSize = renderSize;
    r.display = createImage(ctx, r.renderSize, VK_FORMAT_R8G8B8A8_UNORM,
                            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);

    // The event list goes into a storage buffer once, before any frame runs. CPU writes
    // made before a submit are visible to the GPU work in that submit, so no barrier is
    // needed. (A buffer can't be empty, so we keep room for at least one event.)
    r.eventCount = static_cast<uint32_t>(scene.events.size());
    VkDeviceSize eventBytes = sizeof(GpuEvent) * scene.events.size();
    r.events = createMappedBuffer(ctx, std::max<VkDeviceSize>(eventBytes, sizeof(GpuEvent)),
                                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    if (eventBytes > 0) writeBuffer(ctx, r.events, scene.events.data(), eventBytes);
    std::copy(std::begin(scene.baseColor), std::end(scene.baseColor), r.baseColor);

    // Show the canvas's full height (y from 0 to 1), centered; the width follows the
    // image's aspect ratio, so the sides show the (infinite) paper beyond the [0,1] square.
    float halfWidth = 0.5f * static_cast<float>(r.renderSize.width) / static_cast<float>(r.renderSize.height);
    float view[4] = {0.5f - halfWidth, 0.0f, 0.5f + halfWidth, 1.0f};
    std::copy(std::begin(view), std::end(view), r.view);

    r.walk = createComputePass(ctx, kWalkSpirv, {storageImage(r.display.view), storageBuffer(r.events.buffer)},
                               sizeof(WalkPush));
    r.timer = createGpuTimer(ctx, {"walk", "copy to screen", "UI overlay"}, kFramesInFlight);
    return r;
}

void saveDisplayImage(const VkContext& ctx, const Renderer& r, const std::string& path) {
    if (r.frameNumber == 0) throw std::runtime_error("saveDisplayImage: no frame has been drawn yet");
    VkDevice dev = ctx.device.device;
    uint32_t width = r.renderSize.width, height = r.renderSize.height;
    VkDeviceSize bytes = VkDeviceSize(width) * height * 4;   // RGBA, one byte per channel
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

    // 1. Copy the image into the buffer, rows one after another. After a frame the display
    //    image is already in TRANSFER_SRC layout (step 3c), and that barrier already made
    //    the shader's writes visible to copies, so no barrier is needed before this one.
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {width, height, 1};
    vkCmdCopyImageToBuffer(cmd, r.display.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback.buffer, 1, &region);

    // 2. The copy's writes must be visible to the CPU ("host") before it reads them.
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

    // 3. Submit, wait until the GPU is done, then write the bytes to the file.
    VkCommandBufferSubmitInfo cmdInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    cmdInfo.commandBuffer = cmd;
    VkSubmitInfo2 submit{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    submit.commandBufferInfoCount = 1;
    submit.pCommandBufferInfos = &cmdInfo;
    check(vkQueueSubmit2(ctx.queue, 1, &submit, VK_NULL_HANDLE), "submit readback");
    check(vkQueueWaitIdle(ctx.queue), "wait for readback");
    writeNpy(path, readBuffer(ctx, readback), "|u1", 1, {height, width, 4});

    vkDestroyCommandPool(dev, pool, nullptr);
    destroyBuffer(ctx, readback);
}

void destroyRenderer(const VkContext& ctx, Renderer& r) {
    VkDevice dev = ctx.device.device;
    destroyGpuTimer(ctx, r.timer);
    destroyComputePass(ctx, r.walk);
    destroyBuffer(ctx, r.events);
    destroyImage(ctx, r.display);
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

    // 3a. Display image: make it ready for the shader to write. Old contents don't matter
    //     (UNDEFINED), but last frame's copy must have finished reading it first.
    transitionImage(f.cmd, r.display.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_NONE,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

    // 3b. Run the walk shader once per pixel. Each workgroup covers 8 x 8 pixels
    //     (local_size in the shader), so round the counts up to cover the edges.
    vkCmdBindPipeline(f.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, r.walk.pipeline);
    vkCmdBindDescriptorSets(f.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, r.walk.layout, 0, 1, &r.walk.set, 0, nullptr);
    WalkPush push{};
    std::copy(std::begin(r.view), std::end(r.view), push.view);
    std::copy(std::begin(r.baseColor), std::end(r.baseColor), push.baseColor);
    push.eventCount = r.eventCount;
    vkCmdPushConstants(f.cmd, r.walk.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
    vkCmdDispatch(f.cmd, (r.renderSize.width + 7) / 8, (r.renderSize.height + 7) / 8, 1);
    timerPassEnd(r.timer, f.cmd, slot, kPassWalk);

    // 3c. The shader's writes must finish before the copy reads the display image.
    transitionImage(f.cmd, r.display.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);

    // 3d. Swapchain image: old contents don't matter; make it ready to be written.
    transitionImage(f.cmd, image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_NONE,
                    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);

    // 3e. Copy display -> swapchain image. A blit can also scale (1920x1080 -> window size,
    //     smoothed with linear filtering) and convert RGBA to the swapchain's BGRA order.
    VkImageBlit region{};
    region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.srcOffsets[1] = {static_cast<int32_t>(r.renderSize.width), static_cast<int32_t>(r.renderSize.height), 1};
    region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.dstOffsets[1] = {static_cast<int32_t>(sc.vkb.extent.width), static_cast<int32_t>(sc.vkb.extent.height), 1};
    vkCmdBlitImage(f.cmd, r.display.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, image,
                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region, VK_FILTER_LINEAR);
    timerPassEnd(r.timer, f.cmd, slot, kPassCopyToScreen);

    // 3f. UI overlay. The copy must finish before we draw on top of it; the image becomes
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

    // 3g. Finish drawing, then make the swapchain image ready to be shown.
    transitionImage(f.cmd, image, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE);
    check(vkEndCommandBuffer(f.cmd), "end command buffer");

    // 4. Submit. Transfer work waits for imageAcquired (the barrier in 3d starts at that
    //    same stage, so they chain). When all work is done: signal renderDone for the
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
