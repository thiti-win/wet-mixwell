#include "renderer.h"

#include <cmath>

namespace {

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

Renderer createRenderer(const VkContext& ctx) {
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
    return r;
}

void destroyRenderer(const VkContext& ctx, Renderer& r) {
    VkDevice dev = ctx.device.device;
    for (FrameData& f : r.frames) {
        vkDestroySemaphore(dev, f.imageAcquired, nullptr);
        vkDestroyFence(dev, f.done, nullptr);
        vkDestroyCommandPool(dev, f.pool, nullptr);   // also frees its command buffer
    }
    for (VkSemaphore s : r.renderDone) vkDestroySemaphore(dev, s, nullptr);
}

bool drawFrame(const VkContext& ctx, Swapchain& sc, Renderer& r, float timeSeconds) {
    VkDevice dev = ctx.device.device;
    FrameData& f = r.frames[r.frameNumber % kFramesInFlight];

    // 1. Wait until the GPU finished the last frame that used this slot, so its
    //    command buffer and semaphore are free to reuse.
    check(vkWaitForFences(dev, 1, &f.done, VK_TRUE, UINT64_MAX), "wait for frame fence");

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

    // 3a. Old contents don't matter (UNDEFINED); make the image ready to be written.
    transitionImage(f.cmd, image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_NONE,
                    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);

    // 3b. Fill it with one color that pulses over time (replaced by the compute shader in B3).
    float pulse = 0.5f + 0.5f * std::sin(timeSeconds);
    VkClearColorValue color = {{0.2f + 0.6f * pulse, 0.3f, 0.6f, 1.0f}};
    VkImageSubresourceRange whole{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdClearColorImage(f.cmd, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &color, 1, &whole);

    // 3c. Finish the clear, then make the image ready to be shown.
    transitionImage(f.cmd, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE);
    check(vkEndCommandBuffer(f.cmd), "end command buffer");

    // 4. Submit. Transfer work waits for imageAcquired (the barrier in 3a starts at that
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
