// A 2D image in GPU memory, plus the "view" that shaders use to access it.
#pragma once
#include "vk_context.h"

struct GpuImage {
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation memory = VK_NULL_HANDLE;   // the GPU memory behind it (managed by VMA)
    VkImageView view = VK_NULL_HANDLE;       // how shaders see the image
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkExtent2D extent{};
};

// usage: what the image will be used for, e.g. STORAGE (shader writes) | TRANSFER_SRC (copy from).
GpuImage createImage(const VkContext& ctx, VkExtent2D extent, VkFormat format, VkImageUsageFlags usage);
void destroyImage(const VkContext& ctx, GpuImage& img);
