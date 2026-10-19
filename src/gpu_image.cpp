#include "gpu_image.h"

GpuImage createImage(const VkContext& ctx, VkExtent2D extent, VkFormat format, VkImageUsageFlags usage) {
    GpuImage img;
    img.format = format;
    img.extent = extent;

    VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    info.imageType = VK_IMAGE_TYPE_2D;
    info.format = format;
    info.extent = {extent.width, extent.height, 1};
    info.mipLevels = 1;                          // no smaller copies (mipmaps)
    info.arrayLayers = 1;
    info.samples = VK_SAMPLE_COUNT_1_BIT;        // no multisampling
    info.tiling = VK_IMAGE_TILING_OPTIMAL;       // GPU-friendly pixel order (the CPU can't read it directly)
    info.usage = usage;
    info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VmaAllocationCreateInfo allocInfo{};
    allocInfo.usage = VMA_MEMORY_USAGE_AUTO;     // VMA picks fast GPU-only (device-local) memory
    check(vmaCreateImage(ctx.allocator, &info, &allocInfo, &img.image, &img.memory, nullptr),
          "create image");

    VkImageViewCreateInfo viewInfo{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    viewInfo.image = img.image;
    viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = format;
    viewInfo.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};   // the whole image
    check(vkCreateImageView(ctx.device.device, &viewInfo, nullptr, &img.view), "create image view");
    return img;
}

void destroyImage(const VkContext& ctx, GpuImage& img) {
    vkDestroyImageView(ctx.device.device, img.view, nullptr);
    vmaDestroyImage(ctx.allocator, img.image, img.memory);
}
