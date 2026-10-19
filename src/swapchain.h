// The swapchain: a few images that take turns being shown in the window.
#pragma once
#include "vk_context.h"

#include <vector>

struct Swapchain {
    vkb::Swapchain vkb;            // handle, image format and size
    std::vector<VkImage> images;   // we draw into one while another is on screen
};

// Create a swapchain for a width x height window. After a resize, pass the old one:
// the driver can reuse its resources, and we destroy the old one afterwards.
Swapchain createSwapchain(const VkContext& ctx, uint32_t width, uint32_t height,
                          const Swapchain* old = nullptr);
void destroySwapchain(Swapchain& sc);
