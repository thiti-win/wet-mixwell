// The swapchain: a few images that take turns being shown in the window.
#pragma once
#include "vk_context.h"

#include <vector>

// UNORM: the color numbers we write are shown as they are, with no extra gamma step.
// The Python reference saves its PNGs the same way, so the two compare 1:1.
constexpr VkFormat kSwapchainFormat = VK_FORMAT_B8G8R8A8_UNORM;

struct Swapchain {
    vkb::Swapchain vkb;               // handle, image format, size and present mode
    std::vector<VkImage> images;      // we draw into one while another is on screen
    std::vector<VkImageView> views;   // one view per image, needed to render the UI into it
};

// Create a swapchain for a width x height window. vsync on: FIFO (wait for the screen's
// refresh). Off: IMMEDIATE (show frames as soon as they are ready; needed for timing runs).
// After a resize, pass the old one: the driver can reuse its resources, and we destroy
// the old one afterwards.
Swapchain createSwapchain(const VkContext& ctx, uint32_t width, uint32_t height, bool vsync,
                          const Swapchain* old = nullptr);
void destroySwapchain(Swapchain& sc);
