// A buffer (plain memory a shader can index like an array) that the CPU can also write
// directly. Used for the event list.
#pragma once
#include "vk_context.h"

struct GpuBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation memory = VK_NULL_HANDLE;   // the memory behind it (managed by VMA)
    void* mapped = nullptr;                  // CPU address of that memory
    VkDeviceSize size = 0;
};

// usage: what the buffer is for, e.g. STORAGE_BUFFER (shaders read/write it).
GpuBuffer createMappedBuffer(const VkContext& ctx, VkDeviceSize size, VkBufferUsageFlags usage);
void destroyBuffer(const VkContext& ctx, GpuBuffer& buf);

// Copies bytes into the buffer. GPU work submitted afterwards sees them; the GPU must
// not be using the buffer while we write.
void writeBuffer(const VkContext& ctx, GpuBuffer& buf, const void* data, VkDeviceSize bytes);
