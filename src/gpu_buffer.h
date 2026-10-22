// A buffer (plain memory a shader can index like an array) that the CPU can also access
// directly ("mapped"). Used for the event list and for reading GPU images back.
#pragma once
#include "vk_context.h"

struct GpuBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation memory = VK_NULL_HANDLE;   // the memory behind it (managed by VMA)
    void* mapped = nullptr;                  // CPU address of that memory
    VkDeviceSize size = 0;
};

// Write: the CPU fills it for the GPU (e.g. events). Read: the GPU fills it and the CPU
// reads it back (e.g. a saved image). VMA picks a suitable memory type for each.
enum class CpuAccess { Write, Read };

// usage: what the GPU does with it, e.g. STORAGE_BUFFER (shaders) or TRANSFER_DST (copy into it).
GpuBuffer createMappedBuffer(const VkContext& ctx, VkDeviceSize size, VkBufferUsageFlags usage,
                             CpuAccess access = CpuAccess::Write);
void destroyBuffer(const VkContext& ctx, GpuBuffer& buf);

// Copies bytes into the buffer, starting `offset` bytes in. GPU work submitted afterwards
// sees them; the GPU must not be reading those bytes while we write.
void writeBuffer(const VkContext& ctx, GpuBuffer& buf, const void* data, VkDeviceSize bytes,
                 VkDeviceSize offset = 0);

// Returns the buffer's contents for reading, after the GPU work that wrote them has
// finished (and was followed by a barrier to HOST_READ).
const void* readBuffer(const VkContext& ctx, GpuBuffer& buf);
