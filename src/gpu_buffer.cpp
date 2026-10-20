#include "gpu_buffer.h"

#include <cstring>

GpuBuffer createMappedBuffer(const VkContext& ctx, VkDeviceSize size, VkBufferUsageFlags usage) {
    GpuBuffer buf;
    buf.size = size;

    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = size;
    info.usage = usage;
    VmaAllocationCreateInfo allocInfo{};
    allocInfo.usage = VMA_MEMORY_USAGE_AUTO;
    // The CPU writes it front to back (memcpy) and keeps it mapped: VMA picks memory
    // that the CPU can write and the GPU can read.
    allocInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    VmaAllocationInfo result{};
    check(vmaCreateBuffer(ctx.allocator, &info, &allocInfo, &buf.buffer, &buf.memory, &result), "create buffer");
    buf.mapped = result.pMappedData;
    return buf;
}

void destroyBuffer(const VkContext& ctx, GpuBuffer& buf) {
    vmaDestroyBuffer(ctx.allocator, buf.buffer, buf.memory);
}

void writeBuffer(const VkContext& ctx, GpuBuffer& buf, const void* data, VkDeviceSize bytes) {
    if (bytes > buf.size) throw std::runtime_error("writeBuffer: data larger than the buffer");
    std::memcpy(buf.mapped, data, static_cast<size_t>(bytes));
    // Some memory types need an explicit "flush" before the GPU sees CPU writes;
    // VMA does nothing here if this memory doesn't.
    check(vmaFlushAllocation(ctx.allocator, buf.memory, 0, bytes), "flush buffer");
}
