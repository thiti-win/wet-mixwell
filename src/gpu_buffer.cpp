#include "gpu_buffer.h"

#include <cstring>

GpuBuffer createMappedBuffer(const VkContext& ctx, VkDeviceSize size, VkBufferUsageFlags usage,
                             CpuAccess access) {
    GpuBuffer buf;
    buf.size = size;

    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = size;
    info.usage = usage;
    VmaAllocationCreateInfo allocInfo{};
    allocInfo.usage = VMA_MEMORY_USAGE_AUTO;
    // Keep it mapped. For CPU writes front to back (memcpy), VMA picks memory the GPU reads
    // well; for CPU reads, memory the CPU can read fast (cached).
    allocInfo.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT |
                      (access == CpuAccess::Write ? VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT
                                                  : VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT);
    VmaAllocationInfo result{};
    check(vmaCreateBuffer(ctx.allocator, &info, &allocInfo, &buf.buffer, &buf.memory, &result), "create buffer");
    buf.mapped = result.pMappedData;
    return buf;
}

void destroyBuffer(const VkContext& ctx, GpuBuffer& buf) {
    vmaDestroyBuffer(ctx.allocator, buf.buffer, buf.memory);
}

void writeBuffer(const VkContext& ctx, GpuBuffer& buf, const void* data, VkDeviceSize bytes,
                 VkDeviceSize offset) {
    if (offset + bytes > buf.size) throw std::runtime_error("writeBuffer: data doesn't fit in the buffer");
    std::memcpy(static_cast<char*>(buf.mapped) + offset, data, static_cast<size_t>(bytes));
    // Some memory types need an explicit "flush" before the GPU sees CPU writes;
    // VMA does nothing here if this memory doesn't.
    check(vmaFlushAllocation(ctx.allocator, buf.memory, offset, bytes), "flush buffer");
}

const void* readBuffer(const VkContext& ctx, GpuBuffer& buf) {
    // The mirror of the flush above: some memory types need an "invalidate" before the
    // CPU sees GPU writes (VMA does nothing if not needed).
    check(vmaInvalidateAllocation(ctx.allocator, buf.memory, 0, VK_WHOLE_SIZE), "invalidate buffer");
    return buf.mapped;
}
