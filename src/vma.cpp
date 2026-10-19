// VMA is a single-header library: exactly one .cpp file must compile its implementation.
// Its code triggers harmless warnings at our /W4 level, so warnings are off for it only.
#pragma warning(push, 0)
#define VMA_IMPLEMENTATION
#include <vk_mem_alloc.h>
#pragma warning(pop)
