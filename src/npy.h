// Writes arrays as NumPy .npy files, so Python can load GPU results with numpy.load().
#pragma once
#include <string>
#include <vector>

// descr: NumPy's element type code, e.g. "|u1" (unsigned byte) or "<f4" (little-endian float32).
// elementBytes: size of one element (1 for "|u1", 4 for "<f4"). shape: e.g. {height, width, 4}.
void writeNpy(const std::string& path, const void* data, const std::string& descr, size_t elementBytes,
              const std::vector<size_t>& shape);
