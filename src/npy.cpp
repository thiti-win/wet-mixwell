#include "npy.h"

#include <cstdint>
#include <fstream>
#include <stdexcept>

// The .npy format (version 1.0): the bytes "\x93NUMPY", the version (1, 0), the length of
// a text header (2 bytes, little-endian), the header itself (a Python dict describing the
// array, padded with spaces and ending in '\n'), then the raw array data.
void writeNpy(const std::string& path, const void* data, const std::string& descr, size_t elementBytes,
              const std::vector<size_t>& shape) {
    std::string header = "{'descr': '" + descr + "', 'fortran_order': False, 'shape': (";
    size_t count = 1;
    for (size_t dim : shape) {
        header += std::to_string(dim) + ", ";
        count *= dim;
    }
    header += "), }";
    // Pad so that magic (6) + version (2) + length (2) + header is a multiple of 64 bytes.
    size_t total = 10 + header.size() + 1;   // +1 for the final '\n'
    header.append((64 - total % 64) % 64, ' ');
    header += '\n';

    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + path);
    out.write("\x93NUMPY\x01\x00", 8);
    uint16_t headerLength = static_cast<uint16_t>(header.size());   // x86 is little-endian, as .npy wants
    out.write(reinterpret_cast<const char*>(&headerLength), 2);
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    out.write(static_cast<const char*>(data), static_cast<std::streamsize>(count * elementBytes));
    if (!out) throw std::runtime_error("error while writing " + path);
}
