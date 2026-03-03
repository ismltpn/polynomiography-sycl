#pragma once

#include <stddef.h>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace PolynomiographyCore {

struct BufferDimensions {
  size_t width;
  size_t height;

  size_t total_bytes() const {
    if (width == 0 || height == 0 || width > std::numeric_limits<size_t>::max() / sizeof(uint32_t) / height) {
      throw std::invalid_argument("Invalid buffer dimensions");
    }
    return width * height * sizeof(uint32_t);
  }
};

class ComputeBuffer {
 public:
  virtual void* get_ptr() = 0;
  virtual const void* read_ptr() const = 0;
  virtual const BufferDimensions& get_dims() const = 0;
  virtual ~ComputeBuffer() = default;
};

}  // namespace PolynomiographyCore
