#pragma once

#include <stddef.h>

namespace PolynomiographyCore {

struct BufferDimensions {
  size_t width;
  size_t height;

  size_t total_bytes() const { return width * height * sizeof(uint32_t); }
};

class ComputeBuffer {
 public:
  virtual void* get_ptr() = 0;
  virtual const void* read_ptr() const = 0;
  virtual const BufferDimensions& get_dims() const = 0;
  virtual ~ComputeBuffer() = default;
};

}  // namespace PolynomiographyCore
