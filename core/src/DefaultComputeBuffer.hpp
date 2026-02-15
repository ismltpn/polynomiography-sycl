#pragma once

#include <sycl/sycl.hpp>
#include "ComputeBuffer.hpp"

namespace PolynomiographyCore {

class DefaultComputeBuffer : public ComputeBuffer {
 public:
  DefaultComputeBuffer(sycl::queue& q, BufferDimensions dims);

  ~DefaultComputeBuffer();

  void* get_ptr() override;
  const void* read_ptr() const override;
  const BufferDimensions& get_dims() const override;

 private:
  void* m_ptr;
  BufferDimensions m_dims;
  sycl::queue& m_queue;
};

}  // namespace PolynomiographyCore
