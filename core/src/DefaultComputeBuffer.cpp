#include "DefaultComputeBuffer.hpp"
#include <sycl/sycl.hpp>
#include "ComputeBuffer.hpp"

namespace PolynomiographyCore {

DefaultComputeBuffer::DefaultComputeBuffer(sycl::queue& q, BufferDimensions dims) : m_dims(dims), m_queue(q) {
  m_ptr = sycl::malloc_shared(m_dims.total_bytes(), m_queue);
}

DefaultComputeBuffer::~DefaultComputeBuffer() {
  if (m_ptr) sycl::free(m_ptr, m_queue);
}

void* DefaultComputeBuffer::get_ptr() { return m_ptr; }
const void* DefaultComputeBuffer::read_ptr() const { return m_ptr; }
const BufferDimensions& DefaultComputeBuffer::get_dims() const { return m_dims; }

}  // namespace PolynomiographyCore
