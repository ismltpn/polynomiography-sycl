#include "FractalEngine.hpp"
#include <expected>
#include <print>
#include <sycl/sycl.hpp>
#include "ComputeBuffer.hpp"
#include "DefaultComputeBuffer.hpp"

namespace PolynomiographyCore {

FractalEngine::FractalEngine(int w, int h, sycl::queue gpu_queue) : w(w), h(h), q(gpu_queue) {}

std::expected<FractalEngine, std::string> FractalEngine::create(int w, int h) {
  try {
    sycl::queue q(sycl::gpu_selector_v);
    return FractalEngine(w, h, q);
  } catch (const sycl::exception& e) {
    return std::unexpected(std::format("SYCL GPU Initialization Failed: {}", e.what()));
  }
}

FractalEngine::FractalEngine(FractalEngine&& other) noexcept : w(other.w), h(other.h), q(other.q) {
  buffer = other.buffer;
  buffer_storage.swap(other.buffer_storage);
}
FractalEngine& FractalEngine::operator=(FractalEngine&& other) noexcept {
  if (this != &other) {
    w = other.w;
    h = other.h;
    q = other.q;
    buffer = other.buffer;
    buffer_storage.swap(other.buffer_storage);
  }
  return *this;
}
FractalEngine::~FractalEngine() noexcept {
  buffer_storage.reset();
  buffer = nullptr;
}

std::string FractalEngine::describe() {
  return std::format("Fractal Engine:\n\tw: {}\th: {}\n\tSelected GPU: {}", this->w, this->h,
                     this->q.get_device().get_info<sycl::info::device::name>());
}

const sycl::queue& FractalEngine::read_queue() const { return q; }

void FractalEngine::set_buffer() {
  this->buffer_storage = std::make_unique<DefaultComputeBuffer>(q, BufferDimensions(w, h));
  buffer = buffer_storage.get();
}

void FractalEngine::set_buffer(ComputeBuffer* buffer) {
  buffer_storage.reset();
  this->buffer = buffer;
}

const ComputeBuffer* FractalEngine::read_buffer() { return buffer; }

void FractalEngine::process_frame() {
  if (buffer == nullptr) { throw std::runtime_error("FractalEngine error: buffer not set!"); }

  auto ptr = static_cast<uint32_t*>(buffer->get_ptr());
  auto dims = buffer->get_dims();
  q.parallel_for(sycl::range<2>(dims.height, dims.width), [=](sycl::id<2> id) {
    size_t index = id[0] * dims.width + id[1];
    uint8_t a = 255;
    uint8_t r = id[1] % 255;
    uint8_t g = id[1] % 255;
    uint8_t b = id[1] % 255;
    ptr[index] = (a << 24) | (b << 16) | (g << 8) | r;
  });
  q.wait();
}

}  // namespace PolynomiographyCore
