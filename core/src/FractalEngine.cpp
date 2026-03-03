#include "FractalEngine.hpp"
#include <expected>
#include <print>
#include <sycl/sycl.hpp>
#include "ComputeBuffer.hpp"
#include "DefaultComputeBuffer.hpp"
#include "Derivable.hpp"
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
  other.buffer = nullptr;
}
FractalEngine& FractalEngine::operator=(FractalEngine&& other) noexcept {
  if (this != &other) {
    w = other.w;
    h = other.h;
    q = other.q;
    buffer = other.buffer;
    buffer_storage.swap(other.buffer_storage);
    other.buffer = nullptr;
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

}  // namespace PolynomiographyCore
