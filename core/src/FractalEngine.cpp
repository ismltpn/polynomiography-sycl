#include "FractalEngine.hpp"
#include "Render.hpp"
#include <expected>
#include <print>
#include <sycl/sycl.hpp>
#include "ComputeBuffer.hpp"
#include "DefaultComputeBuffer.hpp"
#include "math/Derivable.hpp"
namespace PolynomiographyCore {

FractalEngine::FractalEngine(int w, int h, sycl::queue gpu_queue) : w(w), h(h), q(gpu_queue) {
  if (w <= 0 || h <= 0) { throw std::invalid_argument("Invalid image dimensions"); }
}

std::expected<FractalEngine, std::string> FractalEngine::create(int w, int h) {
  try {
    auto q = make_gpu_queue();
    return FractalEngine(w, h, q);
  } catch (const sycl::exception& e) {
    return std::unexpected(std::format("SYCL GPU Initialization Failed: {}", e.what()));
  }
}

FractalEngine::FractalEngine(FractalEngine&& other) noexcept : w(other.w), h(other.h), q(other.q) {
  re_min = other.re_min;
  re_max = other.re_max;
  im_min = other.im_min;
  im_max = other.im_max;
  newton_delta = other.newton_delta;
  buffer = other.buffer;
  buffer_storage.swap(other.buffer_storage);
  other.buffer = nullptr;
}
FractalEngine& FractalEngine::operator=(FractalEngine&& other) noexcept {
  if (this != &other) {
    buffer_storage.reset();
    w = other.w;
    h = other.h;
    q = other.q;
    re_min = other.re_min;
    re_max = other.re_max;
    im_min = other.im_min;
    im_max = other.im_max;
    newton_delta = other.newton_delta;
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

void FractalEngine::set_buffer(ComputeBuffer* external_buffer) {
  if (external_buffer == buffer) return;
  buffer_storage.reset();
  buffer = external_buffer;
}

void FractalEngine::resize(int w, int h) {
  if (w <= 0 || h <= 0) { throw std::invalid_argument("Invalid image dimensions"); }
  auto storage = std::make_unique<DefaultComputeBuffer>(q, BufferDimensions(w, h));
  buffer_storage = std::move(storage);
  buffer = buffer_storage.get();
  this->w = w;
  this->h = h;
}

const ComputeBuffer* FractalEngine::read_buffer() { return buffer; }

}  // namespace PolynomiographyCore
