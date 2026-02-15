#include "FractalEngine.hpp"
#include <expected>
#include <print>
#include <sycl/sycl.hpp>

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

std::string FractalEngine::describe() {
  return std::format("Fractal Engine:\n\tw: {}\th: {}\n\tSelected GPU: {}", this->w, this->h,
                     this->q.get_device().get_info<sycl::info::device::name>());
}

}  // namespace PolynomiographyCore
