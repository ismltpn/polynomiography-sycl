#include "FractalEngine.hpp"
#include <expected>
#include <print>
#include <sycl/sycl.hpp>
#include "ComputeBuffer.hpp"
#include "DefaultComputeBuffer.hpp"
namespace PolynomiographyCore {

#define MAX_POLYNOMIAL_DEGREE 128
#define MAX_ITER_COUNT 64

FractalEngine::FractalEngine(int w, int h, sycl::queue gpu_queue)
    : w(w), h(h), q(gpu_queue), poly(Polynomial(poly1_buffer, -1)) {
  poly1_buffer = sycl::malloc_shared<double>(MAX_POLYNOMIAL_DEGREE + 1, q);
  poly2_buffer = sycl::malloc_shared<double>(MAX_POLYNOMIAL_DEGREE + 1, q);
  poly = Polynomial(poly1_buffer, -1);
}

std::expected<FractalEngine, std::string> FractalEngine::create(int w, int h) {
  try {
    sycl::queue q(sycl::gpu_selector_v);
    return FractalEngine(w, h, q);
  } catch (const sycl::exception& e) {
    return std::unexpected(std::format("SYCL GPU Initialization Failed: {}", e.what()));
  }
}

FractalEngine::FractalEngine(FractalEngine&& other) noexcept
    : w(other.w),
      h(other.h),
      q(other.q),
      poly(other.poly),
      poly1_buffer(other.poly1_buffer),
      poly2_buffer(other.poly2_buffer) {
  buffer = other.buffer;
  buffer_storage.swap(other.buffer_storage);
  poly.coeffs = other.poly.coeffs;
  other.poly1_buffer = nullptr;
  other.poly2_buffer = nullptr;
  other.buffer = nullptr;
}
FractalEngine& FractalEngine::operator=(FractalEngine&& other) noexcept {
  if (this != &other) {
    w = other.w;
    h = other.h;
    q = other.q;
    buffer = other.buffer;
    buffer_storage.swap(other.buffer_storage);
    poly1_buffer = other.poly1_buffer;
    poly2_buffer = other.poly2_buffer;
    poly = other.poly;
    poly.coeffs = other.poly.coeffs;
    other.poly1_buffer = nullptr;
    other.poly2_buffer = nullptr;
    other.buffer = nullptr;
  }
  return *this;
}
FractalEngine::~FractalEngine() noexcept {
  if (poly1_buffer != nullptr) sycl::free(poly1_buffer, q);
  if (poly2_buffer != nullptr) sycl::free(poly2_buffer, q);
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

std::expected<void, std::string> FractalEngine::set_polynomial(double* coeffs, size_t degree) {
  if (degree > MAX_POLYNOMIAL_DEGREE) {
    return std::unexpected(std::format("Max supported degree is {}", MAX_POLYNOMIAL_DEGREE));
  }
  auto n_degree = degree;
  auto n_coeffs = sycl::malloc_shared<double>((n_degree + 1), q);
  q.memcpy(n_coeffs, coeffs, (degree + 1) * sizeof(double));
  this->poly = Polynomial(n_coeffs, n_degree);
  return {};
}

void FractalEngine::process_frame() {
  if (buffer == nullptr) { throw std::runtime_error("FractalEngine error: buffer not set!"); }

  auto ptr = static_cast<uint32_t*>(buffer->get_ptr());
  auto dims = buffer->get_dims();

  auto re_min = this->re_min;
  auto im_min = this->im_min;

  auto w_range = re_max - re_min;
  auto h_range = im_max - im_min;

  // 0,dims width to re_min,re_max
  auto w_scale = w_range / dims.width;
  auto h_scale = h_range / dims.height;

  auto poly = std::move(this->poly);

  auto newton_delta = this->newton_delta;

  q.parallel_for(sycl::range<2>(dims.height, dims.width), [=](sycl::id<2> id) {
    size_t index = id[0] * dims.width + id[1];
    complex_t val = complex_t(id[1] * w_scale + re_min, id[0] * h_scale + im_min);

    auto iter_count = 0;

    for (int step = 0; step < MAX_ITER_COUNT; ++step) {
      auto poly_res = poly.eval(val);
      auto deriv_res = poly.eval_derive(val);
      if (deriv_res.mag() < 1e-12) {
        iter_count = MAX_ITER_COUNT - step - 1;
        break;
      }
      auto newton_res = val - poly_res / deriv_res;
      if ((poly_res).mag() < newton_delta) { break; }
      val = newton_res;
      ++iter_count;
    }
    double scale = 255.0 / static_cast<double>(MAX_ITER_COUNT);
    uint8_t a = 255;
    uint8_t r = static_cast<uint8_t>(sycl::clamp(static_cast<double>(iter_count) * scale, 0.0, 255.0));
    uint8_t g = 0;
    uint8_t b = 0;
    ptr[index] = (a << 24) | (b << 16) | (g << 8) | r;
  });
  q.wait();
}

}  // namespace PolynomiographyCore
