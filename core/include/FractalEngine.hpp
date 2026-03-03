#pragma once

#include <expected>
#include <memory>
#include <string>
#include <stdexcept>
#include <sycl/sycl.hpp>
#include "ComputeBuffer.hpp"
#include "math/Derivable.hpp"
#include "methods/iter/IterativeRootFinder.hpp"

namespace PolynomiographyCore {

#define MAX_ITER_COUNT 64

class FractalEngine {
 public:
  FractalEngine(FractalEngine&& other) noexcept;
  FractalEngine& operator=(FractalEngine&& other) noexcept;
  FractalEngine(const FractalEngine&) = delete;
  FractalEngine& operator=(const FractalEngine&) = delete;
  ~FractalEngine() noexcept;

  static std::expected<FractalEngine, std::string> create(int w, int h);
  std::string describe();

  void set_buffer();
  void set_buffer(ComputeBuffer* external_buffer);
  void resize(int w, int h);
  const ComputeBuffer* read_buffer();

  const sycl::queue& read_queue() const;

  template <Derivable F, IterativeRootFinder<F> S>
  inline void process_frame(const F& f, const S& solver) {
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

    auto newton_delta = this->newton_delta;

    q.parallel_for(sycl::range<2>(dims.height, dims.width), [=](sycl::id<2> id) {
      size_t index = id[0] * dims.width + id[1];
      complex_t val = complex_t(id[1] * w_scale + re_min, id[0] * h_scale + im_min);
      auto iter_res = solver.solve(val, f, MAX_ITER_COUNT, newton_delta);
      auto iter_count = iter_res.iter_count;
      double scale = 255.0 / static_cast<double>(MAX_ITER_COUNT);
      uint8_t a = 255;
      uint8_t r = static_cast<uint8_t>(sycl::clamp(static_cast<double>(iter_count) * scale, 0.0, 255.0));
      uint8_t g = 0;
      uint8_t b = 0;
      ptr[index] = (a << 24) | (b << 16) | (g << 8) | r;
    });
    q.wait_and_throw();
  }

  double re_min = -2;
  double re_max = 2;
  double im_min = -2;
  double im_max = 2;
  double newton_delta = 0.001;

 private:
  explicit FractalEngine(int w, int h, sycl::queue gpu_queue);

  int w, h;
  sycl::queue q;
  std::unique_ptr<ComputeBuffer> buffer_storage;
  ComputeBuffer* buffer = nullptr;
};

}  // namespace PolynomiographyCore
