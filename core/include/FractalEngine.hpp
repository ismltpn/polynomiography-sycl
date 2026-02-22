#pragma once

#include <expected>
#include <memory>
#include <sycl/sycl.hpp>
#include "ComputeBuffer.hpp"
#include "Polynomial.hpp"

namespace PolynomiographyCore {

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
  void set_buffer(ComputeBuffer* externalBuffer);
  const ComputeBuffer* read_buffer();
  void process_frame();

  const sycl::queue& read_queue() const;

  std::expected<void, std::string> set_polynomial(double* coeffs, size_t degree);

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
  ComputeBuffer* buffer;
  double* poly1_buffer = nullptr;
  double* poly2_buffer = nullptr;
  Polynomial poly;
};

}  // namespace PolynomiographyCore
