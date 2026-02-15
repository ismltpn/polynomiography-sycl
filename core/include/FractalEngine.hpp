#pragma once

#include <expected>
#include <sycl/sycl.hpp>

namespace PolynomiographyCore {

class FractalEngine {
 public:
  static std::expected<FractalEngine, std::string> create(int w, int h);
  std::string describe();

 private:
  explicit FractalEngine(int w, int h, sycl::queue gpu_queue);

  int w, h;
  sycl::queue q;
};

}  // namespace PolynomiographyCore
