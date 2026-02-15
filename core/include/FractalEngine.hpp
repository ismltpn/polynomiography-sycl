#pragma once

#include <expected>
#include <memory>
#include <sycl/sycl.hpp>
#include "ComputeBuffer.hpp"

namespace PolynomiographyCore {

class FractalEngine {
 public:
  static std::expected<FractalEngine, std::string> create(int w, int h);
  std::string describe();

  void set_buffer();
  void set_buffer(ComputeBuffer* externalBuffer);
  const ComputeBuffer* read_buffer();
  void process_frame();

 private:
  explicit FractalEngine(int w, int h, sycl::queue gpu_queue);

  int w, h;
  sycl::queue q;
  std::unique_ptr<ComputeBuffer> buffer_storage;
  ComputeBuffer* buffer;
};

}  // namespace PolynomiographyCore
