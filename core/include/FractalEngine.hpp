#pragma once

#include <expected>
#include <memory>
#include <sycl/sycl.hpp>
#include "ComputeBuffer.hpp"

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

 private:
  explicit FractalEngine(int w, int h, sycl::queue gpu_queue);

  int w, h;
  sycl::queue q;
  std::unique_ptr<ComputeBuffer> buffer_storage;
  ComputeBuffer* buffer;
};

}  // namespace PolynomiographyCore
