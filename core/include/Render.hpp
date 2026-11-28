#pragma once

#include <functional>
#include <memory>
#include <optional>
#include "Scene.hpp"

namespace PolynomiographyCore {

struct RenderOptions {
  int threads = 1;
  bool direct = false;
  bool soa = true;
};

struct SampleArrays {
  double* re = nullptr;
  double* im = nullptr;
  double* residual = nullptr;
  int* iter_count = nullptr;
  IterStatus* status = nullptr;
  bool* converged = nullptr;
  bool* local_extremum = nullptr;

  void set(size_t i, const IterResult& value) const {
    re[i] = value.res.re; im[i] = value.res.im; residual[i] = value.residual;
    iter_count[i] = value.iter_count; status[i] = value.status;
    converged[i] = value.converged; local_extremum[i] = value.local_extremum;
  }
  IterResult get(size_t i) const {
    return {{re[i], im[i]}, iter_count[i], converged[i], local_extremum[i], residual[i], status[i]};
  }
};

class SampleBuffer {
 public:
  SampleBuffer() = default;
  SampleBuffer(size_t count, bool soa, sycl::queue* queue);
  size_t size() const { return count; }
  size_t bytes() const { return byte_count; }
  void* data() const { return storage.get(); }
  bool is_soa() const { return soa; }
  SampleArrays arrays() const;
  IterResult* records() const { return static_cast<IterResult*>(storage.get()); }
  IterResult operator[](size_t i) const { return soa ? arrays().get(i) : records()[i]; }

 private:
  friend class RenderWorkspace;
  std::shared_ptr<void> storage;
  size_t count = 0;
  size_t byte_count = 0;
  bool soa = true;
  std::optional<sycl::queue> queue;
};

class RenderWorkspace {
 public:
  SampleBuffer acquire(size_t count, bool soa, sycl::queue* queue, bool& reused);
  size_t bytes() const;

 private:
  std::vector<SampleBuffer> buffers;
};

struct RenderData {
  SceneConfig scene;
  RenderOptions options;
  SampleBuffer samples;
  std::vector<unsigned char> rgba;
  std::vector<complex_t> roots;
  bool roots_ready = false;
  double compute_ms = 0;
  double kernel_ms = 0;
  double color_ms = 0;
  double allocation_ms = 0;
  double solve_ms = 0;
  double readback_ms = 0;
  size_t result_bytes = 0;
  size_t working_bytes = 0;
  bool profiling = false;
  bool reused_samples = false;
  std::string device;
  std::string driver;
  std::string platform;
  int output_width = 0;
  int output_height = 0;
};

sycl::queue make_gpu_queue();
bool same_calculation(const SceneConfig& a, const SceneConfig& b);
RenderData render_scene(const SceneConfig& scene, sycl::queue* queue = nullptr,
                        const std::function<bool()>& cancelled = {}, const RenderData* previous = nullptr,
                        const RenderOptions& options = {}, RenderWorkspace* workspace = nullptr);
void colorize(RenderData& data, const SceneConfig& scene);
void export_image(const RenderData& data, const std::string& path);

}  // namespace PolynomiographyCore
