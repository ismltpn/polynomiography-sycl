#pragma once

#include <functional>
#include "Scene.hpp"

namespace PolynomiographyCore {

struct RenderData {
  SceneConfig scene;
  std::array<std::vector<IterResult>, 3> samples;
  std::vector<unsigned char> rgba;
  std::vector<complex_t> roots;
  bool roots_ready = false;
  double compute_ms = 0;
  double kernel_ms = 0;
  double color_ms = 0;
  bool profiling = false;
  std::string device;
  std::string driver;
  std::string platform;
  int output_width = 0;
  int output_height = 0;
};

sycl::queue make_gpu_queue();
bool same_calculation(const SceneConfig& a, const SceneConfig& b);
RenderData render_scene(const SceneConfig& scene, sycl::queue* queue = nullptr,
                        const std::function<bool()>& cancelled = {}, const RenderData* previous = nullptr);
void colorize(RenderData& data, const SceneConfig& scene);
void export_image(const RenderData& data, const std::string& path);

}  // namespace PolynomiographyCore
