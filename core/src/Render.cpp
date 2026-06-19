#include "Render.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <memory>
#include "lodepng.h"
#include "json.hpp"

namespace PolynomiographyCore {

sycl::queue make_gpu_queue() {
  sycl::device device(sycl::gpu_selector_v);
  auto handler = [](sycl::exception_list errors) { for (auto error : errors) std::rethrow_exception(error); };
  if (device.has(sycl::aspect::queue_profiling)) {
    return sycl::queue(device, handler, sycl::property_list{sycl::property::queue::enable_profiling{}});
  }
  return sycl::queue(device, handler);
}

static SceneConfig fit_image(SceneConfig scene) {
  double aspect = (scene.re_max - scene.re_min) / (scene.im_max - scene.im_min);
  if (!(aspect > 0) || !std::isfinite(aspect)) throw std::invalid_argument("Invalid viewport aspect ratio");
  if (scene.width > scene.height * aspect + 1.00000001) {
    scene.width = std::max(1, static_cast<int>(scene.height * aspect));
  } else if (scene.height > scene.width / aspect + 1.00000001) {
    scene.height = std::max(1, static_cast<int>(scene.width / aspect));
  }
  return scene;
}

bool same_calculation(const SceneConfig& first, const SceneConfig& second) {
  auto a = fit_image(first), b = fit_image(second);
  return a.mode == b.mode && a.method == b.method && a.coeffs == b.coeffs && a.max_iters == b.max_iters &&
      a.tolerance == b.tolerance && a.offset1.re == b.offset1.re && a.offset1.im == b.offset1.im &&
      a.offset2.re == b.offset2.re && a.offset2.im == b.offset2.im && a.julia.re == b.julia.re &&
      a.julia.im == b.julia.im && a.re_min == b.re_min && a.re_max == b.re_max && a.im_min == b.im_min &&
      a.im_max == b.im_max && a.width == b.width && a.height == b.height &&
      (a.coloring == 3) == (b.coloring == 3) && (a.coloring != 3 || a.channels == b.channels);
}

static IterResult escape(complex_t pixel, int mode, complex_t julia, int limit) {
  auto z = mode == 1 ? complex_t{} : pixel;
  auto c = mode == 1 ? pixel : julia;
  double radius = sycl::fmax(2.0, c.mag());
  int steps = 0;
  while (steps < limit && finite(z) && z.mag() <= radius) { z = z * z + c; ++steps; }
  return {z, steps, false, false, z.mag(), !finite(z) ? IterStatus::Nonfinite :
      z.mag() > radius ? IterStatus::Escaped : IterStatus::Limit};
}

RenderData render_scene(const SceneConfig& input, sycl::queue* queue, const std::function<bool()>& cancelled, const RenderData* previous) {
  validate(input);
  auto s = fit_image(input);
  Polynomial polynomial(s.coeffs);
  size_t count = static_cast<size_t>(s.width) * s.height;
  size_t channels = s.mode == 0 && s.coloring == 3 ? 3 : 1;
  if (count * sizeof(IterResult) * channels > 512ull * 1024 * 1024) {
    throw std::runtime_error("Scene exceeds the 512 MiB sample budget; reduce the image size or disable RGB");
  }
  if (queue) {
    auto device = queue->get_device();
    if (!device.has(sycl::aspect::fp64) || !device.has(sycl::aspect::usm_shared_allocations)) {
      throw std::runtime_error("Device needs FP64 and shared USM support");
    }
    auto memory = device.get_info<sycl::info::device::global_mem_size>();
    auto allocation = device.get_info<sycl::info::device::max_mem_alloc_size>();
    if (count * sizeof(IterResult) > std::min(memory / 8, allocation)) {
      throw std::runtime_error("Image exceeds the device allocation budget");
    }
  }
  RenderData data;
  data.scene = s;
  if (previous && previous->scene.coeffs == s.coeffs) {
    data.roots = previous->roots;
    data.roots_ready = previous->roots_ready;
  }
  data.output_width = input.width;
  data.output_height = input.height;
  data.driver = queue ? queue->get_device().get_info<sycl::info::device::driver_version>() : "host";
  data.platform = queue ? queue->get_device().get_platform().get_info<sycl::info::platform::name>() : "host";
  data.device = queue ? queue->get_device().get_info<sycl::info::device::name>() : "serial CPU";
  data.profiling = queue && queue->has_property<sycl::property::queue::enable_profiling>();
  auto start = std::chrono::steady_clock::now();
  for (size_t channel = 0; channel < channels; ++channel) {
    if (cancelled && cancelled()) throw std::runtime_error("Render cancelled");
    data.samples[channel].resize(count);
    if (channels == 3 && !s.channels[channel].enabled) continue;
    int limit = channels == 3 ? s.channels[channel].max_iters : s.max_iters;
    double tol = channels == 3 ? s.channels[channel].tolerance : s.tolerance;
    int width = s.width;
    double re_min = s.re_min, im_min = s.im_min;
    double re_scale = (s.re_max - s.re_min) / s.width;
    double im_scale = (s.im_max - s.im_min) / s.height;
    auto julia = s.julia;
    int mode = s.mode;
    auto calculate = [&](const auto& method) {
      auto evaluate = [=](size_t index) {
        complex_t pixel{re_min + (index % width + 0.5) * re_scale,
                        im_min + (index / width + 0.5) * im_scale};
        return mode == 0 ? method.solve(pixel, polynomial, limit, tol) : escape(pixel, mode, julia, limit);
      };
      if (!queue) {
        for (size_t i = 0; i < count; ++i) {
          if (cancelled && i % 16384 == 0 && cancelled()) throw std::runtime_error("Render cancelled");
          data.samples[channel][i] = evaluate(i);
        }
        return;
      }
      auto ptr = sycl::malloc_shared<IterResult>(count, *queue);
      if (!ptr) throw std::bad_alloc();
      size_t work = static_cast<size_t>((mode == 0 ? std::max(1, polynomial.degree) : 1)) * limit * (channels == 3 ? 3 : 1);
      size_t batch = std::clamp<size_t>(2000000 / work, 16, 16384);
      try {
        for (size_t offset = 0; offset < count; offset += batch) {
          if (cancelled && cancelled()) throw std::runtime_error("Render cancelled");
          auto size = std::min(batch, count - offset);
          auto event = queue->parallel_for(sycl::range<1>(size), [=](sycl::id<1> id) {
            ptr[offset + id[0]] = evaluate(offset + id[0]);
          });
          event.wait_and_throw();
          if (data.profiling) {
            data.kernel_ms += (event.template get_profiling_info<sycl::info::event_profiling::command_end>() -
                               event.template get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-6;
          }
        }
        std::copy(ptr, ptr + count, data.samples[channel].begin());
      } catch (...) {
        auto failure = std::current_exception();
        queue->wait_and_throw();
        sycl::free(ptr, *queue);
        std::rethrow_exception(failure);
      }
      sycl::free(ptr, *queue);
    };
    std::visit(calculate, make_solver(s));
  }
  data.compute_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  colorize(data, input);
  return data;
}

static std::array<double, 3> palette(double t, int selection) {
  t = std::clamp(t, 0.0, 1.0);
  if (selection == 3) return {t, t, t};
  if (selection == 0) return {std::min(1.0, t * 3), std::clamp(t * 3 - 1, 0.0, 1.0), std::max(0.0, t * 3 - 2)};
  if (selection == 1) return {t * t, t, std::min(1.0, 0.2 + t * 0.8)};
  return {0.5 + 0.5 * std::cos(6.28318530718 * t),
          0.5 + 0.5 * std::cos(6.28318530718 * (t - 0.333333333)),
          0.5 + 0.5 * std::cos(6.28318530718 * (t - 0.666666667))};
}

void colorize(RenderData& data, const SceneConfig& input) {
  auto start = std::chrono::steady_clock::now();
  auto s = fit_image(input);
  if (!same_calculation(data.scene, s)) throw std::invalid_argument("Cannot recolor different calculations");
  size_t count = static_cast<size_t>(s.width) * s.height;
  data.rgba.assign(count * 4, 0);
  if (s.mode == 0 && s.coloring == 2 && !data.roots_ready) {
    data.roots = polynomial_roots(Polynomial(s.coeffs));
    data.roots_ready = true;
  }
  std::vector<double> separations(data.roots.size(), 1e100);
  for (size_t i = 0; i < data.roots.size(); ++i) {
    for (size_t j = 0; j < data.roots.size(); ++j) {
      if (i != j) separations[i] = std::min(separations[i], (data.roots[i] - data.roots[j]).mag());
    }
  }
  for (size_t i = 0; i < count; ++i) {
    std::array<double, 3> rgb{};
    if (s.mode == 0 && s.coloring == 3) {
      for (int c = 0; c < 3; ++c) {
        if (!s.channels[c].enabled) continue;
        double t = std::clamp(static_cast<double>(data.samples[c][i].iter_count) / s.channels[c].max_iters, 0.0, 1.0);
        rgb[c] = s.channels[c].inverted ? 1 - t : t;
      }
    } else {
      auto sample = data.samples[0][i];
      double t = std::clamp(static_cast<double>(sample.iter_count) / s.max_iters, 0.0, 1.0);
      if (s.inverted) t = 1 - t;
      rgb = s.coloring == 0 ? std::array<double, 3>{t, 0, 0} : palette(t, s.palette);
      if (s.mode == 0 && s.coloring == 2) {
        int matched = -1;
        if (sample.converged) {
          for (size_t r = 0; r < data.roots.size(); ++r) {
            double separation = separations[r];
            double radius = std::min(0.25 * separation, std::max(1e-6, std::sqrt(s.tolerance)) * (1 + data.roots[r].mag()));
            if (separation > 1e-4 * (1 + data.roots[r].mag()) && (sample.res - data.roots[r]).mag() <= radius) {
              if (matched != -1) { matched = -1; break; }
              matched = r;
            }
          }
        }
        rgb = matched < 0 ? std::array<double, 3>{0.12, 0.12, 0.12} : palette(static_cast<double>(matched) / data.roots.size(), 2);
      }
      if (s.mode != 0 && sample.status != IterStatus::Escaped) rgb = {};
    }
    for (int c = 0; c < 3; ++c) data.rgba[i * 4 + c] = static_cast<unsigned char>(std::clamp(rgb[c], 0.0, 1.0) * 255);
    data.rgba[i * 4 + 3] = 255;
  }
  data.scene = s;
  data.output_width = input.width;
  data.output_height = input.height;
  data.color_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

void export_image(const RenderData& data, const std::string& path) {
  auto pixels = data.rgba;
  int width = data.output_width ? data.output_width : data.scene.width;
  int height = data.output_height ? data.output_height : data.scene.height;
  if (width != data.scene.width || height != data.scene.height) {
    pixels.assign(static_cast<size_t>(width) * height * 4, 0);
    for (size_t i = 3; i < pixels.size(); i += 4) pixels[i] = 255;
    int left = (width - data.scene.width) / 2;
    int top = (height - data.scene.height) / 2;
    for (int y = 0; y < data.scene.height; ++y) {
      std::copy_n(data.rgba.data() + static_cast<size_t>(y) * data.scene.width * 4, data.scene.width * 4,
                  pixels.data() + (static_cast<size_t>(y + top) * width + left) * 4);
    }
  }
  unsigned error = lodepng::encode(path, pixels, width, height);
  if (error) throw std::runtime_error(lodepng_error_text(error));
  auto saved = data.scene;
  saved.width = width; saved.height = height;
  save_scene(saved, path + ".json");
  nlohmann::json metadata = {{"device", data.device}, {"compute_ms", data.compute_ms}, {"color_ms", data.color_ms},
      {"kernel_ms", data.profiling ? nlohmann::json(data.kernel_ms) : nlohmann::json(nullptr)},
      {"driver", data.driver}, {"platform", data.platform},
      {"source_commit", POLYNOMIOGRAPHY_REVISION}, {"dirty_build", static_cast<bool>(POLYNOMIOGRAPHY_DIRTY)},
      {"build_type", POLYNOMIOGRAPHY_BUILD_TYPE}, {"compiler", __VERSION__}, {"precision", "double"}, {"width", width}, {"height", height}};
  std::ofstream out(path + ".run.json");
  out << metadata.dump(2) << '\n';
  if (!out) throw std::runtime_error("Cannot write image metadata");
}

}  // namespace PolynomiographyCore
