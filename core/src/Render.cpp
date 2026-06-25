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
      a.im_max == b.im_max && a.width == b.width && a.height == b.height;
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
  if (count * sizeof(IterResult) > 512ull * 1024 * 1024) {
    throw std::runtime_error("Scene exceeds the 512 MiB sample budget; reduce the image size");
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
  if (cancelled && cancelled()) throw std::runtime_error("Render cancelled");
  data.samples.resize(count);
  int limit = s.max_iters;
  double tol = s.tolerance;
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
        data.samples[i] = evaluate(i);
      }
      return;
    }
    auto ptr = sycl::malloc_shared<IterResult>(count, *queue);
    if (!ptr) throw std::bad_alloc();
    size_t work = static_cast<size_t>((mode == 0 ? std::max(1, polynomial.degree) : 1)) * limit;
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
      std::copy(ptr, ptr + count, data.samples.begin());
    } catch (...) {
      auto failure = std::current_exception();
      queue->wait_and_throw();
      sycl::free(ptr, *queue);
      std::rethrow_exception(failure);
    }
    sycl::free(ptr, *queue);
  };
  std::visit(calculate, make_solver(s));
  data.compute_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  colorize(data, input);
  return data;
}

static std::array<double, 3> palette(double t, int selection) {
  t = std::clamp(t, 0.0, 1.0);
  if (selection == 3) return {t, t, t};
  if (selection == 2) {
    return {0.5 + 0.5 * std::cos(6.28318530718 * t),
            0.5 + 0.5 * std::cos(6.28318530718 * (t - 0.333333333)),
            0.5 + 0.5 * std::cos(6.28318530718 * (t - 0.666666667))};
  }
  static const std::vector<uint32_t> colors[] = {
      {0x1b1120, 0x72233b, 0xc54534, 0xef8c32, 0xf6c35b, 0xffefd0},
      {0x061d3d, 0x224c99, 0x167eaa, 0x20b4b0, 0x8bd9c4, 0xe7f6d5},
      {}, {},
      {0x111b3d, 0x463ba2, 0x9b3aa3, 0xe85d9f, 0x68d6b2, 0xd4f5c8},
      {0x0b3035, 0x21685f, 0x78b99c, 0xe8e2c6, 0xc88553, 0x703b32},
      {0x20133b, 0x52315f, 0x9a4f7a, 0xd57e8c, 0xf2b7a0, 0xffe2c2},
      {0x071f1c, 0x195c44, 0x438f4c, 0x98bb5b, 0xe3d886, 0xfff3c4},
      {0x090e2b, 0x1b39cf, 0x00d9f5, 0x8235df, 0xff3b9d, 0xffe66d},
      {0x14213d, 0x226aa8, 0x68c6dd, 0xe8f5eb, 0xf1b06b, 0xbc3a37}};
  const auto& stops = colors[selection];
  double position = t * (stops.size() - 1);
  size_t index = std::min(static_cast<size_t>(position), stops.size() - 2);
  double fraction = position - index;
  std::array<double, 3> rgb;
  for (int c = 0; c < 3; ++c) {
    double a = (stops[index] >> (16 - c * 8)) & 255;
    double b = (stops[index + 1] >> (16 - c * 8)) & 255;
    rgb[c] = (a + (b - a) * fraction) / 255;
  }
  return rgb;
}

void colorize(RenderData& data, const SceneConfig& input) {
  validate(input);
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
    auto sample = data.samples[i];
    double t = std::clamp(sample.iter_count / s.color_scale + s.color_offset, 0.0, 1.0);
    if (s.inverted) t = 1 - t;
    std::array<double, 3> rgb{};
    if (s.coloring == 0) {
      for (int c = 0; c < 3; ++c) rgb[c] = s.gradient_start[c] + (s.gradient_end[c] - s.gradient_start[c]) * t;
    } else if (s.coloring == 1) {
      rgb = palette(t, s.palette);
    } else {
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
      if (matched < 0) {
        rgb = {0.12, 0.12, 0.12};
      } else {
        double position = 0.15 + 0.7 * matched / std::max<size_t>(1, data.roots.size() - 1) + s.color_offset;
        rgb = palette(s.inverted ? 1 - position : position, s.palette);
        if (s.basin_shading) for (auto& value : rgb) value *= 0.4 + 0.6 * (1 - t);
      }
    }
    if (s.mode == 0 && !sample.converged) rgb = {0.08, 0.08, 0.1};
    if (s.mode != 0 && sample.status != IterStatus::Escaped) rgb = {};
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
