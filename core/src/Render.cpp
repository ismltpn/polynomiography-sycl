#include "Render.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <format>
#include <memory>
#include <omp.h>
#include "math/DirectPolynomial.hpp"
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
  return a.mode == b.mode && (a.mode != 1 || a.power == b.power) && a.method == b.method && a.coeffs == b.coeffs && a.max_iters == b.max_iters &&
      a.tolerance == b.tolerance && a.offset1.re == b.offset1.re && a.offset1.im == b.offset1.im &&
      a.offset2.re == b.offset2.re && a.offset2.im == b.offset2.im && a.julia.re == b.julia.re &&
      a.julia.im == b.julia.im && a.re_min == b.re_min && a.re_max == b.re_max && a.im_min == b.im_min &&
      a.im_max == b.im_max && a.width == b.width && a.height == b.height;
}

static IterResult escape(complex_t pixel, int mode, complex_t julia, int limit, int power) {
  auto z = mode == 1 ? complex_t{} : pixel;
  auto c = mode == 1 ? pixel : julia;
  double radius = sycl::fmax(2.0, c.mag());
  int steps = 0;
  while (steps < limit && finite(z) && z.mag() <= radius) { z = pow(z, power) + c; ++steps; }
  return {z, steps, false, false, z.mag(), !finite(z) ? IterStatus::Nonfinite :
      z.mag() > radius ? IterStatus::Escaped : IterStatus::Limit};
}

SampleBuffer::SampleBuffer(size_t count, bool soa, sycl::queue* queue)
    : count(count), soa(soa), queue(queue ? std::optional<sycl::queue>(*queue) : std::nullopt) {
  size_t stride = soa ? 3 * sizeof(double) + sizeof(int) + sizeof(IterStatus) + 2 * sizeof(bool) : sizeof(IterResult);
  if (!count || count > 1024ull * 1024 * 1024 / stride) throw std::invalid_argument("Invalid sample allocation size");
  byte_count = count * stride;
  if (queue) {
    auto ptr = sycl::aligned_alloc_shared(64, byte_count, *queue);
    if (!ptr) throw std::bad_alloc();
    storage = std::shared_ptr<void>(ptr, [q = *queue](void* p) { sycl::free(p, q); });
  } else {
    auto ptr = ::operator new(byte_count, std::align_val_t{64});
    storage = std::shared_ptr<void>(ptr, [](void* p) { ::operator delete(p, std::align_val_t{64}); });
  }
}

SampleArrays SampleBuffer::arrays() const {
  if (!storage) return {};
  auto re = static_cast<double*>(storage.get());
  auto im = re + count;
  auto residual = im + count;
  auto iter_count = reinterpret_cast<int*>(residual + count);
  auto status = reinterpret_cast<IterStatus*>(iter_count + count);
  auto converged = reinterpret_cast<bool*>(status + count);
  return {re, im, residual, iter_count, status, converged, converged + count};
}

SampleBuffer RenderWorkspace::acquire(size_t count, bool soa, sycl::queue* queue, bool& reused) {
  reused = false;
  for (auto& buffer : buffers) {
    if (buffer.storage.use_count() != 1 || buffer.count != count || buffer.soa != soa ||
        buffer.queue.has_value() != (queue != nullptr)) continue;
    if (queue && (buffer.queue->get_context() != queue->get_context() ||
                  buffer.queue->get_device() != queue->get_device())) continue;
    reused = true;
    return buffer;
  }
  for (auto& buffer : buffers) {
    if (buffer.storage.use_count() != 1) continue;
    buffer = SampleBuffer(count, soa, queue);
    return buffer;
  }
  if (buffers.size() == 3) buffers.erase(buffers.begin());
  buffers.emplace_back(count, soa, queue);
  return buffers.back();
}

size_t RenderWorkspace::bytes() const {
  size_t total = 0;
  for (const auto& buffer : buffers) total += buffer.bytes();
  return total;
}

RenderData render_scene(const SceneConfig& input, sycl::queue* queue, const std::function<bool()>& cancelled,
                        const RenderData* previous, const RenderOptions& options, RenderWorkspace* workspace) {
  validate(input);
  if (options.threads < 1 || options.threads > omp_get_num_procs()) throw std::invalid_argument("Invalid CPU thread count");
  if (queue && options.threads != 1) throw std::invalid_argument("CPU threads apply to the CPU backend");
  auto s = fit_image(input);
  Polynomial polynomial(s.coeffs);
  size_t count = static_cast<size_t>(s.width) * s.height;
  if (count * sizeof(IterResult) > 1024ull * 1024 * 1024) {
    throw std::runtime_error("Scene exceeds the 1 GiB sample budget; reduce the image size");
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
  data.scene = s; data.options = options;
  if (previous && previous->scene.coeffs == s.coeffs) {
    data.roots = previous->roots; data.roots_ready = previous->roots_ready;
  }
  data.output_width = input.width; data.output_height = input.height;
  data.driver = queue ? queue->get_device().get_info<sycl::info::device::driver_version>() : "host";
  data.platform = queue ? queue->get_device().get_platform().get_info<sycl::info::platform::name>() : "host";
  data.device = queue ? queue->get_device().get_info<sycl::info::device::name>() :
      options.threads == 1 ? "serial CPU" : std::format("CPU ({} threads)", options.threads);
  data.profiling = queue && queue->has_property<sycl::property::queue::enable_profiling>();
  size_t soa_size = 3 * sizeof(double) + sizeof(int) + 2 * sizeof(bool) + sizeof(IterStatus);
  data.result_bytes = count * (options.soa ? soa_size : sizeof(IterResult));
  data.working_bytes = data.result_bytes;
  auto start = std::chrono::steady_clock::now();
  auto elapsed = [](auto time) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - time).count(); };
  if (cancelled && cancelled()) throw std::runtime_error("Render cancelled");
  auto allocated = std::chrono::steady_clock::now();
  data.samples = workspace ? workspace->acquire(count, options.soa, queue, data.reused_samples) :
      SampleBuffer(count, options.soa, queue);
  data.allocation_ms = elapsed(allocated);
  data.working_bytes = workspace ? workspace->bytes() : data.samples.bytes();
  int limit = s.max_iters, width = s.width;
  double tol = s.tolerance, re_min = s.re_min, im_max = s.im_max;
  double re_scale = (s.re_max - s.re_min) / s.width, im_scale = (s.im_max - s.im_min) / s.height;
  auto julia = s.julia;
  int mode = s.mode, power = mode == 1 ? s.power : 2;
  auto calculate = [&](const auto& f, const auto& method, auto store) {
    auto evaluate = [=](size_t index) {
      complex_t pixel{re_min + (index % width + 0.5) * re_scale, im_max - (index / width + 0.5) * im_scale};
      return mode == 0 ? method.solve(pixel, f, limit, tol) : escape(pixel, mode, julia, limit, power);
    };
    if (!queue) {
      if (options.threads == 1) {
        for (size_t i = 0; i < count; ++i) {
          if (cancelled && i % 16384 == 0 && cancelled()) throw std::runtime_error("Render cancelled");
          store(i, evaluate(i));
        }
      } else {
        omp_set_dynamic(0);
        for (size_t offset = 0; offset < count; offset += 16384) {
          if (cancelled && cancelled()) throw std::runtime_error("Render cancelled");
          auto end = std::min(count, offset + 16384);
          #pragma omp parallel for num_threads(options.threads) schedule(static)
          for (int64_t i = offset; i < static_cast<int64_t>(end); ++i) store(i, evaluate(i));
        }
      }
      return;
    }
    size_t work = static_cast<size_t>(mode == 0 ? std::max(1, polynomial.degree) : power - 1) * limit;
    size_t batch = std::clamp<size_t>(2000000 / work, 16, 16384);
    for (size_t offset = 0; offset < count; offset += batch) {
      if (cancelled && cancelled()) throw std::runtime_error("Render cancelled");
      auto size = std::min(batch, count - offset);
      auto event = queue->parallel_for(sycl::range<1>(size), [=](sycl::id<1> id) {
        auto index = offset + id[0];
        store(index, evaluate(index));
      });
      event.wait_and_throw();
      if (data.profiling) data.kernel_ms += (event.template get_profiling_info<sycl::info::event_profiling::command_end>() -
          event.template get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-6;
    }
  };
  auto run = [&](auto store) {
    auto solve_start = std::chrono::steady_clock::now();
    auto dispatch = [&](const auto& f) { std::visit([&](auto method) { calculate(f, method, store); }, make_solver(s)); };
    try {
      if (options.direct) dispatch(DirectPolynomial(polynomial)); else dispatch(polynomial);
    } catch (...) { if (queue) queue->wait_and_throw(); throw; }
    data.solve_ms = elapsed(solve_start);
  };
  if (options.soa) {
    auto values = data.samples.arrays();
    run([=](size_t i, const IterResult& value) { values.set(i, value); });
  } else {
    auto ptr = data.samples.records();
    run([=](size_t i, const IterResult& value) { ptr[i] = value; });
  }
  data.compute_ms = elapsed(start);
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
  data.rgba.resize(count * 4);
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
  auto paint = [&]<int coloring>(auto sample_at) {
    if constexpr (coloring == 0) {
      auto pixels = data.rgba.data();
      bool root = s.mode == 0;
      #pragma omp simd
      for (size_t i = 0; i < count; ++i) {
        auto sample = sample_at(i);
        double t = std::clamp(sample.iter_count / s.color_scale + s.color_offset, 0.0, 1.0);
        if (s.inverted) t = 1 - t;
        bool visible = root ? sample.converged : sample.status == IterStatus::Escaped;
        auto red = s.gradient_start[0] + (s.gradient_end[0] - s.gradient_start[0]) * t;
        auto green = s.gradient_start[1] + (s.gradient_end[1] - s.gradient_start[1]) * t;
        auto blue = s.gradient_start[2] + (s.gradient_end[2] - s.gradient_start[2]) * t;
        pixels[i * 4] = visible ? static_cast<unsigned char>(std::clamp(red, 0.0, 1.0) * 255) : root ? 20 : 0;
        pixels[i * 4 + 1] = visible ? static_cast<unsigned char>(std::clamp(green, 0.0, 1.0) * 255) : root ? 20 : 0;
        pixels[i * 4 + 2] = visible ? static_cast<unsigned char>(std::clamp(blue, 0.0, 1.0) * 255) : root ? 25 : 0;
        pixels[i * 4 + 3] = 255;
      }
    } else {
      for (size_t i = 0; i < count; ++i) {
        auto sample = sample_at(i);
        double t = std::clamp(sample.iter_count / s.color_scale + s.color_offset, 0.0, 1.0);
        if (s.inverted) t = 1 - t;
        std::array<double, 3> rgb{};
        if constexpr (coloring == 1) {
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
    }
  };
  auto dispatch = [&](auto sample_at) {
    if (s.coloring == 0) paint.template operator()<0>(sample_at);
    else if (s.coloring == 1) paint.template operator()<1>(sample_at);
    else paint.template operator()<2>(sample_at);
  };
  if (data.samples.is_soa()) {
    auto values = data.samples.arrays();
    dispatch([=](size_t i) { return values.get(i); });
  } else {
    auto ptr = data.samples.records();
    dispatch([=](size_t i) { return ptr[i]; });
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
      {"threads", data.options.threads}, {"evaluation", data.options.direct ? "direct" : "horner"},
      {"layout", data.options.soa ? "soa" : "aos"}, {"allocation_ms", data.allocation_ms},
      {"reused_samples", data.reused_samples},
      {"solve_ms", data.solve_ms}, {"readback_ms", data.readback_ms},
      {"result_bytes", data.result_bytes}, {"working_bytes", data.working_bytes},
      {"driver", data.driver}, {"platform", data.platform},
      {"source_commit", POLYNOMIOGRAPHY_REVISION}, {"dirty_build", static_cast<bool>(POLYNOMIOGRAPHY_DIRTY)},
      {"build_type", POLYNOMIOGRAPHY_BUILD_TYPE}, {"compiler", __VERSION__}, {"precision", "double"}, {"width", width}, {"height", height}};
  std::ofstream out(path + ".run.json");
  out << metadata.dump(2) << '\n';
  if (!out) throw std::runtime_error("Cannot write image metadata");
}

}  // namespace PolynomiographyCore
