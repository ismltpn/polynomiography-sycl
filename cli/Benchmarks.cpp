#include "Benchmarks.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <omp.h>
#include <print>
#include <utility>
#include "json.hpp"
#include "math/DirectPolynomial.hpp"

using namespace PolynomiographyCore;

struct EvaluationSample {
  complex_t value, derivative, second;
};

void benchmark_polynomial(const SceneConfig& scene, const RenderOptions& options, sycl::queue* queue,
                          int warmup, int repeats, const std::string& output) {
  if (options.soa) throw std::invalid_argument("Polynomial evaluation compares one fixed output layout");
  Polynomial polynomial(scene.coeffs);
  size_t count = static_cast<size_t>(scene.width) * scene.height;
  if (count * sizeof(EvaluationSample) > 128ull * 1024 * 1024) throw std::invalid_argument("Evaluation output exceeds 128 MiB");
  if (queue && (!queue->get_device().has(sycl::aspect::fp64) || !queue->get_device().has(sycl::aspect::usm_shared_allocations))) {
    throw std::invalid_argument("Evaluation needs FP64 and shared USM");
  }
  int width = scene.width;
  double re = scene.re_min, im = scene.im_min;
  double dx = (scene.re_max - re) / scene.width, dy = (scene.im_max - im) / scene.height;
  auto point = [=](size_t i) { return complex_t{re + (i % width + 0.5) * dx, im + (i / width + 0.5) * dy}; };
  std::ofstream out(output);
  out.precision(17);
  out << "run,backend,threads,evaluation,degree,points,compute_ms,kernel_ms,allocation_ms,solve_ms,readback_ms,checksum,max_relative_error\n";
  bool profiling = queue && queue->has_property<sycl::property::queue::enable_profiling>();
  double max_error = 0, checksum = 0;
  auto elapsed = [](auto start) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count(); };
  for (int run = -warmup; run < repeats; ++run) {
    auto start = std::chrono::steady_clock::now();
    std::vector<EvaluationSample> values(count);
    auto ptr = queue ? sycl::malloc_shared<EvaluationSample>(count, *queue) : values.data();
    if (!ptr) throw std::bad_alloc();
    double allocation = elapsed(start), kernel = 0;
    auto solve = std::chrono::steady_clock::now();
    auto calculate = [&](const auto& f) {
      auto evaluate = [=](size_t i) {
        auto z = point(i);
        ptr[i] = {f.eval(z), f.eval_derive(z), f.eval_second(z)};
      };
      if (!queue) {
        if (options.threads == 1) for (size_t i = 0; i < count; ++i) evaluate(i);
        else {
          omp_set_dynamic(0);
          #pragma omp parallel for num_threads(options.threads) schedule(static)
          for (int64_t i = 0; i < static_cast<int64_t>(count); ++i) evaluate(i);
        }
        return;
      }
      size_t batch = std::clamp<size_t>(2000000 / (3 * std::max(1, polynomial.degree)), 16, 16384);
      for (size_t offset = 0; offset < count; offset += batch) {
        size_t size = std::min(batch, count - offset);
        auto event = queue->parallel_for(sycl::range<1>(size), [=](sycl::id<1> id) { evaluate(offset + id[0]); });
        event.wait_and_throw();
        if (profiling) kernel += (event.template get_profiling_info<sycl::info::event_profiling::command_end>() -
            event.template get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-6;
      }
    };
    try {
      if (options.direct) calculate(DirectPolynomial(polynomial)); else calculate(polynomial);
    } catch (...) {
      if (queue) { try { queue->wait_and_throw(); } catch (...) {} sycl::free(ptr, *queue); }
      throw;
    }
    double solve_ms = elapsed(solve);
    auto read = std::chrono::steady_clock::now();
    if (queue) std::copy(ptr, ptr + count, values.begin());
    double readback = elapsed(read);
    if (queue) sycl::free(ptr, *queue);
    double compute = elapsed(start);
    checksum = 0;
    for (size_t i = 0; i < count; ++i) {
      auto value = values[i];
      checksum += value.value.re + value.value.im + value.derivative.re + value.second.im;
      if (run == -warmup) {
        auto z = point(i);
        for (auto pair : {std::pair{value.value, polynomial.eval(z)},
                          std::pair{value.derivative, polynomial.eval_derive(z)},
                          std::pair{value.second, polynomial.eval_second(z)}}) {
          double error = (pair.first - pair.second).mag() / (1 + pair.second.mag());
          if (!std::isfinite(error) || error > 1e-10) throw std::runtime_error("Polynomial evaluation check failed");
          max_error = std::max(max_error, error);
        }
      }
    }
    if (run < 0) continue;
    out << run << ',' << (queue ? "gpu" : "cpu") << ',' << options.threads << ','
        << (options.direct ? "direct" : "horner") << ',' << polynomial.degree << ',' << count << ',' << compute << ',';
    if (profiling) out << kernel;
    out << ',' << allocation << ',' << solve_ms << ',' << readback << ',' << checksum << ',' << max_error << '\n';
  }
  if (!out) throw std::runtime_error("Cannot write evaluation measurements");
  save_scene(scene, output + ".json");
  nlohmann::json metadata = {{"source_commit", POLYNOMIOGRAPHY_REVISION}, {"dirty_build", static_cast<bool>(POLYNOMIOGRAPHY_DIRTY)},
      {"compiler", __VERSION__}, {"build_type", POLYNOMIOGRAPHY_BUILD_TYPE}, {"precision", "double"},
      {"device", queue ? queue->get_device().get_info<sycl::info::device::name>() : "host CPU"},
      {"driver", queue ? queue->get_device().get_info<sycl::info::device::driver_version>() : "host"},
      {"platform", queue ? queue->get_device().get_platform().get_info<sycl::info::platform::name>() : "host"},
      {"threads", options.threads}, {"evaluation", options.direct ? "direct" : "horner"},
      {"checksum", checksum}, {"max_relative_error", max_error}, {"degree", polynomial.degree}, {"points", count}};
  std::ofstream info(output + ".run.json");
  info << metadata.dump(2) << '\n';
  if (!info) throw std::runtime_error("Cannot write evaluation metadata");
  std::println("Polynomial evaluation passed | degree {} | {} points | max error {:.3g}", polynomial.degree, count, max_error);
}
