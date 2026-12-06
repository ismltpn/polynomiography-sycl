#include <algorithm>
#include <chrono>
#include <fstream>
#include <optional>
#include <print>
#include <omp.h>
#include "Benchmarks.hpp"
#include "Render.hpp"

using namespace PolynomiographyCore;

int main(int argc, char** argv) {
  try {
    std::string command = argc > 1 ? argv[1] : "help";
    if (command != "render" && command != "benchmark" && command != "evaluate" && command != "trace" && command != "check-gpu") {
      std::println("PolynomiographyCli render|benchmark|evaluate|trace|check-gpu [--scene file.json] [--output path]");
      std::println("  --width N --height N --iterations N --method 0..5 --mode 0..2 --power 2..16");
      std::println("  benchmark: --backend cpu|gpu --warmup N --repeats N");
      std::println("  --threads N --evaluation horner|direct --layout aos|soa --reuse 0|1");
      std::println("  trace: --real N --imaginary N");
      return command == "help" || command == "--help" ? 0 : 1;
    }
    SceneConfig scene;
    RenderOptions options;
    if (command == "evaluate") options.soa = false;
    scene.width = 256; scene.height = 256;
    std::string output = command == "render" ? "fractal.png" : command == "trace" ? "orbit.csv" : "timings.csv";
    std::string backend = "gpu";
    int warmup = 3, repeats = 5;
    bool reuse = true;
    for (int i = 2; i + 1 < argc; ++i) {
      if (std::string(argv[i]) == "--scene") scene = load_scene(argv[i + 1]);
    }
    auto integer = [](const std::string& value) {
      size_t used;
      int result = std::stoi(value, &used);
      if (used != value.size()) throw std::invalid_argument("Invalid integer: " + value);
      return result;
    };
    auto number = [](const std::string& value) {
      size_t used;
      double result = std::stod(value, &used);
      if (used != value.size()) throw std::invalid_argument("Invalid number: " + value);
      return result;
    };
    for (int i = 2; i < argc; ++i) {
      std::string flag = argv[i];
      if (i + 1 >= argc) throw std::invalid_argument("Missing value for " + flag);
      std::string value = argv[++i];
      if (flag == "--scene") continue;
      else if (flag == "--output") output = value;
      else if (flag == "--width") scene.width = integer(value);
      else if (flag == "--height") scene.height = integer(value);
      else if (flag == "--iterations") { scene.max_iters = integer(value); scene.color_scale = scene.max_iters; }
      else if (flag == "--method") scene.method = integer(value);
      else if (flag == "--power") scene.power = integer(value);
      else if (flag == "--mode") scene.mode = integer(value);
      else if (flag == "--backend") backend = value;
      else if (flag == "--warmup") warmup = integer(value);
      else if (flag == "--repeats") repeats = integer(value);
      else if (flag == "--threads") options.threads = integer(value);
      else if (flag == "--reuse") {
        if (value != "0" && value != "1") throw std::invalid_argument("Reuse must be 0 or 1");
        reuse = value == "1";
      }
      else if (flag == "--evaluation") {
        if (value != "horner" && value != "direct") throw std::invalid_argument("Evaluation must be horner or direct");
        options.direct = value == "direct";
      } else if (flag == "--layout") {
        if (value != "aos" && value != "soa") throw std::invalid_argument("Layout must be aos or soa");
        options.soa = value == "soa";
      }
      else if (flag == "--real") scene.selected.re = number(value);
      else if (flag == "--imaginary") scene.selected.im = number(value);
      else throw std::invalid_argument("Unknown option: " + flag);
    }
    validate(scene);
    if (options.threads < 1 || options.threads > omp_get_num_procs()) throw std::invalid_argument("Invalid CPU thread count");
    if (backend == "gpu" && options.threads != 1) throw std::invalid_argument("CPU threads apply to the CPU backend");
    if (command == "check-gpu") {
      SceneConfig tiny;
      tiny.width = 16; tiny.height = 16;
      auto device = make_gpu_queue();
      RenderWorkspace workspace;
      auto check = [&](const SceneConfig& config, const char* label) {
        auto host = render_scene(config);
        auto gpu = render_scene(config, &device, {}, nullptr, options, reuse ? &workspace : nullptr);
        for (size_t i = 0; i < host.samples.size(); ++i) {
          auto a = host.samples[i], b = gpu.samples[i];
          if (a.status != b.status || (a.converged && (a.res - b.res).mag() > 1e-3)) {
            throw std::runtime_error(std::string("CPU/GPU disagreement: ") + label);
          }
        }
        std::println("{}: passed (16 x 16)", label);
      };
      for (int method = 0; method < 6; ++method) {
        tiny.method = method;
        check(tiny, method_names[method]);
      }
      tiny.method = 0; tiny.coloring = 1;
      for (int mode : {1, 2}) { tiny.mode = mode; check(tiny, mode_names[mode]); }
      return 0;
    }
    if (command == "trace") {
      auto points = trace_orbit(scene);
      std::ofstream out(output);
      out.precision(17);
      out << "step,real,imaginary\n";
      for (size_t i = 0; i < points.size(); ++i) out << i << ',' << points[i].re << ',' << points[i].im << '\n';
      if (!out) throw std::runtime_error("Cannot write orbit");
      save_scene(scene, output + ".json");
      return 0;
    }
    if (backend != "cpu" && backend != "gpu") throw std::invalid_argument("Backend must be cpu or gpu");
    if (command == "render" && backend != "gpu") throw std::invalid_argument("Image rendering requires the GPU backend");
    if (command == "benchmark" || command == "evaluate") {
      if (warmup < 0 || warmup > 10 || repeats < 1 || repeats > 20) throw std::invalid_argument("Warmup 0..10, repeats 1..20");
      double work = static_cast<double>(scene.width) * scene.height * (command == "evaluate" || scene.mode == 0 ? std::max(1, Polynomial(scene.coeffs).degree) : scene.mode == 1 ? scene.power - 1 : 1) * (command == "evaluate" ? 3 : scene.max_iters);
      if (work > 4000000000 || work * (warmup + repeats) > 16000000000) {
        throw std::invalid_argument("Benchmark workload too large; reduce size, iterations or repeats");
      }
    }
    std::optional<sycl::queue> queue;
    if (backend == "gpu") queue.emplace(make_gpu_queue());
    auto q = queue ? &*queue : nullptr;
    if (command == "evaluate") {
      benchmark_polynomial(scene, options, q, warmup, repeats, output);
      return 0;
    }
    if (command == "render") {
      auto image = render_scene(scene, q, {}, nullptr, options);
      export_image(image, output);
      std::println("{} | compute {:.3f} ms", image.device, image.compute_ms);
      return 0;
    }
    std::ofstream out(output);
    out.precision(17);
    out << "run,backend,compute_ms,kernel_ms,color_ms,wall_ms,threads,evaluation,layout,allocation_ms,solve_ms,readback_ms,result_bytes,working_bytes,reused_samples\n";
    std::vector<double> times;
    RenderData image;
    RenderWorkspace workspace;
    for (int i = -warmup; i < repeats; ++i) {
      auto start = std::chrono::steady_clock::now();
      image = render_scene(scene, q, {}, nullptr, options, reuse ? &workspace : nullptr);
      double wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
      if (i >= 0) {
        out << i << ',' << backend << ',' << image.compute_ms << ',';
        if (image.profiling) out << image.kernel_ms;
        out << ',' << image.color_ms << ',' << wall << ',' << options.threads << ','
            << (options.direct ? "direct" : "horner") << ',' << (options.soa ? "soa" : "aos") << ','
            << image.allocation_ms << ',' << image.solve_ms << ',' << image.readback_ms << ','
            << image.result_bytes << ',' << image.working_bytes << ',' << image.reused_samples << '\n';
        times.push_back(image.compute_ms);
      }
    }
    if (!out) throw std::runtime_error("Cannot write measurements");
    save_scene(scene, output + ".json");
    export_image(image, output + ".png");
    std::sort(times.begin(), times.end());
    std::println("{} | {} | median compute {:.3f} ms ({} runs)", image.device, backend, times[times.size() / 2], repeats);
  } catch (const std::exception& e) {
    std::println("{}", e.what());
    return 1;
  }
  return 0;
}
