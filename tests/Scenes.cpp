#include <cassert>
#include <cmath>
#include <complex>
#include <filesystem>
#include <fstream>
#include "Render.hpp"
#include "lodepng.h"

using namespace PolynomiographyCore;

int main() {
  SceneConfig scene;
  assert(scene.color_scale == scene.max_iters);
  scene.width = 16;
  scene.height = 16;
  auto path = std::filesystem::temp_directory_path() / "polynomiography-scene-test.json";
  save_scene(scene, path.string());
  auto loaded = load_scene(path.string());
  assert(same_calculation(scene, loaded));
  scene.width = 0;
  bool rejected = false;
  try { validate(scene); } catch (const std::invalid_argument&) { rejected = true; }
  assert(rejected);
  scene = loaded;
  RenderWorkspace workspace;
  auto first = render_scene(scene, nullptr, {}, nullptr, {}, &workspace);
  std::vector<IterResult> saved_samples;
  for (size_t i = 0; i < first.samples.size(); ++i) saved_samples.push_back(first.samples[i]);
  auto changed = scene;
  changed.coeffs = {-1, 1};
  auto second = render_scene(changed, nullptr, {}, nullptr, {}, &workspace);
  assert(first.samples.data() != second.samples.data());
  auto second_ptr = second.samples.data();
  auto held = second;
  second = {};
  changed.coeffs = {-2, 1};
  auto third = render_scene(changed, nullptr, {}, nullptr, {}, &workspace);
  assert(third.samples.data() != held.samples.data() && third.samples.data() != first.samples.data());
  held = {};
  auto reused = render_scene(scene, nullptr, {}, nullptr, {}, &workspace);
  assert(reused.reused_samples && reused.samples.data() == second_ptr && reused.rgba == first.rgba);
  for (size_t i = 0; i < first.samples.size(); ++i) {
    assert(first.samples[i].res.re == saved_samples[i].res.re && first.samples[i].res.im == saved_samples[i].res.im &&
           first.samples[i].iter_count == saved_samples[i].iter_count && first.samples[i].status == saved_samples[i].status);
  }
  auto small = scene;
  small.width = 1; small.height = 1;
  auto single = render_scene(small);
  assert(single.samples.size() == 1 && single.rgba.size() == 4);
  auto interrupted = scene;
  interrupted.width = 256; interrupted.height = 256;
  int checks = 0;
  bool stopped = false;
  try { render_scene(interrupted, nullptr, [&] { return ++checks > 2; }, nullptr, {}, &workspace); }
  catch (const std::runtime_error&) { stopped = true; }
  assert(stopped);
  auto resumed = render_scene(interrupted, nullptr, {}, nullptr, {}, &workspace);
  assert(resumed.reused_samples && resumed.rgba == render_scene(interrupted).rgba);
  for (int method = 0; method < 6; ++method) {
    scene.method = method;
    auto image = render_scene(scene);
    assert(image.rgba.size() == 16 * 16 * 4);
    assert(image.rgba[3] == 255);
    for (int threads : {1, 2}) {
      for (bool soa : {false, true}) {
        auto other = render_scene(scene, nullptr, {}, nullptr, {threads, false, soa});
        assert(other.rgba == image.rgba && other.samples.size() == image.samples.size());
        for (size_t i = 0; i < image.samples.size(); ++i) {
          auto a = image.samples[i], b = other.samples[i];
          assert(a.status == b.status && a.iter_count == b.iter_count && a.converged == b.converged &&
                 a.local_extremum == b.local_extremum);
          auto equal = [](double a, double b) { return a == b || (std::isnan(a) && std::isnan(b)); };
          assert(equal(a.res.re, b.res.re) && equal(a.res.im, b.res.im) && equal(a.residual, b.residual));
        }
      }
    }
    for (int color = 0; color < 3; ++color) { scene.coloring = color; colorize(image, scene); }
  }
  for (int method = 0; method < 6; ++method) {
    scene.method = method;
    scene.selected = {1.7, 0.2};
    auto points = trace_orbit(scene);
    auto result = std::visit([&](auto solver) { return solver.solve(scene.selected, Polynomial(scene.coeffs),
        scene.max_iters, scene.tolerance); }, make_solver(scene));
    assert(points.size() == static_cast<size_t>(result.iter_count + 1));
    assert((points.back() - result.res).mag() < 1e-12);
  }
  auto wide = scene;
  auto large = scene;
  large.width = 512; large.height = 512; large.method = 0;
  assert(render_scene(large, nullptr, {}, nullptr, {1, false, true}).samples.size() == 512 * 512);
  wide.width = 32; wide.height = 16;
  auto padded = render_scene(wide);
  assert(padded.scene.width == 16 && padded.scene.height == 16);
  assert(same_calculation(padded.scene, wide));
  colorize(padded, wide);
  assert(padded.output_width == 32 && padded.output_height == 16);
  auto tall = wide;
  tall.width = 16; tall.height = 32;
  colorize(padded, tall);
  assert(padded.output_width == 16 && padded.output_height == 32);
  auto padded_path = path.string() + ".padded.png";
  export_image(padded, padded_path);
  std::vector<unsigned char> padded_pixels;
  unsigned padded_width, padded_height;
  assert(lodepng::decode(padded_pixels, padded_width, padded_height, padded_path) == 0);
  assert(padded_width == 16 && padded_height == 32);
  for (auto file : {padded_path, padded_path + ".json", padded_path + ".run.json"}) std::filesystem::remove(file);
  auto rounded = scene;
  rounded.re_min = 0; rounded.re_max = 1.13; rounded.im_min = 0; rounded.im_max = 1;
  rounded.width = 1016; rounded.height = 900;
  assert(same_calculation(rounded, rounded));
  auto roots = polynomial_roots(Polynomial({1, 0, 0, 1}));
  assert(roots.size() == 3);
  for (auto z : roots) assert(Polynomial({1, 0, 0, 1}).eval(z).mag() < 1e-8);
  auto scaled = polynomial_roots(Polynomial({1e200, 0, 0, 1e200}));
  assert(scaled.size() == roots.size());
  for (size_t i = 0; i < roots.size(); ++i) assert((roots[i] - scaled[i]).mag() < 1e-8);
  auto zeros = polynomial_roots(Polynomial({0, 0, 0, 1}));
  assert(zeros.size() == 1 && zeros[0].mag() == 0);
  auto mixed = polynomial_roots(Polynomial({0, 0, -1, 1}));
  assert(mixed.size() == 2);
  scene.method = 0;
  scene.coeffs = {-1, 1};
  scene.coloring = 0;
  scene.color_scale = 4;
  auto image = render_scene(scene);
  auto samples = image.samples.data();
  for (size_t i = 0; i < image.samples.size(); ++i) assert(image.samples[i].converged && image.samples[i].iter_count == 1);
  assert(image.rgba[0] == 63 && image.rgba[1] == 0 && image.rgba[2] == 0);
  scene.inverted = true;
  assert(same_calculation(image.scene, scene));
  colorize(image, scene);
  assert(image.rgba[0] == 191 && image.samples.data() == samples);
  scene.inverted = false;
  scene.gradient_end = {0, 0, 1};
  colorize(image, scene);
  assert(image.rgba[0] == 0 && image.rgba[2] == 63);
  scene.color_scale = 1;
  scene.coloring = 1;
  scene.palette = 0;
  colorize(image, scene);
  assert(image.rgba[0] == 255 && std::abs(image.rgba[1] - 239) <= 1 && std::abs(image.rgba[2] - 208) <= 1);
  for (size_t palette = 0; palette < std::size(palette_names); ++palette) {
    scene.palette = palette;
    scene.gradient_start = {0.1f, 0.2f, 0.3f};
    scene.color_offset = 0.125;
    scene.basin_shading = false;
    save_scene(scene, path.string());
    auto restored = load_scene(path.string());
    assert(restored.palette == scene.palette && restored.gradient_start == scene.gradient_start &&
           restored.gradient_end == scene.gradient_end && restored.color_scale == scene.color_scale &&
           restored.color_offset == scene.color_offset && !restored.basin_shading);
    colorize(image, restored);
    assert(image.samples.data() == samples && image.samples[0].iter_count == 1);
  }
  scene.coloring = 2;
  colorize(image, scene);
  auto basin_color = image.rgba;
  scene.palette = 0;
  colorize(image, scene);
  assert(image.rgba != basin_color && image.roots_ready);
  auto bad_color = scene;
  bad_color.palette = 99;
  rejected = false;
  try { colorize(image, bad_color); } catch (const std::invalid_argument&) { rejected = true; }
  assert(rejected);
  auto png = path.string() + ".png";
  export_image(image, png);
  std::vector<unsigned char> bytes;
  unsigned width, height;
  assert(lodepng::decode(bytes, width, height, png) == 0);
  assert(width == 16 && height == 16 && bytes == image.rgba);
  bool cancelled = false;
  try { render_scene(scene, nullptr, [] { return true; }); }
  catch (const std::runtime_error&) { cancelled = true; }
  assert(cancelled);
  for (int mode : {1, 2}) {
    scene.mode = mode;
    scene.coloring = 1;
    scene.selected = {};
    auto image = render_scene(scene);
    auto orbit = trace_orbit(scene);
    assert(!orbit.empty() && image.rgba.size() == 1024);
  }
  for (int power : {2, 3, 5, 16}) {
    auto test = scene;
    test.mode = 1; test.power = power; test.width = 1; test.height = 1;
    test.re_min = 0; test.re_max = 1; test.im_min = 0; test.im_max = 1;
    test.selected = {0.5, 0.5};
    auto orbit = trace_orbit(test);
    std::complex<double> z{}, c{0.5, 0.5};
    int steps = 0;
    while (steps < test.max_iters && std::abs(z) <= 2) { z = std::pow(z, power) + c; ++steps; }
    assert(orbit.size() == static_cast<size_t>(steps + 1));
    assert(std::abs(std::complex<double>{orbit.back().re, orbit.back().im} - z) < 1e-8);
    auto rendered = render_scene(test);
    assert(rendered.samples[0].iter_count == steps);
    assert((rendered.samples[0].res - orbit.back()).mag() < 1e-12);
    auto changed_power = test; changed_power.power = power == 2 ? 3 : 2;
    assert(!same_calculation(test, changed_power));
    save_scene(test, path.string());
    assert(load_scene(path.string()).power == power);
    test.mode = 2; changed_power.mode = 2;
    assert(same_calculation(test, changed_power));
    assert(render_scene(test).rgba == render_scene(changed_power).rgba);
  }
  for (int power : {1, 17}) {
    auto test = scene; test.power = power;
    rejected = false;
    try { validate(test); } catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
  }
  scene.coloring = 0;
  save_scene(scene, path.string());
  std::ifstream saved(path);
  std::string legacy((std::istreambuf_iterator<char>(saved)), {});
  legacy.replace(legacy.find("\"version\": 3"), 12, "\"version\": 2");
  { std::ofstream out(path); out << legacy; }
  assert(load_scene(path.string()).power == 2);
  legacy.replace(legacy.find("\"version\": 2"), 12, "\"version\": 1");
  saved.close();
  { std::ofstream out(path); out << legacy; }
  assert(load_scene(path.string()).color_scale == scene.max_iters);
  legacy.replace(legacy.find("\"coloring\": \"gradient\""), 22, "\"coloring\": \"rgb\"");
  { std::ofstream out(path); out << legacy; }
  rejected = false;
  try { load_scene(path.string()); } catch (const std::invalid_argument&) { rejected = true; }
  assert(rejected);
  std::ofstream invalid(path);
  invalid << "{\"version\":99}";
  invalid.close();
  rejected = false;
  try { load_scene(path.string()); } catch (const std::exception&) { rejected = true; }
  assert(rejected);
  for (auto file : {path.string(), png, png + ".json", png + ".run.json"}) std::filesystem::remove(file);
}
