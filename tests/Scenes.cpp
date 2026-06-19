#include <cassert>
#include <filesystem>
#include <fstream>
#include "Render.hpp"
#include "lodepng.h"

using namespace PolynomiographyCore;

int main() {
  SceneConfig scene;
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
  for (int method = 0; method < 6; ++method) {
    scene.method = method;
    auto image = render_scene(scene);
    assert(image.rgba.size() == 16 * 16 * 4);
    assert(image.rgba[3] == 255);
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
  scene.coloring = 3;
  scene.channels[1].enabled = false;
  scene.channels[2].max_iters = 17;
  auto rgb = render_scene(scene);
  for (size_t i = 0; i < rgb.rgba.size(); i += 4) assert(rgb.rgba[i + 1] == 0);
  auto png = path.string() + ".png";
  export_image(rgb, png);
  std::vector<unsigned char> bytes;
  unsigned width, height;
  assert(lodepng::decode(bytes, width, height, png) == 0);
  assert(width == 16 && height == 16 && bytes == rgb.rgba);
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
  std::ofstream invalid(path);
  invalid << "{\"version\":2}";
  invalid.close();
  rejected = false;
  try { load_scene(path.string()); } catch (const std::exception&) { rejected = true; }
  assert(rejected);
  for (auto file : {path.string(), png, png + ".json", png + ".run.json"}) std::filesystem::remove(file);
}
