#include "Scene.hpp"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <Eigen/Eigenvalues>
#include "json.hpp"

namespace PolynomiographyCore {

static const char* methods[] = {"newton", "halley", "secant", "steffensen", "muller", "inverse_quadratic"};
static const char* modes[] = {"root", "mandelbrot", "julia"};
static const char* colors[] = {"gradient", "palette", "basins"};
static const char* palettes[] = {"ember", "ocean", "cyclic", "grayscale", "aurora", "copper_jade",
                                "twilight", "forest", "neon", "ice_fire"};

FractalSolver make_solver(const SceneConfig& scene) {
  switch (scene.method) {
    case 0: return NewtonMethod{};
    case 1: return HalleyMethod{};
    case 2: return SecantMethod{scene.offset1, scene.offset2};
    case 3: return SteffensenMethod{};
    case 4: return MullerMethod{scene.offset1, scene.offset2};
    case 5: return InverseQuadraticMethod{scene.offset1, scene.offset2};
    default: throw std::invalid_argument("Invalid method");
  }
}

void validate(const SceneConfig& s) {
  if (s.mode < 0 || s.mode > 2 || s.method < 0 || s.method > 5 || s.coloring < 0 || s.coloring > 2 ||
      s.palette < 0 || s.palette >= std::size(palettes)) {
    throw std::invalid_argument("Invalid scene selection");
  }
  if (s.power < 2 || s.power > 16) throw std::invalid_argument("Power must be 2..16");
  if (s.mode != 0 && s.coloring > 1) throw std::invalid_argument("Escape modes use gradient or palette coloring");
  Polynomial polynomial(s.coeffs);
  if (s.mode == 0 && polynomial.degree == 0) { throw std::invalid_argument("A root-finding polynomial needs degree >= 1"); }
  if (s.max_iters < 1 || s.max_iters > 1024 || !std::isfinite(s.tolerance) || s.tolerance <= 0 || s.tolerance > 1) {
    throw std::invalid_argument("Iterations must be 1..1024; tolerance must be finite and in (0, 1]");
  }
  if (!(s.re_min < s.re_max && s.im_min < s.im_max) || !std::isfinite(s.re_max - s.re_min) ||
      !std::isfinite(s.im_max - s.im_min) || !finite(s.offset1) || !finite(s.offset2) || !finite(s.julia) ||
      !finite(s.selected)) { throw std::invalid_argument("Invalid coordinates"); }
  if (s.mode == 0 && (s.method == 2 || s.method == 4 || s.method == 5) &&
      (small(s.offset1) || small(s.offset2) || small(s.offset1 - s.offset2))) {
    throw std::invalid_argument("Initial guesses must be distinct");
  }
  if (s.width < 1 || s.height < 1 || s.width > 8192 || s.height > 8192 ||
      static_cast<size_t>(s.width) * s.height > 16777216) {
    throw std::invalid_argument("Image limit is 8192 per side and 16 million pixels");
  }
  if (!std::isfinite(s.color_scale) || s.color_scale <= 0 || s.color_scale > 4096 ||
      !std::isfinite(s.color_offset) || std::abs(s.color_offset) > 1) {
    throw std::invalid_argument("Color scale must be in (0, 4096] and offset in [-1, 1]");
  }
  for (auto color : {s.gradient_start, s.gradient_end}) {
    for (float value : color) {
      if (!std::isfinite(value) || value < 0 || value > 1) throw std::invalid_argument("Invalid gradient color");
    }
  }
}

static nlohmann::json point(complex_t value) { return {value.re, value.im}; }
static complex_t read_point(const nlohmann::json& value) {
  if (!value.is_array() || value.size() != 2) { throw std::invalid_argument("Expected two coordinates"); }
  return {value.at(0).get<double>(), value.at(1).get<double>()};
}

template <size_t N>
static int selection(const nlohmann::json& value, const char* const (&names)[N]) {
  auto text = value.get<std::string>();
  for (size_t i = 0; i < N; ++i) { if (text == names[i]) return i; }
  throw std::invalid_argument("Unknown selection: " + text);
}

void save_scene(const SceneConfig& s, const std::string& path) {
  validate(s);
  nlohmann::json j = {{"version", 3}, {"mode", modes[s.mode]}, {"method", methods[s.method]}, {"power", s.power},
      {"coefficients", s.coeffs}, {"iterations", s.max_iters}, {"tolerance", s.tolerance},
      {"offsets", {point(s.offset1), point(s.offset2)}}, {"bounds", {s.re_min, s.re_max, s.im_min, s.im_max}},
      {"coloring", colors[s.coloring]}, {"palette", palettes[s.palette]}, {"inverted", s.inverted},
      {"gradient_start", s.gradient_start}, {"gradient_end", s.gradient_end},
      {"color_scale", s.color_scale}, {"color_offset", s.color_offset}, {"basin_shading", s.basin_shading},
      {"julia", point(s.julia)}, {"selected", point(s.selected)},
      {"width", s.width}, {"height", s.height}};
  auto temporary = path + ".tmp";
  std::ofstream out(temporary);
  out << j.dump(2) << '\n';
  out.close();
  if (!out) { throw std::runtime_error("Cannot write scene: " + path); }
  std::filesystem::rename(temporary, path);
}

SceneConfig load_scene(const std::string& path) {
  std::ifstream in(path);
  if (!in) { throw std::runtime_error("Cannot open scene: " + path); }
  if (std::filesystem::file_size(path) > 1024 * 1024) throw std::invalid_argument("Scene file exceeds 1 MiB");
  auto j = nlohmann::json::parse(in);
  auto integer = [](const nlohmann::json& value) {
    if (!value.is_number_integer()) throw std::invalid_argument("Expected an integer");
    return value.get<int>();
  };
  int version = integer(j.at("version"));
  if (version < 1 || version > 3) { throw std::invalid_argument("Unsupported scene version"); }
  if (j.at("coloring") == "rgb") {
    throw std::invalid_argument("Independent RGB scenes need conversion to a gradient with one iteration limit and tolerance");
  }
  SceneConfig s;
  s.mode = selection(j.at("mode"), modes);
  s.method = selection(j.at("method"), methods);
  if (version == 3) s.power = integer(j.at("power"));
  s.coeffs = j.at("coefficients").get<std::vector<double>>();
  s.max_iters = integer(j.at("iterations"));
  s.tolerance = j.at("tolerance");
  s.offset1 = read_point(j.at("offsets").at(0));
  s.offset2 = read_point(j.at("offsets").at(1));
  auto bounds = j.at("bounds").get<std::array<double, 4>>();
  s.re_min = bounds[0]; s.re_max = bounds[1]; s.im_min = bounds[2]; s.im_max = bounds[3];
  s.coloring = selection(j.at("coloring"), colors);
  s.palette = selection(j.at("palette"), palettes);
  s.inverted = j.at("inverted");
  s.julia = read_point(j.at("julia"));
  s.selected = read_point(j.at("selected"));
  s.width = integer(j.at("width")); s.height = integer(j.at("height"));
  if (version >= 2) {
    s.gradient_start = j.at("gradient_start").get<std::array<float, 3>>();
    s.gradient_end = j.at("gradient_end").get<std::array<float, 3>>();
    s.color_scale = j.at("color_scale"); s.color_offset = j.at("color_offset");
    s.basin_shading = j.at("basin_shading");
  } else {
    s.color_scale = s.max_iters;
  }
  validate(s);
  return s;
}

std::vector<complex_t> polynomial_roots(const Polynomial& p) {
  int n = p.degree;
  if (n < 1) return {};
  if (p.coeffs[0] == 0) {
    int zeros = 0;
    while (zeros < n && p.coeffs[zeros] == 0) ++zeros;
    auto roots = polynomial_roots(Polynomial(std::vector<double>(p.coeffs + zeros, p.coeffs + n + 1)));
    roots.push_back({});
    std::sort(roots.begin(), roots.end(), [](auto a, auto b) { return a.re == b.re ? a.im < b.im : a.re < b.re; });
    return roots;
  }
  double log_scale = -std::numeric_limits<double>::infinity();
  for (int i = 0; i < n; ++i) {
    if (p.coeffs[i] != 0) {
      log_scale = std::max(log_scale, (std::log(std::abs(p.coeffs[i])) - std::log(std::abs(p.coeffs[n]))) / (n - i));
    }
  }
  double scale = std::exp(log_scale);
  if (!std::isfinite(scale) || scale == 0) return {};
  Eigen::MatrixXd matrix = Eigen::MatrixXd::Zero(n, n);
  for (int i = 1; i < n; ++i) matrix(i, i - 1) = 1;
  for (int i = 0; i < n; ++i) {
    if (p.coeffs[i] != 0) {
      double ratio = std::exp(std::log(std::abs(p.coeffs[i])) - std::log(std::abs(p.coeffs[n])) - (n - i) * log_scale);
      matrix(i, n - 1) = -std::copysign(ratio, p.coeffs[i] * std::copysign(1.0, p.coeffs[n]));
    }
  }
  if (!matrix.allFinite()) return {};
  Eigen::EigenSolver<Eigen::MatrixXd> solver;
  solver.setMaxIterations(100 * n);
  solver.compute(matrix, false);
  if (solver.info() != Eigen::Success) return {};
  std::vector<complex_t> roots;
  double coefficient_scale = 0;
  for (int i = 0; i <= n; ++i) coefficient_scale = std::max(coefficient_scale, std::abs(p.coeffs[i]));
  for (auto value : solver.eigenvalues()) {
    complex_t z{value.real() * scale, value.imag() * scale};
    complex_t residual{p.coeffs[n] / coefficient_scale};
    double norm = std::abs(p.coeffs[n] / coefficient_scale);
    for (int i = n - 1; i >= 0; --i) {
      residual = residual * z + p.coeffs[i] / coefficient_scale;
      norm = norm * z.mag() + std::abs(p.coeffs[i] / coefficient_scale);
    }
    if (finite(z) && finite(residual) && std::isfinite(norm) && residual.mag() <= 1e-7 * norm) roots.push_back(z);
  }
  std::sort(roots.begin(), roots.end(), [](auto a, auto b) { return a.re == b.re ? a.im < b.im : a.re < b.re; });
  return roots;
}

std::vector<complex_t> trace_orbit(const SceneConfig& scene) {
  validate(scene);
  Polynomial polynomial(scene.coeffs);
  std::vector<complex_t> points{scene.selected};
  if (scene.mode != 0) {
    auto c = scene.mode == 1 ? scene.selected : scene.julia;
    auto z = scene.mode == 1 ? complex_t{} : scene.selected;
    points[0] = z;
    double radius = std::max(2.0, c.mag());
    for (int i = 0; i < scene.max_iters && finite(z) && z.mag() <= radius; ++i) {
      z = pow(z, scene.mode == 1 ? scene.power : 2) + c;
      points.push_back(z);
    }
    return points;
  }
  int limit = scene.max_iters;
  double tol = scene.tolerance;
  std::visit([&](const auto& method) {
    IterState s{scene.selected, scene.selected + scene.offset1, scene.selected + scene.offset2};
    for (int i = 0; i < limit; ++i) {
      auto value = polynomial.eval(s.val);
      if (!finite(s.val) || !finite(value) || value.mag() < tol) break;
      auto old = s.val;
      if (!method.advance(s, polynomial, value)) break;
      points.push_back(s.val);
      if (s.val.re == old.re && s.val.im == old.im) break;
    }
  }, make_solver(scene));
  return points;
}

}  // namespace PolynomiographyCore
