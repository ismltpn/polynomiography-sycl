#pragma once

#include <array>
#include <string>
#include <variant>
#include <vector>
#include "math/Polynomial.hpp"
#include "methods/iter/NewtonMethod.hpp"
#include "methods/iter/HalleyMethod.hpp"
#include "methods/iter/SecantMethod.hpp"
#include "methods/iter/SteffensenMethod.hpp"
#include "methods/iter/MullerMethod.hpp"
#include "methods/iter/InverseQuadraticMethod.hpp"

namespace PolynomiographyCore {

using FractalSolver = std::variant<NewtonMethod, HalleyMethod, SecantMethod, SteffensenMethod, MullerMethod,
                                   InverseQuadraticMethod>;

struct SceneConfig {
  int mode = 0;
  int method = 0;
  int power = 2;
  std::vector<double> coeffs{1, 0, 0, 1};
  int max_iters = 64;
  double tolerance = 0.001;
  complex_t offset1{-0.1, 0};
  complex_t offset2{0.1, 0.1};
  double re_min = -2;
  double re_max = 2;
  double im_min = -2;
  double im_max = 2;
  int coloring = 0;
  int palette = 0;
  bool inverted = false;
  std::array<float, 3> gradient_start{0, 0, 0};
  std::array<float, 3> gradient_end{1, 0, 0};
  double color_scale = max_iters;
  double color_offset = 0;
  bool basin_shading = true;
  complex_t julia{-0.8, 0.156};
  complex_t selected{0.5, 0.5};
  int width = 1024;
  int height = 1024;
};

inline const char* method_names[] = {"Newton", "Halley", "Secant", "Steffensen", "Muller", "Inverse quadratic"};
inline const char* mode_names[] = {"Root finding", "Mandelbrot", "Julia"};
inline const char* coloring_names[] = {"Gradient", "Palette", "Root basins"};
inline const char* palette_names[] = {"Ember", "Ocean", "Cyclic", "Grayscale", "Aurora", "Copper & Jade",
                                     "Twilight", "Forest", "Neon", "Ice & Fire"};

FractalSolver make_solver(const SceneConfig& scene);
void validate(const SceneConfig& scene);
void save_scene(const SceneConfig& scene, const std::string& path);
SceneConfig load_scene(const std::string& path);
std::vector<complex_t> polynomial_roots(const Polynomial& polynomial);
std::vector<complex_t> trace_orbit(const SceneConfig& scene);

}  // namespace PolynomiographyCore
