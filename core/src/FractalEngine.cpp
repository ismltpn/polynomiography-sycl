#include "FractalEngine.hpp"

#include <print>

namespace PolynomiographyCore {

FractalEngine::FractalEngine(int w, int h) {
  this->w = w;
  this->h = h;
  std::println("Fractal Engine: Initialized with {}x{} resolution", w, h);
}

}  // namespace PolynomiographyCore