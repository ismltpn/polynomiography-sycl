#pragma once

namespace PolynomiographyCore {
class FractalEngine {
 public:
  explicit FractalEngine(int w, int h);
  ~FractalEngine() = default;

 private:
  int w;
  int h;
};
}  // namespace PolynomiographyCore
