#pragma once

#include <stddef.h>
#include <vector>
#include <stdexcept>
#include <sycl/sycl.hpp>
#include "Complex.hpp"

namespace PolynomiographyCore {

#define MAX_POLYNOMIAL_DEGREE 127

class Polynomial {
 public:
  int degree;
  double coeffs[MAX_POLYNOMIAL_DEGREE + 1]{};

  Polynomial(const std::vector<double>& input_coeffs) {
    if (input_coeffs.empty() || input_coeffs.size() > MAX_POLYNOMIAL_DEGREE + 1) {
      throw std::invalid_argument("Invalid polynomial coefficient count");
    }
    for (double c : input_coeffs) {
      if (!sycl::isfinite(c)) { throw std::invalid_argument("Nonfinite polynomial coefficient"); }
    }
    degree = input_coeffs.size() - 1;
    while (degree > 0 && input_coeffs[degree] == 0) --degree;
    for (int i = 0; i <= degree; ++i) { coeffs[i] = input_coeffs[i]; }
  }

  inline complex_t eval(complex_t x) const {
    if (degree < 0) { return {0, 0}; }
    complex_t val{coeffs[degree], 0.0};
    for (int i = degree - 1; i >= 0; --i) { val = val * x + coeffs[i]; }
    return val;
  }

  inline complex_t eval_derive(complex_t x) const {
    if (degree == 0) return {0.0, 0.0};
    complex_t d_val{degree * coeffs[degree], 0.0};
    for (int i = degree - 1; i >= 1; --i) { d_val = d_val * x + (i * coeffs[i]); }
    return d_val;
  }
  inline complex_t eval_second(complex_t x) const {
    if (degree < 2) return {};
    complex_t val{degree * (degree - 1) * coeffs[degree]};
    for (int i = degree - 1; i >= 2; --i) { val = val * x + i * (i - 1) * coeffs[i]; }
    return val;
  }
};

}  // namespace PolynomiographyCore
