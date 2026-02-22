#pragma once

#include <stddef.h>
#include <Complex.hpp>
#include <sycl/sycl.hpp>

namespace PolynomiographyCore {
class Polynomial {
 public:
  const double* coeffs;
  int degree;

  Polynomial(const double* c, int d) : coeffs(c), degree(d) {}

  inline complex_t eval(complex_t x) const {
    if (degree < 0 || coeffs == nullptr) { return {0, 0}; }
    complex_t val{coeffs[degree], 0.0};
    for (int i = degree - 1; i >= 0; --i) { val = val * x + coeffs[i]; }
    return val;
  }

  inline Polynomial derive(double* result_buffer) const {
    if (degree <= 0) { return Polynomial(nullptr, 0); }
    for (int i = 1; i <= degree; ++i) { result_buffer[i - 1] = i * coeffs[i]; }
    return Polynomial(result_buffer, degree - 1);
  }

  inline complex_t eval_derive(complex_t x) const {
    if (degree == 0) return {0.0, 0.0};
    complex_t d_val{degree * coeffs[degree], 0.0};
    for (int i = degree - 1; i >= 1; --i) { d_val = d_val * x + (i * coeffs[i]); }
    return d_val;
  }
};

}  // namespace PolynomiographyCore
