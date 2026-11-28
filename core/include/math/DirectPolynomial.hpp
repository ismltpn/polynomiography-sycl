#pragma once

#include "Polynomial.hpp"

namespace PolynomiographyCore {

class DirectPolynomial : public Polynomial {
 public:
  using Polynomial::Polynomial;
  explicit DirectPolynomial(const Polynomial& p) : Polynomial(p) {}

  inline complex_t eval(complex_t x) const {
    complex_t value{coeffs[0]}, power{1};
    for (int i = 1; i <= degree; ++i) { power = power * x; value = value + power * coeffs[i]; }
    return value;
  }

  inline complex_t eval_derive(complex_t x) const {
    if (degree == 0) return {};
    complex_t value{coeffs[1]}, power{1};
    for (int i = 2; i <= degree; ++i) { power = power * x; value = value + power * (i * coeffs[i]); }
    return value;
  }

  inline complex_t eval_second(complex_t x) const {
    if (degree < 2) return {};
    complex_t value{2 * coeffs[2]}, power{1};
    for (int i = 3; i <= degree; ++i) { power = power * x; value = value + power * (i * (i - 1) * coeffs[i]); }
    return value;
  }
};

}  // namespace PolynomiographyCore
