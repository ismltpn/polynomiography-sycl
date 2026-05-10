#pragma once

#include "Iteration.hpp"

namespace PolynomiographyCore {

class SteffensenMethod {
 public:
  template <typename F>
  inline bool advance(IterState& s, const F& f) const {
    auto value = f.eval(s.val);
    auto shifted = f.eval(s.val + value);
    auto denominator = shifted - value;
    if (small(denominator, shifted.mag() + value.mag())) return false;
    s.val = s.val - value * value / denominator;
    return true;
  }

  template <typename F>
  inline IterResult solve(complex_t val, const F& f, int max_iters, double tol) const {
    return iterate(val, f, max_iters, tol, *this);
  }
};

}  // namespace PolynomiographyCore
