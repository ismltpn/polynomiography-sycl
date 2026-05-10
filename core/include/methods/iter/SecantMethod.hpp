#pragma once

#include "Iteration.hpp"

namespace PolynomiographyCore {

class SecantMethod {
 public:
  complex_t offset1{-0.1, 0};
  complex_t offset2{0.1, 0.1};

  template <typename F>
  inline bool advance(IterState& s, const F& f) const {
    auto value = f.eval(s.val);
    auto previous = f.eval(s.previous);
    auto denominator = value - previous;
    if (small(denominator, value.mag() + previous.mag())) return false;
    auto next = s.val - value * (s.val - s.previous) / denominator;
    s.previous = s.val;
    s.val = next;
    return true;
  }

  template <typename F>
  inline IterResult solve(complex_t val, const F& f, int max_iters, double tol) const {
    return iterate(val, f, max_iters, tol, *this, offset1, offset2);
  }
};

}  // namespace PolynomiographyCore
