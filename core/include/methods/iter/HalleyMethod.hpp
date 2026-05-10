#pragma once

#include "Iteration.hpp"

namespace PolynomiographyCore {

class HalleyMethod {
 public:
  template <typename F>
  inline bool advance(IterState& s, const F& f) const {
    auto value = f.eval(s.val);
    auto derivative = f.eval_derive(s.val);
    auto a = derivative * derivative * 2;
    auto b = value * f.eval_second(s.val);
    auto denominator = a - b;
    if (small(denominator, a.mag() + b.mag())) return false;
    s.val = s.val - value * derivative * 2 / denominator;
    return true;
  }

  template <typename F>
  inline IterResult solve(complex_t val, const F& f, int max_iters, double tol) const {
    return iterate(val, f, max_iters, tol, *this);
  }
};

}  // namespace PolynomiographyCore
