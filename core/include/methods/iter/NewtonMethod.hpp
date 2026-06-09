#pragma once

#include "Iteration.hpp"

namespace PolynomiographyCore {

class NewtonMethod {
 public:
  template <typename F>
  inline bool advance(IterState& s, const F& f, complex_t value) const {
    auto derivative = f.eval_derive(s.val);
    if (small(derivative)) return false;
    s.val = s.val - value / derivative;
    return true;
  }

  template <typename F>
  inline IterResult solve(complex_t val, const F& f, int max_iters, double tol) const {
    return iterate(val, f, max_iters, tol, *this);
  }
};

}  // namespace PolynomiographyCore
