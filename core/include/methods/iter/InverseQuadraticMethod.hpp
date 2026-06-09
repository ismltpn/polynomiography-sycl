#pragma once

#include "Iteration.hpp"

namespace PolynomiographyCore {

class InverseQuadraticMethod {
 public:
  complex_t offset1{-0.1, 0};
  complex_t offset2{0.1, 0.1};

  template <typename F>
  inline bool advance(IterState& s, const F& f, complex_t value) const {
    auto a = f.eval(s.older);
    auto b = f.eval(s.previous);
    auto c = value;
    if (small(a - b, a.mag() + b.mag()) || small(a - c, a.mag() + c.mag()) ||
        small(b - c, b.mag() + c.mag())) return false;
    auto next = s.older * b * c / ((a - b) * (a - c)) +
                s.previous * a * c / ((b - a) * (b - c)) +
                s.val * a * b / ((c - a) * (c - b));
    s.older = s.previous;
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
