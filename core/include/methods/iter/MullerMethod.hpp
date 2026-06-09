#pragma once

#include "Iteration.hpp"

namespace PolynomiographyCore {

class MullerMethod {
 public:
  complex_t offset1{-0.1, 0};
  complex_t offset2{0.1, 0.1};

  template <typename F>
  inline bool advance(IterState& s, const F& f, complex_t value) const {
    auto h1 = s.previous - s.older;
    auto h2 = s.val - s.previous;
    if (small(h1) || small(h2) || small(h1 + h2)) return false;
    auto f0 = f.eval(s.older);
    auto f1 = f.eval(s.previous);
    auto f2 = value;
    auto d1 = (f1 - f0) / h1;
    auto d2 = (f2 - f1) / h2;
    auto a = (d2 - d1) / (h1 + h2);
    auto b = d2 + h2 * a;
    auto radical = sqrt(b * b - a * f2 * 4);
    auto plus = b + radical;
    auto minus = b - radical;
    auto denominator = plus.mag() >= minus.mag() ? plus : minus;
    if (small(denominator, b.mag() + radical.mag())) return false;
    auto next = s.val - f2 * 2 / denominator;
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
