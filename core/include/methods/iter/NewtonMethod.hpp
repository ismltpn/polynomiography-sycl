#pragma once

#include "Complex.hpp"
#include "methods/iter/IterativeRootFinder.hpp"

namespace PolynomiographyCore {

class NewtonMethod {
 public:
  template <typename F>
  inline IterResult solve(complex_t val, const F& f, int max_iters, double tol) const {
    auto iter_count = 0;
    auto converged = false;
    auto local_extremum = false;

    for (int step = 0; step < max_iters; ++step) {
      auto f_res = f.eval(val);
      if (f_res.mag() < tol) {
        converged = true;
        break;
      }
      auto deriv_res = f.eval_derive(val);
      if (deriv_res.mag() < 1e-12) {
        local_extremum = true;
        break;
      }
      auto newton_res = val - f_res / deriv_res;
      val = newton_res;
      ++iter_count;
    }
    converged = converged || f.eval(val).mag() < tol;
    return {val, iter_count, converged, local_extremum};
  }
};
}  // namespace PolynomiographyCore
