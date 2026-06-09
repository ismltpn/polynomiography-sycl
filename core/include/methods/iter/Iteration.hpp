#pragma once

#include "IterativeRootFinder.hpp"

namespace PolynomiographyCore {

struct IterState {
  complex_t val;
  complex_t previous;
  complex_t older;
};

inline bool finite(complex_t val) { return sycl::isfinite(val.re) && sycl::isfinite(val.im); }
inline bool small(complex_t val, double scale = 1) { return val.mag() <= 64 * 2.220446049250313e-16 * scale; }

template <typename F, typename S>
inline IterResult iterate(complex_t val, const F& f, int max_iters, double tol, const S& method,
                          complex_t offset1 = {-0.1, 0}, complex_t offset2 = {0.1, 0.1}) {
  IterState state{val, val + offset1, val + offset2};
  IterResult result{val, 0, false, false};
  for (;;) {
    auto value = f.eval(state.val);
    result.res = state.val;
    result.residual = value.mag();
    if (!finite(state.val) || !finite(value)) { result.status = IterStatus::Nonfinite; break; }
    if (result.residual < tol) { result.converged = true; result.status = IterStatus::Converged; break; }
    if (result.iter_count >= max_iters) { result.status = IterStatus::Limit; break; }
    auto old = state.val;
    if (!method.advance(state, f, value)) {
      result.local_extremum = true;
      result.status = IterStatus::Singular;
      break;
    }
    ++result.iter_count;
    if (state.val.re == old.re && state.val.im == old.im) {
      result.res = state.val;
      result.status = IterStatus::Stagnated;
      break;
    }
  }
  return result;
}

}  // namespace PolynomiographyCore
