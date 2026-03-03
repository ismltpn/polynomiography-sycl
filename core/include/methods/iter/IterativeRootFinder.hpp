#pragma once
#include <concepts>
#include "Complex.hpp"

namespace PolynomiographyCore {

struct IterResult {
  complex_t res;
  int iter_count;
  bool converged;
  bool local_extremum;
};

template <typename T, typename F>
concept IterativeRootFinder = requires(const T& obj, complex_t val, const F& f, int max_iters, double tol) {
  { obj.solve(val, f, max_iters, tol) } -> std::convertible_to<IterResult>;
};

}  // namespace PolynomiographyCore
