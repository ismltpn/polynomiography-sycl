#pragma once
#include <concepts>
#include "Complex.hpp"

namespace PolynomiographyCore {

enum class IterStatus { Converged, Singular, Stagnated, Nonfinite, Limit, Escaped };

struct IterResult {
  complex_t res;
  int iter_count;
  bool converged;
  bool local_extremum;
  double residual = 0;
  IterStatus status = IterStatus::Limit;
};

template <typename T, typename F>
concept IterativeRootFinder = requires(const T& obj, complex_t val, const F& f, int max_iters, double tol) {
  { obj.solve(val, f, max_iters, tol) } -> std::convertible_to<IterResult>;
};

}  // namespace PolynomiographyCore
