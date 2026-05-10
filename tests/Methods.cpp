#include <cassert>
#include <vector>
#include "math/Polynomial.hpp"
#include "methods/iter/NewtonMethod.hpp"
#include "methods/iter/HalleyMethod.hpp"
#include "methods/iter/SecantMethod.hpp"
#include "methods/iter/SteffensenMethod.hpp"
#include "methods/iter/MullerMethod.hpp"
#include "methods/iter/InverseQuadraticMethod.hpp"

using namespace PolynomiographyCore;

template <typename S>
void check(const S& method) {
  Polynomial polynomial({-1, 0, 1});
  auto result = method.solve({1.7, 0.2}, polynomial, 128, 1e-9);
  assert(result.converged && polynomial.eval(result.res).mag() < 1e-9);
  assert(result.iter_count > 0 && result.iter_count <= 128);
  auto root = method.solve({1, 0}, polynomial, 16, 1e-9);
  assert(root.converged && root.iter_count == 0);
  auto limit = method.solve({2, 0}, polynomial, 0, 1e-9);
  assert(!limit.converged && limit.status == IterStatus::Limit);
}

int main() {
  check(NewtonMethod{});
  check(HalleyMethod{});
  check(SecantMethod{});
  check(SteffensenMethod{});
  check(MullerMethod{});
  check(InverseQuadraticMethod{});
  auto square = Polynomial({0, 0, 1});
  assert(NewtonMethod{}.solve({}, square, 64, 1e-9).converged);
  auto linear = Polynomial({-1, 1});
  assert(NewtonMethod{}.solve({2}, linear, 1, 1e-9).converged);
  auto stalled = HalleyMethod{}.solve({}, Polynomial({-1, 0, 1}), 64, 1e-9);
  assert(!stalled.converged && stalled.status == IterStatus::Stagnated);
  auto repeated = InverseQuadraticMethod{};
  repeated.offset1 = {-0.1, 0};
  repeated.offset2 = {0.1, 0};
  assert(repeated.solve({}, Polynomial({-1, 0, 1}), 64, 1e-9).status == IterStatus::Singular);
  assert((complex_t{1e200} / complex_t{1e200}).re == 1);
  auto normalized = Polynomial({1, 2, 0, 0});
  assert(normalized.degree == 1 && normalized.eval_second({3}).mag() == 0);
  for (auto coefficients : {std::vector<double>{}, std::vector<double>(129, 1)}) {
    bool rejected = false;
    try { Polynomial invalid(coefficients); } catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
  }
}
