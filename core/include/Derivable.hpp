#pragma once
#include <concepts>

namespace PolynomiographyCore {

template <typename T>
concept IDerivable = requires(const T& obj, complex_t x) {
  { obj.eval(x) } -> std::convertible_to<complex_t>;
  { obj.eval_derive(x) } -> std::convertible_to<complex_t>;
};
}  // namespace PolynomiographyCore
