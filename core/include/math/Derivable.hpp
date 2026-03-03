#pragma once
#include <concepts>
#include "Complex.hpp"
namespace PolynomiographyCore {

template <typename T>
concept Derivable = requires(const T& obj, complex_t x) {
  { obj.eval(x) } -> std::convertible_to<complex_t>;
  { obj.eval_derive(x) } -> std::convertible_to<complex_t>;
};
}  // namespace PolynomiographyCore
