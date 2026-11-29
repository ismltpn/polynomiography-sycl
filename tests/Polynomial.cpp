#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <iostream>
#include <random>
#include "math/DirectPolynomial.hpp"

using namespace PolynomiographyCore;

static std::complex<long double> reference(const std::vector<double>& coefficients, complex_t point, int order) {
  std::complex<long double> value{}, z{point.re, point.im};
  for (size_t i = order; i < coefficients.size(); ++i) {
    long double coefficient = coefficients[i];
    for (int j = 0; j < order; ++j) coefficient *= i - j;
    value += coefficient * std::pow(z, static_cast<int>(i) - order);
  }
  return value;
}

int main() {
  std::mt19937 generator(173);
  std::uniform_real_distribution<double> coefficient(-2, 2), coordinate(-0.7, 0.7);
  size_t checks = 0;
  long double max_error = 0;
  for (int degree : {0, 1, 2, 3, 8, 16, 32, 64, MAX_POLYNOMIAL_DEGREE}) {
    for (int example = 0; example < 12; ++example) {
      std::vector<double> coefficients(degree + 1);
      for (auto& value : coefficients) value = coefficient(generator);
      if (example == 0) std::fill(coefficients.begin(), coefficients.end(), 0);
      if (example == 1) {
        std::fill(coefficients.begin(), coefficients.end(), 0);
        coefficients.back() = 1;
      }
      if (example == 2) coefficients.push_back(0);
      if (coefficients.size() > MAX_POLYNOMIAL_DEGREE + 1) coefficients.pop_back();
      Polynomial horner(coefficients);
      DirectPolynomial direct(horner);
      for (int sample = 0; sample < 36; ++sample) {
        complex_t z = sample == 0 ? complex_t{} : sample == 1 ? complex_t{1} :
            sample == 2 ? complex_t{-1} : sample == 3 ? complex_t{0, 1} :
            complex_t{coordinate(generator), coordinate(generator)};
        std::array<complex_t, 3> values{horner.eval(z), horner.eval_derive(z), horner.eval_second(z)};
        std::array<complex_t, 3> sums{direct.eval(z), direct.eval_derive(z), direct.eval_second(z)};
        for (int order = 0; order < 3; ++order) {
          auto expected = reference(coefficients, z, order);
          for (auto actual : {values[order], sums[order]}) {
            auto error = std::abs(std::complex<long double>{actual.re, actual.im} - expected) / (1 + std::abs(expected));
            if (!std::isfinite(error) || error > 2e-11L) {
              std::cerr << "Polynomial check failed: degree=" << degree << " example=" << example
                        << " sample=" << sample << " derivative=" << order << " error=" << error << '\n';
              return 1;
            }
            max_error = std::max(max_error, error);
            ++checks;
          }
        }
      }
    }
  }
  std::cout << checks << " polynomial checks passed against independent long-double power sums; max error "
            << max_error << '\n';
}
