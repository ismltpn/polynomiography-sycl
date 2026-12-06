#pragma once

#include <stddef.h>

#include <sycl/sycl.hpp>

namespace PolynomiographyCore {

template <typename T>
struct Complex {
  T re;
  T im;

  constexpr Complex() : re(0), im(0) {}
  constexpr Complex(T r, T i = 0) : re(r), im(i) {}
  constexpr Complex operator+(const Complex& o) const { return {re + o.re, im + o.im}; }
  constexpr Complex operator-() const { return {-re, -im}; }
  constexpr Complex operator-(const Complex& o) const { return {re - o.re, im - o.im}; }
  constexpr Complex operator*(const Complex& o) const { return {re * o.re - im * o.im, re * o.im + im * o.re}; }
  constexpr Complex operator/(const Complex& o) const {
    if (sycl::fabs(o.re) >= sycl::fabs(o.im)) {
      T ratio = o.im / o.re;
      T denom = o.re + o.im * ratio;
      return {(re + im * ratio) / denom, (im - re * ratio) / denom};
    }
    T ratio = o.re / o.im;
    T denom = o.im + o.re * ratio;
    return {(re * ratio + im) / denom, (im * ratio - re) / denom};
  }
  inline T mag() const { return sycl::hypot(re, im); }
  inline T arg() const { return sycl::atan2(im, re); }
  constexpr Complex conj() const { return {re, -im}; }
};

using complex_t = Complex<double>;

inline complex_t pow(complex_t z, unsigned power) {
  if (!power) return {1};
  auto value = z;
  for (unsigned i = 1; i < power; ++i) value = value * z;
  return value;
}

inline complex_t sqrt(complex_t z) {
  double re = sycl::sqrt(sycl::fmax(0.0, (z.mag() + z.re) * 0.5));
  double im = sycl::sqrt(sycl::fmax(0.0, (z.mag() - z.re) * 0.5));
  return {re, sycl::copysign(im, z.im)};
}
}  // namespace PolynomiographyCore