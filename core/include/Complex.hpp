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
  constexpr Complex operator-(const Complex& o) const { return {re - o.re, im - o.im}; }
  constexpr Complex operator*(const Complex& o) const { return {re * o.re - im * o.im, re * o.im + im * o.re}; }
  constexpr Complex operator/(const Complex& o) const {
    T denom = o.re * o.re + o.im * o.im;
    return {(re * o.re + im * o.im) / denom, (im * o.re - re * o.im) / denom};
  }
  inline T mag() const { return sycl::hypot(re, im); }
  inline T arg() const { return sycl::atan2(im, re); }
  constexpr Complex conj() const { return {re, -im}; }
};

using complex_t = Complex<double>;
}  // namespace PolynomiographyCore