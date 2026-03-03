#pragma once

#include <glad/gl.h>
//
#include <GLFW/glfw3.h>
#include <string>
#include "FractalEngine.hpp"
#include "GLRenderer.hpp"
#include "math/Polynomial.hpp"
#include "methods/iter/NewtonMethod.hpp"

namespace PolynomiographyGUI {

using PolynomiographyCore::FractalEngine;
using PolynomiographyCore::NewtonMethod;
using PolynomiographyCore::Polynomial;
using FractalFunction = std::variant<Polynomial>;
using FractalSolver = std::variant<NewtonMethod>;

class Application {
 public:
  Application(int w, int h, std::string title);
  ~Application();

  void run();

 private:
  void process_frame();

  GLFWwindow* m_window = nullptr;
  GLRenderer renderer;
  FractalEngine engine;

  FractalFunction f;
  FractalSolver solver;
};

}  // namespace PolynomiographyGUI
