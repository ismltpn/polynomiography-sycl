#pragma once

#include <glad/gl.h>
//
#include <GLFW/glfw3.h>
#include <string>
#include "FractalEngine.hpp"
#include "GLRenderer.hpp"

namespace PolynomiographyGUI {

using PolynomiographyCore::FractalEngine;
using FractalFunction = std::variant<Polynomial>;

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
};

}  // namespace PolynomiographyGUI
