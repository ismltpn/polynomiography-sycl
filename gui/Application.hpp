#pragma once

#include <glad/gl.h>
#include <GLFW/glfw3.h>
#include <string>
#include "FractalEngine.hpp"
#include "GLRenderer.hpp"

namespace PolynomiographyGUI {
using PolynomiographyCore::FractalEngine;

class Application {
 public:
  Application(int w, int h, std::string title);
  ~Application();

  void run();

  void set_content(std::string content);

 private:
  GLFWwindow* m_window = nullptr;
  GLRenderer renderer;
  FractalEngine engine;

  std::string content = "";
};

}  // namespace PolynomiographyGUI
