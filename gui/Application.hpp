#pragma once

#include <GLFW/glfw3.h>
#include <string>

namespace PolynomiographyGUI {

class Application {
 public:
  Application(int w, int h, std::string title);
  ~Application();

  void run();

  void set_content(std::string content);

 private:
  GLFWwindow* m_window;

  std::string content = "";
};

}  // namespace PolynomiographyGUI
