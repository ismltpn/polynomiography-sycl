#include "Application.hpp"

#include <GLFW/glfw3.h>
#include <glad/gl.h>
#include <memory>
#include <print>
#include <vector>
#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"

namespace PolynomiographyGUI {
Application::Application(int w, int h, std::string title)
    : renderer(GLRenderer()), engine(FractalEngine::create(w, h).value()) {
  if (!glfwInit()) exit(1);

  this->engine.set_buffer();
  auto poly = std::vector({1.0, 0.0, 0.0, 1.0});
  this->engine.set_polynomial(poly.data(), 3);
  this->engine.process_frame();
  glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
  glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 0);

  m_window = glfwCreateWindow(w, h, title.c_str(), nullptr, nullptr);
  glfwMakeContextCurrent(m_window);
  glfwSwapInterval(1);  // vsync

  if (!gladLoadGL(glfwGetProcAddress)) {
    std::println("Cannot load GL");
    exit(-1);
  }

  try {
    renderer.init(w, h);
  } catch (std::runtime_error e) {
    std::println("Error renderer init: {}", e.what());
    exit(-1);
  }

  IMGUI_CHECKVERSION();
  ImGui::CreateContext();
  ImGui::StyleColorsDark();
  ImGui_ImplGlfw_InitForOpenGL(m_window, true);
  ImGui_ImplOpenGL3_Init("#version 130");
}

Application::~Application() {
  ImGui_ImplOpenGL3_Shutdown();
  ImGui_ImplGlfw_Shutdown();
  ImGui::DestroyContext();
  glfwDestroyWindow(m_window);
  glfwTerminate();
}

void Application::run() {
  double re_min = engine.re_min;
  double re_max = engine.re_max;
  double im_min = engine.im_min;
  double im_max = engine.im_max;
  double newton_delta = engine.newton_delta;
  double delta_min = 1e-9;
  double delta_max = 1e-6;
  double c_min = -10.0;
  double c_max = 10.0;

  while (!glfwWindowShouldClose(m_window)) {
    glfwPollEvents();
    int display_w, display_h;
    glfwGetFramebufferSize(m_window, &display_w, &display_h);
    engine.process_frame();
    glViewport(0, 0, display_w, display_h);
    glClear(GL_COLOR_BUFFER_BIT);
    renderer.render_buffer(engine.read_buffer());
    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();
    ImGui::Begin("Info");
    ImGui::Text("FPS: %.1f", ImGui::GetIO().Framerate);
    ImGui::SliderScalar("Re Min", ImGuiDataType_Double, &re_min, &c_min, &c_max, "%.6f");
    ImGui::SliderScalar("Re Max", ImGuiDataType_Double, &re_max, &c_min, &c_max, "%.6f");
    ImGui::SliderScalar("Im Min", ImGuiDataType_Double, &im_min, &c_min, &c_max, "%.6f");
    ImGui::SliderScalar("Im Max", ImGuiDataType_Double, &im_max, &c_min, &c_max, "%.6f");
    ImGui::SliderScalar("Delta", ImGuiDataType_Double, &newton_delta, &delta_min, &delta_max, "%.9f");
    if (ImGui::Button("Update")) {
      engine.re_min = re_min;
      engine.re_max = re_max;
      engine.im_min = im_min;
      engine.im_max = im_max;
      engine.newton_delta = newton_delta;
    }
    ImGui::End();
    ImGui::Render();
    ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
    glfwSwapBuffers(m_window);
  }
}

void Application::set_content(std::string content) { this->content = content; }
}  // namespace PolynomiographyGUI