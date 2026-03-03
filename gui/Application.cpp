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

using namespace PolynomiographyCore;

Application::Application(int w, int h, std::string title)
    : renderer(GLRenderer()),
      engine(FractalEngine::create(w, h).value()),
      f(Polynomial(std::vector({1.0, 0.0, 0.0, 1.0}))) {
  if (!glfwInit()) exit(1);

  this->engine.set_buffer();
  process_frame();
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
    process_frame();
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

    ImVec2 mouse_pos = ImGui::GetMousePos();
    float u = mouse_pos.x / display_w;
    float v = mouse_pos.y / display_h;
    float wheel = ImGui::GetIO().MouseWheel;
    double mouse_re = re_min + u * (re_max - re_min);
    double mouse_im = im_min + v * (im_max - im_min);
    if (wheel != 0.0f) {
      double zoom_factor = (wheel > 0) ? 0.9 : 1.1;
      double re_range = (re_max - re_min) * zoom_factor;
      double im_range = (im_max - im_min) * zoom_factor;
      re_min = mouse_re - u * re_range;
      re_max = re_min + re_range;
      im_min = mouse_im - v * im_range;
      im_max = im_min + im_range;
      engine.re_min = re_min;
      engine.re_max = re_max;
      engine.im_min = im_min;
      engine.im_max = im_max;
    }
    if (ImGui::IsMouseDragging(ImGuiMouseButton_Left)) {
      ImVec2 delta = ImGui::GetIO().MouseDelta;
      double re_range = re_max - re_min;
      double im_range = im_max - im_min;
      double center_re = (re_min + re_max) * 0.5;
      double center_im = (im_min + im_max) * 0.5;
      center_re -= delta.x * (re_range / display_w);
      center_im -= delta.y * (im_range / display_h);
      re_min = center_re - re_range * 0.5;
      re_max = center_re + re_range * 0.5;
      im_min = center_im - im_range * 0.5;
      im_max = center_im + im_range * 0.5;
      engine.re_min = re_min;
      engine.re_max = re_max;
      engine.im_min = im_min;
      engine.im_max = im_max;
    }

    ImGui::End();
    ImGui::Render();
    ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
    glfwSwapBuffers(m_window);
  }
}

void Application::process_frame() {
  std::visit([this](const auto& concrete_f) { engine.process_frame(concrete_f); }, this->f);
}

}  // namespace PolynomiographyGUI