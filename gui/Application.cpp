#include "Application.hpp"

#include <GLFW/glfw3.h>
#include <glad/gl.h>
#include <algorithm>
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
      f(Polynomial(std::vector({1.0, 0.0, 0.0, 1.0}))),
      solver(NewtonMethod()) {
  if (!glfwInit()) exit(1);

  this->engine.set_buffer();
  glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
  glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 5);

  glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);

  m_window = glfwCreateWindow(w, h, title.c_str(), nullptr, nullptr);
  if (!m_window) {
    std::println("Cannot create OpenGL window");
    glfwTerminate();
    exit(1);
  }
  glfwMakeContextCurrent(m_window);
  glfwSwapInterval(1);  // vsync

  if (!gladLoadGL(glfwGetProcAddress)) {
    std::println("Cannot load GL");
    exit(-1);
  }

  try {
    renderer.init(w, h);
  } catch (const std::runtime_error& e) {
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
  double delta_max = 0.1;
  double c_min = -10.0;
  double c_max = 10.0;

  bool updated = true;
  int image_w = 0;
  int image_h = 0;

  while (!glfwWindowShouldClose(m_window)) {
    glfwPollEvents();
    if (glfwWindowShouldClose(m_window)) break;
    int display_w, display_h;
    glfwGetFramebufferSize(m_window, &display_w, &display_h);
    if (display_w == 0 || display_h == 0) {
      glfwWaitEvents();
      continue;
    }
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
    if (ImGui::Button("Update") && re_min < re_max && im_min < im_max) {
      updated = true;
      engine.re_min = re_min;
      engine.re_max = re_max;
      engine.im_min = im_min;
      engine.im_max = im_max;
      engine.newton_delta = newton_delta;
    }

    double aspect = (engine.re_max - engine.re_min) / (engine.im_max - engine.im_min);
    int view_w = display_w;
    int view_h = display_h;
    if (static_cast<double>(display_w) / display_h > aspect) {
      view_w = std::max(1, static_cast<int>(display_h * aspect));
    } else {
      view_h = std::max(1, static_cast<int>(display_w / aspect));
    }
    int view_x = (display_w - view_w) / 2;
    int view_y = (display_h - view_h) / 2;
    int window_w, window_h;
    glfwGetWindowSize(m_window, &window_w, &window_h);
    ImVec2 mouse_pos = ImGui::GetMousePos();
    float scale_x = static_cast<float>(display_w) / window_w;
    float scale_y = static_cast<float>(display_h) / window_h;
    float u = (mouse_pos.x * scale_x - view_x) / view_w;
    float v = (mouse_pos.y * scale_y - view_y) / view_h;
    if (!ImGui::GetIO().WantCaptureMouse && u >= 0 && u < 1 && v >= 0 && v < 1) {
      float wheel = ImGui::GetIO().MouseWheel;
      double re_range = engine.re_max - engine.re_min;
      double im_range = engine.im_max - engine.im_min;
      double mouse_re = engine.re_min + u * re_range;
      double mouse_im = engine.im_min + v * im_range;
      if (wheel != 0.0f) {
        double zoom_factor = (wheel > 0) ? 0.9 : 1.1;
        re_range *= zoom_factor;
        im_range *= zoom_factor;
        re_min = mouse_re - u * re_range;
        re_max = re_min + re_range;
        im_min = mouse_im - v * im_range;
        im_max = im_min + im_range;
        updated = true;
      } else if (ImGui::IsMouseDragging(ImGuiMouseButton_Left)) {
        ImVec2 delta = ImGui::GetIO().MouseDelta;
        double re_delta = delta.x * scale_x * re_range / view_w;
        double im_delta = delta.y * scale_y * im_range / view_h;
        re_min = engine.re_min - re_delta;
        re_max = engine.re_max - re_delta;
        im_min = engine.im_min - im_delta;
        im_max = engine.im_max - im_delta;
        updated = true;
      }
      if (updated) {
        engine.re_min = re_min;
        engine.re_max = re_max;
        engine.im_min = im_min;
        engine.im_max = im_max;
      }
    }
    if (view_w != image_w || view_h != image_h) {
      engine.resize(view_w, view_h);
      image_w = view_w;
      image_h = view_h;
      updated = true;
    }

    ImGui::End();
    ImGui::Render();
    if (updated) process_frame();
    glViewport(0, 0, display_w, display_h);
    glClear(GL_COLOR_BUFFER_BIT);
    glViewport(view_x, view_y, view_w, view_h);
    renderer.render_buffer(engine.read_buffer(), updated);
    updated = false;
    ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
    glfwSwapBuffers(m_window);
  }
}

void Application::process_frame() {
  std::visit([this](const auto& c_f, const auto& c_solver) { engine.process_frame(c_f, c_solver); }, this->f,
             this->solver);
}

}  // namespace PolynomiographyGUI