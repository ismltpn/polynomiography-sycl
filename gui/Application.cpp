#include "Application.hpp"
#include <GLFW/glfw3.h>
#include <memory>
#include <print>
#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"

namespace PolynomiographyGUI {
Application::Application(int w, int h, std::string title) {
  if (!glfwInit()) exit(1);

  glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
  glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 0);

  m_window = glfwCreateWindow(w, h, title.c_str(), nullptr, nullptr);
  glfwMakeContextCurrent(m_window);
  glfwSwapInterval(1);  // vsync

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
  while (!glfwWindowShouldClose(m_window)) {
    glfwPollEvents();
    int display_w, display_h;
    glfwGetFramebufferSize(m_window, &display_w, &display_h);

    glViewport(0, 0, display_w, display_h);
    glClear(GL_COLOR_BUFFER_BIT);
    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();
    ImGui::Begin("Info");
    ImGui::Text("%s", content.c_str());
    ImGui::End();
    ImGui::Render();
    ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
    glfwSwapBuffers(m_window);
  }
}

void Application::set_content(std::string content) { this->content = content; }
}  // namespace PolynomiographyGUI