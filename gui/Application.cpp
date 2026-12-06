#include "Application.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <format>
#include <print>
#include <sstream>
#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"
#include "lodepng.h"

namespace PolynomiographyGUI {

using namespace PolynomiographyCore;

Application::Application(int w, int h, std::string title)
    : engine(FractalEngine::create(w, h).value()) {
  if (!glfwInit()) throw std::runtime_error("Cannot initialize GLFW");
  glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
  glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 5);
  glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
  m_window = glfwCreateWindow(w, h, title.c_str(), nullptr, nullptr);
  if (!m_window) { glfwTerminate(); throw std::runtime_error("Cannot create OpenGL window"); }
  glfwSetWindowSizeLimits(m_window, 960, 640, GLFW_DONT_CARE, GLFW_DONT_CARE);
  glfwSetWindowAspectRatio(m_window, w, h);
  glfwMakeContextCurrent(m_window);
  glfwSwapInterval(1);
  if (!gladLoadGL(glfwGetProcAddress)) {
    glfwDestroyWindow(m_window);
    glfwTerminate();
    throw std::runtime_error("Cannot load OpenGL");
  }
  renderer.init(1, 1);
  ImGui::CreateContext();
  ImGui::StyleColorsDark();
  ImGui_ImplGlfw_InitForOpenGL(m_window, true);
  ImGui_ImplOpenGL3_Init("#version 450");
  worker = std::jthread([this](std::stop_token stop) { work(stop); });
}

Application::~Application() {
  worker.request_stop();
  condition.notify_all();
  if (worker.joinable()) worker.join();
  ImGui_ImplOpenGL3_Shutdown();
  ImGui_ImplGlfw_Shutdown();
  ImGui::DestroyContext();
  renderer.destroy();
  glfwDestroyWindow(m_window);
  glfwTerminate();
}

void Application::load(const std::string& path) { scene = load_scene(path); }

void Application::request(const SceneConfig& config, const std::string& output, std::shared_ptr<RenderData> snapshot) {
  validate(config);
  std::lock_guard lock(mutex);
  if (gpu_failed) throw std::runtime_error(error);
  error.clear();
  if (!output.empty()) {
    if (exporting || export_pending) throw std::runtime_error("An export is already in progress");
    export_pending = std::make_pair(config, output);
    export_snapshot = snapshot;
    exporting = true;
  } else {
    pending = config;
    ++revision;
  }
  condition.notify_one();
}

void Application::work(std::stop_token stop) {
  auto queue = engine.read_queue();
  RenderWorkspace workspace;
  std::shared_ptr<RenderData> cached;
  while (!stop.stop_requested()) {
    SceneConfig config;
    uint64_t current;
    std::string output;
    std::shared_ptr<RenderData> snapshot;
    {
      std::unique_lock lock(mutex);
      condition.wait(lock, stop, [this] { return pending.has_value() || export_pending.has_value(); });
      if (stop.stop_requested()) return;
      if (export_pending) {
        config = export_pending->first;
        output = export_pending->second;
        export_pending.reset();
        snapshot = std::move(export_snapshot);
      } else {
        config = *pending;
        pending.reset();
      }
      current = revision.load();
    }
    try {
      auto cancelled = [&] { return stop.stop_requested() || (output.empty() && revision.load() != current); };
      std::shared_ptr<RenderData> result;
      if (snapshot) {
        result = snapshot;
      } else if (cached && same_calculation(cached->scene, config)) {
        result = std::make_shared<RenderData>(*cached);
        colorize(*result, config);
      } else {
        result = std::make_shared<RenderData>(render_scene(config, &queue, cancelled, cached.get(), {}, &workspace));
      }
      if (cancelled()) continue;
      if (!output.empty()) {
        export_image(*result, output);
        std::lock_guard lock(mutex);
        exporting = false;
        continue;
      }
      cached = result;
      std::lock_guard lock(mutex);
      if (revision.load() == current) { ready = result; ready_revision = current; error.clear(); }
    } catch (const sycl::exception& e) {
      std::lock_guard lock(mutex);
      error = std::string("GPU stopped: ") + e.what();
      gpu_failed = true;
      pending.reset();
      export_pending.reset();
      exporting = false;
      return;
    } catch (const std::exception& e) {
      if (stop.stop_requested() || (output.empty() && revision.load() != current)) continue;
      std::lock_guard lock(mutex);
      if (!output.empty()) exporting = false;
      error = e.what();
    }
  }
}

void Application::run() {
  char scene_path[512] = "scene.json";
  char image_path[512] = "fractal.png";
  std::string local_error;
  std::shared_ptr<RenderData> image;
  std::vector<complex_t> orbit;
  std::optional<IterResult> inspected;
  bool show_inspector = inspect;
  uint64_t image_revision = 0;
  if (!capture_path.empty()) ImGui::GetIO().IniFilename = nullptr;
  bool changed = true;
  bool waiting = false;
  bool navigation_changed = false;
  bool trace_changed = true;
  int export_width = scene.width, export_height = scene.height;
  auto last_change = std::chrono::steady_clock::now() - std::chrono::seconds(1);
  while (!glfwWindowShouldClose(m_window)) {
    glfwPollEvents();
    if (glfwWindowShouldClose(m_window)) break;
    int display_w, display_h, window_w, window_h;
    glfwGetFramebufferSize(m_window, &display_w, &display_h);
    glfwGetWindowSize(m_window, &window_w, &window_h);
    if (display_w < 1 || display_h < 1 || window_w < 1 || window_h < 1) { glfwWaitEvents(); continue; }
    bool uploaded = false;
    std::string worker_error;
    bool export_active;
    bool failed;
    {
      std::lock_guard lock(mutex);
      if (ready && ready_revision == revision.load() && image != ready) { image = ready; image_revision = ready_revision; uploaded = true; waiting = false; }
      worker_error = error;
      export_active = exporting;
      failed = gpu_failed;
      if (!worker_error.empty()) waiting = false;
    }
    if (failed) throw std::runtime_error(worker_error);
    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();
    float scale_x = static_cast<float>(display_w) / window_w;
    float scale_y = static_cast<float>(display_h) / window_h;
    int left = std::min(display_w - 1, std::max(display_w - display_h, static_cast<int>(std::ceil(260 * scale_x))));
    int side = std::min(display_w - left, display_h);
    float sidebar = left / scale_x;
    ImGui::SetNextWindowPos({0, 0});
    ImGui::SetNextWindowSize({sidebar, static_cast<float>(window_h)});
    ImGui::Begin("Controls", nullptr, ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoCollapse);
    ImGui::PushItemWidth(std::max(80.0f, std::min(200.0f, sidebar - 160)));
    ImGui::Text("FPS: %.1f", ImGui::GetIO().Framerate);
    bool edited = false;
    if (ImGui::Combo("Mode", &scene.mode, mode_names, 3)) {
      if (scene.mode != 0 && scene.coloring > 1) scene.coloring = 1;
      edited = true;
    }
    if (scene.mode == 0) {
      edited |= ImGui::Combo("Method", &scene.method, method_names, 6);
      if (ImGui::CollapsingHeader("Polynomial", ImGuiTreeNodeFlags_DefaultOpen)) {
        for (size_t i = 0; i < scene.coeffs.size(); ++i) {
          ImGui::PushID(i);
          ImGui::Text("a%zu", i);
          ImGui::SameLine();
          edited |= ImGui::InputDouble("##coefficient", &scene.coeffs[i], 0, 0, "%.8g");
          ImGui::PopID();
        }
        if (scene.coeffs.size() < 128 && ImGui::Button("Add coefficient")) { scene.coeffs.push_back(1); edited = true; }
        ImGui::SameLine();
        if (scene.coeffs.size() > 2 && ImGui::Button("Remove")) { scene.coeffs.pop_back(); edited = true; }
        std::ostringstream equation;
        equation << std::setprecision(5);
        for (int i = scene.coeffs.size() - 1; i >= 0; --i) {
          if (scene.coeffs[i] == 0) continue;
          if (equation.tellp() > 0) equation << (scene.coeffs[i] < 0 ? " - " : " + ");
          else if (scene.coeffs[i] < 0) equation << '-';
          equation << std::abs(scene.coeffs[i]);
          if (i) equation << " z^" << i;
        }
        ImGui::TextWrapped("%s", equation.str().c_str());
        if (ImGui::Button("z^3 + 1")) { scene.coeffs = {1, 0, 0, 1}; edited = true; }
        ImGui::SameLine();
        if (ImGui::Button("z^4 - 1")) { scene.coeffs = {-1, 0, 0, 0, 1}; edited = true; }
      }
      edited |= ImGui::InputDouble("Tolerance", &scene.tolerance, 0, 0, "%.8g");
      if ((scene.method == 2 || scene.method == 4 || scene.method == 5) && ImGui::CollapsingHeader("Initial guesses")) {
        edited |= ImGui::InputDouble("Offset 1 real", &scene.offset1.re);
        edited |= ImGui::InputDouble("Offset 1 imaginary", &scene.offset1.im);
        edited |= ImGui::InputDouble("Offset 2 real", &scene.offset2.re);
        edited |= ImGui::InputDouble("Offset 2 imaginary", &scene.offset2.im);
      }
    } else if (scene.mode == 1) {
      edited |= ImGui::SliderInt("Power", &scene.power, 2, 16);
      ImGui::Text("z = z^%d + c", scene.power);
    } else if (scene.mode == 2) {
      edited |= ImGui::InputDouble("c real", &scene.julia.re);
      edited |= ImGui::InputDouble("c imaginary", &scene.julia.im);
    }
    if (ImGui::InputInt("Iteration limit", &scene.max_iters)) {
      scene.color_scale = scene.max_iters;
      edited = true;
    }
    if (ImGui::CollapsingHeader("View")) {
      edited |= ImGui::InputDouble("Real min", &scene.re_min);
      edited |= ImGui::InputDouble("Real max", &scene.re_max);
      edited |= ImGui::InputDouble("Imaginary min", &scene.im_min);
      edited |= ImGui::InputDouble("Imaginary max", &scene.im_max);
      if (ImGui::Button("Reset view")) { scene.re_min = -2; scene.re_max = 2; scene.im_min = -2; scene.im_max = 2; edited = true; }
    }
    if (ImGui::CollapsingHeader("Color", ImGuiTreeNodeFlags_DefaultOpen)) {
      edited |= ImGui::Combo("Coloring", &scene.coloring, coloring_names, scene.mode == 0 ? 3 : 2);
      if (scene.coloring == 0) {
        if (ImGui::BeginCombo("Preset", "Choose...")) {
          const char* names[] = {"Red", "Green", "Blue", "Cyan", "Magenta", "Yellow", "White", "Python purple"};
          const std::array<float, 3> colors[] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0, 1, 1},
                                               {1, 0, 1}, {1, 1, 0}, {1, 1, 1}, {0.5f, 0, 1}};
          for (size_t i = 0; i < std::size(names); ++i) if (ImGui::Selectable(names[i])) {
            scene.gradient_start = {0, 0, 0}; scene.gradient_end = colors[i]; edited = true;
          }
          ImGui::EndCombo();
        }
        edited |= ImGui::ColorEdit3("From", scene.gradient_start.data(), ImGuiColorEditFlags_NoInputs);
        edited |= ImGui::ColorEdit3("To", scene.gradient_end.data(), ImGuiColorEditFlags_NoInputs);
      } else {
        edited |= ImGui::Combo("Palette", &scene.palette, palette_names, std::size(palette_names));
      }
      edited |= ImGui::Checkbox("Invert", &scene.inverted);
      edited |= ImGui::InputDouble("Color scale", &scene.color_scale, 0.5, 1, "%.3g");
      edited |= ImGui::InputDouble("Color offset", &scene.color_offset, 0.01, 0.1, "%.3g");
      if (scene.coloring == 2) edited |= ImGui::Checkbox("Iteration shading", &scene.basin_shading);
    }
    ImGui::Checkbox("Orbit inspector", &show_inspector);
    ImGui::TextWrapped("Click the image to inspect a point. Drag to pan, scroll to zoom.");
    if (ImGui::CollapsingHeader("Files")) {
      ImGui::InputText("Scene", scene_path, sizeof(scene_path));
      try {
        if (ImGui::Button("Save scene")) { validate(scene); save_scene(scene, scene_path); local_error.clear(); }
        ImGui::SameLine();
        if (ImGui::Button("Load scene")) { scene = load_scene(scene_path); edited = true; }
      } catch (const std::exception& e) { local_error = e.what(); }
      ImGui::InputText("PNG", image_path, sizeof(image_path));
      ImGui::BeginDisabled(!image || waiting || changed || edited || image_revision != revision.load());
      if (ImGui::Button("Export displayed image")) {
        try { request(image->scene, image_path, image); local_error.clear(); }
        catch (const std::exception& e) { local_error = e.what(); }
      }
      ImGui::EndDisabled();
      ImGui::InputInt("Export width", &export_width);
      ImGui::InputInt("Export height", &export_height);
      if (ImGui::Button("Render export size")) {
        try {
          auto config = scene;
          config.width = export_width; config.height = export_height;
          request(config, image_path);
          local_error.clear();
        } catch (const std::exception& e) { local_error = e.what(); }
      }
    }
    if (image) {
      ImGui::TextWrapped("%s", image->device.c_str());
      ImGui::Text("%d x %d | compute %.2f ms", image->scene.width, image->scene.height, image->compute_ms);
      ImGui::Text("Color %.2f ms", image->color_ms);
      ImGui::Text("Upload call %.3f ms | draw call %.3f ms", renderer.upload_ms, renderer.draw_ms);
      if (image->profiling) ImGui::Text("Kernel %.2f ms", image->kernel_ms);
      if (image->scene.coloring == 2) ImGui::Text("Root candidates: %zu (gray = unresolved)", image->roots.size());
    }
    ImGui::TextUnformatted(export_active ? "Exporting..." : waiting || changed ? "Rendering..." : "Ready");
    if (!local_error.empty()) ImGui::TextWrapped("%s", local_error.c_str());
    if (!worker_error.empty()) ImGui::TextWrapped("%s", worker_error.c_str());
    ImGui::PopItemWidth();
    ImGui::End();
    trace_changed |= edited;

    int view_w = side, view_h = side;
    double aspect = (scene.re_max - scene.re_min) / (scene.im_max - scene.im_min);
    if (!(aspect > 0) || !std::isfinite(aspect)) aspect = 1;
    if (aspect < 1) view_w = std::max(1, static_cast<int>(std::round(side * aspect)));
    else view_h = std::max(1, static_cast<int>(std::round(side / aspect)));
    int view_x = left + (display_w - left - view_w) / 2;
    int view_y = (display_h - view_h) / 2;
    if (scene.width != view_w || scene.height != view_h) {
      scene.width = view_w; scene.height = view_h; edited = true; navigation_changed = true;
    }
    auto mouse = ImGui::GetMousePos();
    double u = (mouse.x * scale_x - view_x) / view_w;
    double v = (mouse.y * scale_y - view_y) / view_h;
    if (!ImGui::GetIO().WantCaptureMouse && u >= 0 && u < 1 && v >= 0 && v < 1) {
      double re_range = scene.re_max - scene.re_min, im_range = scene.im_max - scene.im_min;
      if (image && image_revision == revision.load() && !waiting && !changed && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
        scene.selected = {scene.re_min + u * re_range, scene.im_min + v * im_range};
        trace_changed = true;
      }
      if (image && image_revision == revision.load() && !waiting && !changed) {
        auto coordinates = std::format("{:.17g} {:+.17g}i", scene.re_min + u * re_range, scene.im_min + v * im_range);
        ImGui::BeginTooltip();
        ImGui::TextUnformatted(coordinates.c_str());
        ImGui::TextUnformatted(scene.mode == 1 ? "Right click: open Julia" : "Right click: copy coordinate");
        ImGui::EndTooltip();
        if (scene.mode != 1 && ImGui::IsMouseClicked(ImGuiMouseButton_Right)) {
          ImGui::SetClipboardText(coordinates.c_str());
        }
      }
      float wheel = ImGui::GetIO().MouseWheel;
      if (wheel != 0) {
        double factor = std::pow(0.9, wheel);
        double re = scene.re_min + u * re_range, im = scene.im_min + v * im_range;
        scene.re_min = re - u * re_range * factor; scene.re_max = scene.re_min + re_range * factor;
        scene.im_min = im - v * im_range * factor; scene.im_max = scene.im_min + im_range * factor;
        edited = true;
        navigation_changed = true;
      } else if (ImGui::IsMouseDragging(ImGuiMouseButton_Left)) {
        auto delta = ImGui::GetIO().MouseDelta;
        if (delta.x != 0 || delta.y != 0) {
          double re = delta.x * scale_x * re_range / view_w, im = delta.y * scale_y * im_range / view_h;
          scene.re_min -= re; scene.re_max -= re; scene.im_min -= im; scene.im_max -= im;
          edited = true;
          navigation_changed = true;
        }
      }
      if (scene.mode == 1 && image && image_revision == revision.load() && !waiting && !changed &&
          ImGui::IsMouseClicked(ImGuiMouseButton_Right)) {
        scene.julia = {scene.re_min + u * re_range, scene.im_min + v * im_range};
        scene.mode = 2;
        scene.re_min = -2; scene.re_max = 2; scene.im_min = -2; scene.im_max = 2;
        edited = true;
        trace_changed = true;
      }
    }
    if (edited) { changed = true; last_change = std::chrono::steady_clock::now(); }
    if (changed && (navigation_changed ? !waiting :
        std::chrono::steady_clock::now() - last_change >= std::chrono::milliseconds(120))) {
      try { request(scene); local_error.clear(); waiting = true; }
      catch (const std::exception& e) { local_error = e.what(); }
      changed = false;
      navigation_changed = false;
    }
    if (show_inspector) {
      ImGui::Begin("Orbit inspector", &show_inspector);
      trace_changed |= ImGui::InputDouble("Start real", &scene.selected.re);
      trace_changed |= ImGui::InputDouble("Start imaginary", &scene.selected.im);
      if (trace_changed) {
        inspected.reset();
        try {
          orbit = trace_orbit(scene);
          if (scene.mode == 0) {
            inspected = std::visit([&](auto method) {
              return method.solve(scene.selected, Polynomial(scene.coeffs), scene.max_iters, scene.tolerance);
            }, make_solver(scene));
          }
          local_error.clear();
        } catch (const std::exception& e) { local_error = e.what(); orbit.clear(); }
        trace_changed = false;
      }
      ImGui::Text("Orbit points: %zu", orbit.size());
      if (inspected) {
        const char* statuses[] = {"Converged", "Singular", "Stagnated", "Nonfinite", "Iteration limit", "Escaped"};
        ImGui::Text("%s | %d iterations", statuses[static_cast<int>(inspected->status)], inspected->iter_count);
        ImGui::Text("Residual: %.8g", inspected->residual);
        ImGui::Text("Final: %.8g %+.8gi", inspected->res.re, inspected->res.im);
      }
      if (ImGui::BeginTable("Orbit", 3, ImGuiTableFlags_ScrollY, {0, 220})) {
        ImGui::TableSetupColumn("Step"); ImGui::TableSetupColumn("Real"); ImGui::TableSetupColumn("Imaginary");
        ImGui::TableHeadersRow();
        for (size_t i = 0; i < orbit.size(); ++i) {
          ImGui::TableNextRow();
          ImGui::TableNextColumn(); ImGui::Text("%zu", i);
          ImGui::TableNextColumn(); ImGui::Text("%.8g", orbit[i].re);
          ImGui::TableNextColumn(); ImGui::Text("%.8g", orbit[i].im);
        }
        ImGui::EndTable();
      }
      ImGui::End();
    }
    glViewport(0, 0, display_w, display_h);
    glClear(GL_COLOR_BUFFER_BIT);
    if (image) {
      std::array<float, 4> view = {0, 0, 1, 1};
      double re_range = scene.re_max - scene.re_min, im_range = scene.im_max - scene.im_min;
      if (re_range > 0 && im_range > 0 && std::isfinite(re_range) && std::isfinite(im_range)) {
        double image_re = image->scene.re_max - image->scene.re_min;
        double image_im = image->scene.im_max - image->scene.im_min;
        view = {static_cast<float>((scene.re_min - image->scene.re_min) / image_re),
                static_cast<float>((scene.im_min - image->scene.im_min) / image_im),
                static_cast<float>(re_range / image_re), static_cast<float>(im_range / image_im)};
      }
      glViewport(view_x, display_h - view_y - view_h, view_w, view_h);
      renderer.render_image(image->rgba.data(), image->scene.width, image->scene.height, uploaded, view);
      if (show_inspector && orbit.size() > 1 && !waiting && !changed && local_error.empty() && worker_error.empty()) {
        auto draw = ImGui::GetForegroundDrawList();
        auto map = [&](complex_t z) {
          return ImVec2((view_x + (z.re - scene.re_min) / (scene.re_max - scene.re_min) * view_w) / scale_x,
                        (view_y + (z.im - scene.im_min) / (scene.im_max - scene.im_min) * view_h) / scale_y);
        };
        draw->PushClipRect({view_x / scale_x, view_y / scale_y}, {(view_x + view_w) / scale_x, (view_y + view_h) / scale_y});
        for (size_t i = 1; i < orbit.size(); ++i) {
          if (!finite(orbit[i - 1]) || !finite(orbit[i])) continue;
          auto a = map(orbit[i - 1]), b = map(orbit[i]);
          if (std::isfinite(a.x) && std::isfinite(a.y) && std::isfinite(b.x) && std::isfinite(b.y) &&
              std::max({std::abs(a.x), std::abs(a.y), std::abs(b.x), std::abs(b.y)}) < 1e6f) {
            draw->AddLine(a, b, IM_COL32(255, 255, 255, 220), 2);
            draw->AddCircleFilled(b, 3, IM_COL32(255, 210, 80, 255));
          }
        }
        draw->PopClipRect();
      }
    }
    ImGui::Render();
    ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
    if (!capture_path.empty() && !worker_error.empty()) throw std::runtime_error(worker_error);
    if (!capture_path.empty() && image && image_revision == revision.load() && !waiting && !changed) {
      std::vector<unsigned char> pixels(static_cast<size_t>(display_w) * display_h * 4), flipped(pixels.size());
      glReadPixels(0, 0, display_w, display_h, GL_RGBA, GL_UNSIGNED_BYTE, pixels.data());
      for (int y = 0; y < display_h; ++y) {
        std::copy_n(pixels.data() + static_cast<size_t>(display_h - 1 - y) * display_w * 4, display_w * 4,
                    flipped.data() + static_cast<size_t>(y) * display_w * 4);
      }
      unsigned code = lodepng::encode(capture_path, flipped, display_w, display_h);
      if (code) throw std::runtime_error(lodepng_error_text(code));
      auto captured = image->scene;
      captured.selected = scene.selected;
      save_scene(captured, capture_path + ".json");
      glfwSetWindowShouldClose(m_window, GLFW_TRUE);
    }
    glfwSwapBuffers(m_window);
  }
}

}  // namespace PolynomiographyGUI
