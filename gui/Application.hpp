#pragma once

#include <glad/gl.h>
#include <GLFW/glfw3.h>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <memory>
#include <string>
#include <utility>
#include <optional>
#include <thread>
#include "FractalEngine.hpp"
#include "GLRenderer.hpp"
#include "Render.hpp"

namespace PolynomiographyGUI {

class Application {
 public:
  Application(int w, int h, std::string title);
  ~Application();
  void run();
  void load(const std::string& path);
  std::string capture_path;
  bool inspect = false;

 private:
  void work(std::stop_token stop);
  void request(const PolynomiographyCore::SceneConfig& config, const std::string& output = {},
               std::shared_ptr<PolynomiographyCore::RenderData> snapshot = {});

  GLFWwindow* m_window = nullptr;
  GLRenderer renderer;
  PolynomiographyCore::FractalEngine engine;
  PolynomiographyCore::SceneConfig scene;
  std::mutex mutex;
  std::condition_variable_any condition;
  std::optional<PolynomiographyCore::SceneConfig> pending;
  std::optional<std::pair<PolynomiographyCore::SceneConfig, std::string>> export_pending;
  bool exporting = false;
  std::shared_ptr<PolynomiographyCore::RenderData> export_snapshot;
  std::shared_ptr<PolynomiographyCore::RenderData> ready;
  std::atomic<uint64_t> revision{0};
  uint64_t ready_revision = 0;
  std::string error;
  bool gpu_failed = false;
  std::jthread worker;
};

}  // namespace PolynomiographyGUI
