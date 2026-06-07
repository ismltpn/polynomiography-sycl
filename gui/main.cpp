#include <print>
#include "Application.hpp"

using namespace PolynomiographyGUI;

int main(int argc, char** argv) {
  std::string scene, capture;
  bool inspect = false;
  for (int i = 1; i < argc; ++i) {
    std::string argument = argv[i];
    if (argument == "--scene" && i + 1 < argc) scene = argv[++i];
    else if (argument == "--capture-ui" && i + 1 < argc) capture = argv[++i];
    else if (argument == "--inspect") inspect = true;
    else {
      std::println("Usage: PolynomiographyGui [--scene file.json] [--capture-ui image.png] [--inspect]");
      return argument == "--help" ? 0 : 1;
    }
  }
  try {
    Application application(1360, 900, "Polynomiography");
    if (!scene.empty()) application.load(scene);
    application.capture_path = capture;
    application.inspect = inspect;
    application.run();
  } catch (const std::bad_expected_access<std::string>& e) {
    std::println("{}", e.error());
    return 1;
  } catch (const std::exception& e) {
    std::println("{}", e.what());
    return 1;
  }
  return 0;
}
