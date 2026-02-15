#include <print>
#include "Application.hpp"
#include "FractalEngine.hpp"

using namespace PolynomiographyCore;
using namespace PolynomiographyGUI;

int main() {
  int width = 1024;
  int height = 1024;

  auto engine = FractalEngine::create(width, height);
  if (!engine) {
    std::println("Error creating fractal engine: {}", engine.error());
    return -1;
  }
  std::println("{}", engine.value().describe());

  Application application(width, height, "Polynomiography");
  application.set_content(engine.value().describe());
  application.run();
  return 0;
}
