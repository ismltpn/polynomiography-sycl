#include <print>
#include "Application.hpp"
#include "ComputeBuffer.hpp"
#include "FractalEngine.hpp"

using namespace PolynomiographyCore;
using namespace PolynomiographyGUI;

int main() {
  int width = 1024;
  int height = 1024;

  try {
    Application application(width, height, "Polynomiography");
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
