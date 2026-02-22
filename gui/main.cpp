#include <print>
#include "Application.hpp"
#include "ComputeBuffer.hpp"
#include "FractalEngine.hpp"

using namespace PolynomiographyCore;
using namespace PolynomiographyGUI;

int main() {
  int width = 1024;
  int height = 1024;

  Application application(width, height, "Polynomiography");
  application.run();
  return 0;
}
