#include <print>
#include "Application.hpp"
#include "ComputeBuffer.hpp"
#include "FractalEngine.hpp"

using namespace PolynomiographyCore;
using namespace PolynomiographyGUI;

static void dump_buffer(const ComputeBuffer* buffer);

int main() {
  int width = 1024;
  int height = 1024;

  auto engine = FractalEngine::create(width, height);
  if (!engine) {
    std::println("Error creating fractal engine: {}", engine.error());
    return -1;
  }
  std::println("{}", engine.value().describe());
  engine.value().set_buffer();
  engine.value().process_frame();
  auto buffer = engine.value().read_buffer();
  dump_buffer(buffer);

  Application application(width, height, "Polynomiography");
  application.set_content(engine.value().describe());
  application.run();
  return 0;
}

static void dump_buffer(const ComputeBuffer* buffer) {
  const auto& dims = buffer->get_dims();
  const uint32_t* data = static_cast<const uint32_t*>(buffer->read_ptr());
  if (!data) throw std::runtime_error("Null buffer pointer");
  if (dims.width == 0 || dims.height == 0) throw std::runtime_error("Invalid buffer dimensions");
  auto format_pixel = [data, dims](size_t x, size_t y) {
    auto raw_pixel = data[y * dims.width + x];
    return std::format("({},{},{},{})", raw_pixel >> 24 & 0xFF, raw_pixel >> 16 & 0xFF, raw_pixel >> 8 & 0xFF,
                       raw_pixel & 0xFF);
  };
  size_t max_x = dims.width - 1;
  size_t max_y = dims.height - 1;
  size_t mid_x = dims.width / 2;
  size_t mid_y = dims.height / 2;
  std::println("buffer: {}x{}", dims.width, dims.height);
  std::println("top-left: {}", format_pixel(0, 0));
  std::println("top-right: {}", format_pixel(max_x, 0));
  std::println("bottom-left: {}", format_pixel(0, max_y));
  std::println("bottom-right: {}", format_pixel(max_x, max_y));
  std::println("center: {}", format_pixel(mid_x, mid_y));
}
