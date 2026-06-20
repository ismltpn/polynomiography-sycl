#pragma once

#include <glad/gl.h>
#include <array>
#include <stdint.h>
#include "ComputeBuffer.hpp"
namespace PolynomiographyGUI {

using namespace PolynomiographyCore;

class GLRenderer {
 public:
  GLRenderer() noexcept = default;
  double upload_ms = 0;
  double draw_ms = 0;
  void init(uint32_t width, uint32_t height);
  void destroy();
  void render_image(const unsigned char* pixels, uint32_t w, uint32_t h, bool updated,
                    std::array<float, 4> view = {0, 0, 1, 1});
  void render_buffer(const ComputeBuffer* buffer, bool updated);

 private:
  GLuint vao = 0;
  GLuint vbo = 0;
  GLuint shader_program = 0;
  GLuint tex;
  uint32_t width = 0;
  uint32_t height = 0;
  bool initialized = false;
};

}  // namespace PolynomiographyGUI
