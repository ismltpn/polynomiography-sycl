#pragma once

#include <glad/gl.h>
#include <stdint.h>
#include "ComputeBuffer.hpp"
namespace PolynomiographyGUI {

using namespace PolynomiographyCore;

class GLRenderer {
 public:
  GLRenderer() noexcept = default;
  void init(uint32_t width, uint32_t height);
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