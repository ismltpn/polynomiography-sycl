#include "GLRenderer.hpp"
#include <expected>
#include <chrono>
#include <print>
#include <string>

namespace PolynomiographyGUI {

static const char* v_shader = R"(#version 450 core
layout (location = 0) in vec2 pos;
out vec2 TexCoords;
void main() {
    TexCoords = vec2(pos.x * 0.5 + 0.5, 1.0 - (pos.y * 0.5 + 0.5)); 
    gl_Position = vec4(pos, 0.0, 1.0);
})";
static const char* f_shader = R"(#version 450 core
out vec4 FragColor;
in vec2 TexCoords;
uniform sampler2D screenTexture; // This is your SYCL data
uniform vec4 view_transform;
void main() {
    vec2 uv = TexCoords * view_transform.zw + view_transform.xy;
    if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) discard;
    FragColor = texture(screenTexture, uv);
})";

static std::expected<void, std::string> check_compile_errors(GLuint shader, const std::string& type);

void GLRenderer::init(uint32_t width, uint32_t height) {
  if (initialized) { throw std::runtime_error("GLRenderer error, already initialized!"); }
  this->width = width;
  this->height = height;
  glDisable(GL_CULL_FACE);
  glDisable(GL_DEPTH_TEST);
  float quad_vertices[] = {-1.f, -1.f, 1.f, -1.f, 1.f, 1.f, -1.f, -1.f, 1.f, 1.f, -1.f, 1.f};
  glGenVertexArrays(1, &vao);
  glBindVertexArray(vao);
  glGenBuffers(1, &vbo);
  glBindBuffer(GL_ARRAY_BUFFER, vbo);
  glBufferData(GL_ARRAY_BUFFER, sizeof(quad_vertices), quad_vertices, GL_STATIC_DRAW);
  glEnableVertexAttribArray(0);
  glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 2 * sizeof(float), (void*)0);
  GLuint vs = glCreateShader(GL_VERTEX_SHADER);
  glShaderSource(vs, 1, &v_shader, nullptr);
  glCompileShader(vs);
  std::expected<void, std::string> compile_success = check_compile_errors(vs, "VERTEX");
  if (!compile_success) { throw std::runtime_error(compile_success.error()); }
  GLuint fs = glCreateShader(GL_FRAGMENT_SHADER);
  glShaderSource(fs, 1, &f_shader, nullptr);
  glCompileShader(fs);
  compile_success = check_compile_errors(fs, "FRAGMENT");
  if (!compile_success) { throw std::runtime_error(compile_success.error()); }
  shader_program = glCreateProgram();
  glAttachShader(shader_program, vs);
  glAttachShader(shader_program, fs);
  glLinkProgram(shader_program);
  compile_success = check_compile_errors(shader_program, "PROGRAM");
  if (!compile_success) { throw std::runtime_error(compile_success.error()); }
  glClearColor(0.06f, 0.06f, 0.06f, 1.0f);
  glGenTextures(1, &tex);
  glBindTexture(GL_TEXTURE_2D, tex);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
  glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, width, height, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
  glBindTexture(GL_TEXTURE_2D, 0);
  glDeleteShader(vs);
  glDeleteShader(fs);
  initialized = true;
}

void GLRenderer::destroy() {
  if (!initialized) return;
  glDeleteTextures(1, &tex);
  glDeleteBuffers(1, &vbo);
  glDeleteVertexArrays(1, &vao);
  glDeleteProgram(shader_program);
  initialized = false;
}

void GLRenderer::render_buffer(const ComputeBuffer* buffer, bool updated) {
  auto dims = buffer->get_dims();
  render_image(static_cast<const unsigned char*>(buffer->read_ptr()), dims.width, dims.height, updated);
}

void GLRenderer::render_image(const unsigned char* pixels, uint32_t w, uint32_t h, bool updated,
                              std::array<float, 4> view) {
  if (!initialized) { throw std::runtime_error("GLRenderer error, not initialized!"); }
  if (this->width == 0 || this->height == 0) {
    std::println("Error: Renderer dimensions are zero!");
    return;
  }
  glUseProgram(shader_program);
  glUniform1i(glGetUniformLocation(shader_program, "screenTexture"), 0);
  glUniform4fv(glGetUniformLocation(shader_program, "view_transform"), 1, view.data());
  // GLint widthLoc = glGetUniformLocation(shader_program, "width");
  // glUniform1ui(widthLoc, width);
  glActiveTexture(GL_TEXTURE0);
  glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
  glBindTexture(GL_TEXTURE_2D, tex);
  glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
  if (updated) {
    auto start = std::chrono::steady_clock::now();
    if (width != w || height != h) {
      width = w;
      height = h;
      glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, width, height, 0, GL_RGBA, GL_UNSIGNED_BYTE, pixels);
    } else {
      glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, width, height, GL_RGBA, GL_UNSIGNED_BYTE, pixels);
    }
    upload_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  }
  glBindVertexArray(vao);
  auto start = std::chrono::steady_clock::now();
  glDrawArrays(GL_TRIANGLES, 0, 6);
  draw_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

static std::expected<void, std::string> check_compile_errors(GLuint shader, const std::string& type) {
  GLint success;
  GLchar info_log[1024];
  if (type != "PROGRAM") {
    glGetShaderiv(shader, GL_COMPILE_STATUS, &success);
    if (!success) {
      glGetShaderInfoLog(shader, 1024, nullptr, info_log);
      return std::unexpected(std::format("Shader compilation error ({}): {}", type, info_log));
    }
  } else {
    glGetProgramiv(shader, GL_LINK_STATUS, &success);
    if (!success) {
      glGetProgramInfoLog(shader, 1024, nullptr, info_log);
      return std::unexpected(std::format("Program linking error: {}", info_log));
    }
  }
  return {};
}

}  // namespace PolynomiographyGUI
