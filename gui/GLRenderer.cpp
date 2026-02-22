#include "GLRenderer.hpp"
#include <expected>
#include <print>
#include <string>

namespace PolynomiographyGUI {

static const char* vShader = R"(#version 450 core
layout (location = 0) in vec2 pos;
out vec2 TexCoords;
void main() {
    TexCoords = vec2(pos.x * 0.5 + 0.5, 1.0 - (pos.y * 0.5 + 0.5)); 
    gl_Position = vec4(pos, 0.0, 1.0);
})";
static const char* fShader = R"(#version 450 core
out vec4 FragColor;
in vec2 TexCoords;
uniform sampler2D screenTexture; // This is your SYCL data
void main() {
    FragColor = texture(screenTexture, TexCoords);
})";

static std::expected<void, std::string> checkCompileErrors(GLuint shader, const std::string& type);

void GLRenderer::init(uint32_t width, uint32_t height) {
  if (initialized) { throw std::runtime_error("GLRenderer error, already initialized!"); }
  this->width = width;
  this->height = height;
  glDisable(GL_CULL_FACE);
  glDisable(GL_DEPTH_TEST);
  float quadVertices[] = {-1.f, -1.f, 1.f, -1.f, 1.f, 1.f, -1.f, -1.f, 1.f, 1.f, -1.f, 1.f};
  glGenVertexArrays(1, &vao);
  glBindVertexArray(vao);
  glGenBuffers(1, &vbo);
  glBindBuffer(GL_ARRAY_BUFFER, vbo);
  glBufferData(GL_ARRAY_BUFFER, sizeof(quadVertices), quadVertices, GL_STATIC_DRAW);
  glEnableVertexAttribArray(0);
  glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 2 * sizeof(float), (void*)0);
  GLuint vs = glCreateShader(GL_VERTEX_SHADER);
  glShaderSource(vs, 1, &vShader, nullptr);
  glCompileShader(vs);
  std::expected<void, std::string> compileSuccess = checkCompileErrors(vs, "VERTEX");
  if (!compileSuccess) { throw std::runtime_error(compileSuccess.error()); }
  GLuint fs = glCreateShader(GL_FRAGMENT_SHADER);
  glShaderSource(fs, 1, &fShader, nullptr);
  glCompileShader(fs);
  compileSuccess = checkCompileErrors(fs, "FRAGMENT");
  if (!compileSuccess) { throw std::runtime_error(compileSuccess.error()); }
  shaderProgram = glCreateProgram();
  glAttachShader(shaderProgram, vs);
  glAttachShader(shaderProgram, fs);
  glLinkProgram(shaderProgram);
  compileSuccess = checkCompileErrors(shaderProgram, "PROGRAM");
  if (!compileSuccess) { throw std::runtime_error(compileSuccess.error()); }
  glClearColor(0.1f, 0.8f, 0.1f, 1.0f);
  glGenTextures(1, &tex);
  glBindTexture(GL_TEXTURE_2D, tex);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
  glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, width, height, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
  glBindTexture(GL_TEXTURE_2D, 0);
  glDeleteShader(vs);
  glDeleteShader(fs);
  initialized = true;
}

void GLRenderer::render_buffer(const ComputeBuffer* buffer) {
  if (!initialized) { throw std::runtime_error("GLRenderer error, not initialized!"); }
  if (this->width == 0 || this->height == 0) {
    std::println("Error: Renderer dimensions are zero!");
    return;
  }
  glUseProgram(shaderProgram);
  glUniform1i(glGetUniformLocation(shaderProgram, "screenTexture"), 0);
  // GLint widthLoc = glGetUniformLocation(shaderProgram, "width");
  // glUniform1ui(widthLoc, width);
  glActiveTexture(GL_TEXTURE0);
  glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
  glBindTexture(GL_TEXTURE_2D, tex);
  glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
  glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, width, height, GL_RGBA, GL_UNSIGNED_BYTE, buffer->read_ptr());
  glBindVertexArray(vao);
  glDrawArrays(GL_TRIANGLES, 0, 6);
}

static std::expected<void, std::string> checkCompileErrors(GLuint shader, const std::string& type) {
  GLint success;
  GLchar infoLog[1024];
  if (type != "PROGRAM") {
    glGetShaderiv(shader, GL_COMPILE_STATUS, &success);
    if (!success) {
      glGetShaderInfoLog(shader, 1024, nullptr, infoLog);
      return std::unexpected(std::format("Shader compilation error ({}): {}", type, infoLog));
    }
  } else {
    glGetProgramiv(shader, GL_LINK_STATUS, &success);
    if (!success) {
      glGetProgramInfoLog(shader, 1024, nullptr, infoLog);
      return std::unexpected(std::format("Program linking error: {}", infoLog));
    }
  }
  return {};
}

}  // namespace PolynomiographyGUI
