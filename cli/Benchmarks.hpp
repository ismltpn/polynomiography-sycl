#pragma once

#include "Render.hpp"

void benchmark_polynomial(const PolynomiographyCore::SceneConfig& scene,
                          const PolynomiographyCore::RenderOptions& options, sycl::queue* queue,
                          int warmup, int repeats, const std::string& output);
