#pragma once
#include "nano.hpp"

namespace nano {
// Initialize the Vulkan compute device (best-effort; CPU fallback if unavailable).
void configure_vulkan();
// Vulkan SGEMM lane for multi-row linears: y = x * W^T (+ bias).
// Weights are cached on device by Tensor identity. Returns false to fall back.
bool vulkan_linear(const Matrix& x, const Tensor& w, const Tensor* bias, Matrix& y);
}  // namespace nano
