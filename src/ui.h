// The on-screen panel (Dear ImGui): GPU timings and settings; later the brush controls.
#pragma once
#include "renderer.h"

struct GLFWwindow;

void initUi(const VkContext& ctx, GLFWwindow* window);
void shutdownUi();

// Builds this frame's panel; the result is drawn by drawFrame. The vsync checkbox edits
// `vsync` directly, so the caller can see if it changed.
void buildUi(const VkContext& ctx, const Renderer& r, bool& vsync);
