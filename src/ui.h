// The on-screen panel (Dear ImGui): GPU timings and settings; later the brush controls.
#pragma once
#include "interaction.h"
#include "renderer.h"

struct GLFWwindow;

void initUi(const VkContext& ctx, GLFWwindow* window);
void shutdownUi();

// Builds this frame's panel; the result is drawn by drawFrame. The vsync checkbox and the
// brush controls edit `vsync` and `brush` directly. Returns true if Clear was pressed.
bool buildUi(const VkContext& ctx, const Renderer& r, bool& vsync, BrushSettings& brush);
