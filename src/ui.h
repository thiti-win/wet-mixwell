// The on-screen panel (Dear ImGui): GPU timings and settings; later the brush controls.
#pragma once
#include "interaction.h"
#include "renderer.h"

struct GLFWwindow;

void initUi(const VkContext& ctx, GLFWwindow* window);
void shutdownUi();

#include <optional>

// What the user asked for in the panel this frame (keys can ask for the same things).
struct UiActions {
    bool clear = false;
    std::optional<CombDirection> comb;   // a comb pass, if a comb button was pressed
    bool wait = false;
};

// Builds this frame's panel; the result is drawn by drawFrame. The checkbox and sliders
// edit `vsync`, `brush` and `diffusivity` directly; buttons are returned as actions.
UiActions buildUi(const VkContext& ctx, const Renderer& r, bool& vsync, BrushSettings& brush, float& diffusivity);
