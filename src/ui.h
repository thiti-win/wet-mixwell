// The on-screen panel (Dear ImGui): GPU timings, brush and diffusion controls, scene files.
#pragma once
#include "interaction.h"
#include "renderer.h"

#include <optional>
#include <string>

struct GLFWwindow;

void initUi(const VkContext& ctx, GLFWwindow* window);
void shutdownUi();

// Everything the panel edits that lives from frame to frame.
struct UiState {
    bool vsync = true;
    BrushSettings brush;
    int maxSamples = 0;                           // stop the average at this many samples (0 = no limit)
    char scenePath[256] = "scenes/my_scene.json"; // file for Save / Load
    std::string status;                           // result of the last save or load
};

// What the user asked for in the panel this frame (keys can ask for the same things).
struct UiActions {
    bool clear = false;
    bool undo = false;
    std::optional<CombDirection> comb;   // a comb pass, if a comb button was pressed
    bool wait = false;
    bool save = false;
    bool load = false;
    bool restart = false;                // restart the average
    bool resetView = false;
};

// Builds this frame's panel; the result is drawn by drawFrame. Sliders and checkboxes edit
// `state` and `diffusivity` directly; buttons are returned as actions.
UiActions buildUi(const VkContext& ctx, const Renderer& r, UiState& state, float& diffusivity);
