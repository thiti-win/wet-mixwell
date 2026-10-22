// Turns mouse input into marbling events: drag with the left button to draw a stroke,
// click the right button to drop ink.
#pragma once
#include "scene.h"

#include <vector>

struct GLFWwindow;

// Brush settings, edited in the UI panel.
struct BrushSettings {
    float dropRadius = 0.05f;                      // canvas units (the canvas is 1 high)
    float dropColor[3] = {0.09f, 0.37f, 0.65f};    // blue, one of the reference's ink colors
    float strokeEps = 0.01f;                       // tine radius of drawn strokes
};

// What the mouse was doing last frame.
struct MouseState {
    bool drawing = false;         // left button held: a stroke is being drawn
    float last[2] = {};           // canvas position of the stroke's newest point
    bool rightWasDown = false;    // so one right click drops one drop, not one per frame
};

// Reads the mouse and appends any new events. Returns the index of the first new event
// (events.size() if nothing was added). view: the canvas area the window shows.
size_t handleMouse(GLFWwindow* window, const float view[4], const BrushSettings& brush, MouseState& mouse,
                   std::vector<GpuEvent>& events);
