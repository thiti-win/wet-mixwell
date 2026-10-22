// Turns user input into marbling events: drag with the left button to draw a stroke,
// click the right button to drop ink; combs and waits come from buttons and keys.
#pragma once
#include "scene.h"

#include <vector>

struct GLFWwindow;

// Brush settings, edited in the UI panel.
struct BrushSettings {
    float dropRadius = 0.05f;                      // canvas units (the canvas is 1 high)
    float dropColor[3] = {0.09f, 0.37f, 0.65f};    // blue, one of the reference's ink colors
    float strokeEps = 0.01f;                       // tine radius of drawn strokes
    float combSpacing = 0.06f;                     // distance between a comb's tines
    float combEps = 0.012f;                        // tine radius of combs
    float waitDt = 1.0f;                           // length of a wait (the spread is sqrt(2 D dt))
};

enum class CombDirection { Right, Left, Down, Up };

// A comb pass across the whole view, centered on it, with enough tines to cover what is
// visible. Left and Up combs are shifted by half a tine spacing, as in the reference's
// gel_git(): Right then Left gives the Gel-Git pattern.
GpuEvent makeComb(const BrushSettings& brush, const float view[4], CombDirection direction);

// Time passes: the ink spreads by sqrt(2 D dt).
GpuEvent makeWait(float dt);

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
