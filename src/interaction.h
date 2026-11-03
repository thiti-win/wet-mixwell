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
    bool combShift = true;                         // shift Left/Up combs by half a spacing
    float waitDt = 1.0f;                           // length of a wait (the spread is sqrt(2 D dt))
};

enum class CombDirection { Right, Left, Down, Up };

// A comb pass across the whole view, centered on it, with enough tines to cover what is
// visible. With combShift, Left and Up combs are shifted by half a tine spacing, as in the
// reference's gel_git(): Right then Left gives the Gel-Git pattern. Without it, Left runs
// in Right's tracks and undoes it exactly (marbling flow is reversible).
GpuEvent makeComb(const BrushSettings& brush, const float view[4], CombDirection direction);

// Time passes: the ink spreads by sqrt(2 D dt).
GpuEvent makeWait(float dt);

// What the mouse was doing last frame.
struct MouseState {
    bool drawing = false;          // left button held: a stroke is being drawn
    bool strokeHasSegment = false; // the current stroke has added at least one segment
    uint32_t strokeStart = 0;      // event index of the current stroke's first segment
    float last[2] = {};            // canvas position of the stroke's newest point
    bool rightWasDown = false;     // so one right click drops one drop, not one per frame
    bool panning = false;          // middle button held: the view is being dragged
    float grab[2] = {};            // canvas point that stays under the cursor while panning
};

// Reads the mouse and appends any new events (drops, stroke segments). view: the canvas
// area the window shows. undoMarks gets the event count from before each new drop or
// stroke, so undo can remove a whole stroke at once.
void handleMouse(GLFWwindow* window, const float view[4], const BrushSettings& brush, MouseState& mouse,
                 std::vector<GpuEvent>& events, std::vector<size_t>& undoMarks);

// Zoom and pan: the mouse wheel zooms around the cursor (scroll = wheel notches since the
// last frame), dragging with the middle button moves the view. Returns true if view changed.
bool handleView(GLFWwindow* window, float view[4], MouseState& mouse, double scroll);
