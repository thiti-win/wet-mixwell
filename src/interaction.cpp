#include "interaction.h"

#include <GLFW/glfw3.h>
#include <imgui.h>

#include <algorithm>
#include <cmath>

namespace {

// A stroke gets a new point once the cursor has moved this far (canvas units; the canvas
// is 1 high, so about 4 pixels at 1080p). Every segment costs walk time, so not too many.
constexpr float kMinStrokeStep = 0.004f;

// Upper limit on a comb's tines: each tine costs walk time for every pixel.
constexpr int kMaxCombTines = 512;

// The cursor's position on the canvas. The picture fills the window, so the cursor's
// position as a fraction of the window size maps straight into the view rectangle.
void cursorOnCanvas(GLFWwindow* window, const float view[4], float out[2]) {
    double x = 0.0, y = 0.0;
    glfwGetCursorPos(window, &x, &y);
    int width = 1, height = 1;
    glfwGetWindowSize(window, &width, &height);
    out[0] = view[0] + static_cast<float>(x / width) * (view[2] - view[0]);
    out[1] = view[1] + static_cast<float>(y / height) * (view[3] - view[1]);
}

}  // namespace

GpuEvent makeComb(const BrushSettings& brush, const float view[4], CombDirection direction) {
    bool horizontal = direction == CombDirection::Right || direction == CombDirection::Left;
    bool shifted = brush.combShift && (direction == CombDirection::Left || direction == CombDirection::Up);
    float dx = direction == CombDirection::Right ? 1.0f : direction == CombDirection::Left ? -1.0f : 0.0f;
    float dy = direction == CombDirection::Down ? 1.0f : direction == CombDirection::Up ? -1.0f : 0.0f;

    // The tines are spread across the motion: over the view's height for a horizontal pass,
    // its width for a vertical one, plus 20% so the edges are covered too (as in gel_git).
    float across = horizontal ? view[3] - view[1] : view[2] - view[0];
    int tines = std::clamp(static_cast<int>(1.2f * across / brush.combSpacing), 1, kMaxCombTines);

    GpuEvent comb;
    comb.type = kEventComb;
    comb.p0[0] = 0.5f * (view[0] + view[2]);   // origin: the middle of the view...
    comb.p0[1] = 0.5f * (view[1] + view[3]);
    if (shifted) comb.p0[horizontal ? 1 : 0] += 0.5f * brush.combSpacing;   // ...or half a spacing off
    comb.p0[2] = dx;                           // direction of motion (length 1)
    comb.p0[3] = dy;
    comb.p1[0] = brush.combSpacing;
    comb.p1[1] = static_cast<float>(tines);
    comb.p1[2] = brush.combEps;
    return comb;
}

GpuEvent makeWait(float dt) {
    GpuEvent wait;
    wait.type = kEventWait;
    wait.p0[0] = dt;
    return wait;
}

void handleMouse(GLFWwindow* window, const float view[4], const BrushSettings& brush, MouseState& mouse,
                 std::vector<GpuEvent>& events, std::vector<size_t>& undoMarks) {
    bool full = events.size() >= kMaxEvents;
    bool overPanel = ImGui::GetIO().WantCaptureMouse;   // clicks on the UI panel aren't for the canvas
    bool left = glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS;
    bool right = glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS;
    float p[2];
    cursorOnCanvas(window, view, p);

    // Right click: one ink drop at the cursor (only on the frame the button goes down).
    if (right && !mouse.rightWasDown && !overPanel && !full) {
        GpuEvent drop;
        drop.type = kEventDrop;
        drop.p0[0] = p[0];
        drop.p0[1] = p[1];
        drop.p0[2] = brush.dropRadius;
        for (int c = 0; c < 3; ++c) drop.color[c] = brush.dropColor[c];
        undoMarks.push_back(events.size());
        events.push_back(drop);
    }
    mouse.rightWasDown = right;

    // Left drag: a stroke. Pressing starts it at the cursor; each time the cursor has moved
    // far enough, one straight segment from the previous point to here is added.
    if (left && !mouse.drawing) {
        if (!overPanel) {
            mouse.drawing = true;
            mouse.strokeHasSegment = false;
            mouse.last[0] = p[0];
            mouse.last[1] = p[1];
        }
    } else if (left && mouse.drawing) {
        float dx = p[0] - mouse.last[0], dy = p[1] - mouse.last[1];
        if (dx * dx + dy * dy >= kMinStrokeStep * kMinStrokeStep && events.size() < kMaxEvents) {
            if (!mouse.strokeHasSegment) undoMarks.push_back(events.size());   // undo removes the whole stroke
            mouse.strokeHasSegment = true;
            GpuEvent segment;
            segment.type = kEventSegment;
            segment.p0[0] = mouse.last[0];
            segment.p0[1] = mouse.last[1];
            segment.p0[2] = p[0];
            segment.p0[3] = p[1];
            segment.p1[2] = brush.strokeEps;
            events.push_back(segment);
            mouse.last[0] = p[0];
            mouse.last[1] = p[1];
        }
    } else if (!left) {
        mouse.drawing = false;
    }
}

bool handleView(GLFWwindow* window, float view[4], MouseState& mouse, double scroll) {
    bool overPanel = ImGui::GetIO().WantCaptureMouse;
    float p[2];
    cursorOnCanvas(window, view, p);
    bool changed = false;

    // Wheel: zoom around the cursor. Every corner moves toward (or away from) the point
    // under the cursor by the same factor, so that point stays put. One notch = 15%.
    if (scroll != 0.0 && !overPanel) {
        float factor = std::pow(0.85f, static_cast<float>(scroll));
        float height = (view[3] - view[1]) * factor;
        if (height > 1e-5f && height < 100.0f) {   // beyond 1e-5, 32-bit positions get too coarse
            for (int i = 0; i < 4; ++i) view[i] = p[i % 2] + (view[i] - p[i % 2]) * factor;
            changed = true;
        }
    }

    // Middle drag: pan. The canvas point grabbed at the press stays under the cursor.
    bool middle = glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_MIDDLE) == GLFW_PRESS;
    if (middle && !mouse.panning) {
        if (!overPanel) {
            mouse.panning = true;
            mouse.grab[0] = p[0];
            mouse.grab[1] = p[1];
        }
    } else if (middle && mouse.panning) {
        float dx = mouse.grab[0] - p[0], dy = mouse.grab[1] - p[1];
        if (dx != 0.0f || dy != 0.0f) {
            view[0] += dx;
            view[2] += dx;
            view[1] += dy;
            view[3] += dy;
            changed = true;
        }
    } else if (!middle) {
        mouse.panning = false;
    }
    return changed;
}
