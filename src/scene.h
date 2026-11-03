// A marbling scene: the base paper color and the events (ink drops, combs, strokes,
// waits) in the order the artist did them. Loaded from scenes/*.json.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

// Event types. Must match the constants in shaders/walk.comp.
enum EventType : uint32_t { kEventWait = 0, kEventDrop = 1, kEventComb = 2, kEventSegment = 3 };

// Most events a scene can hold (the GPU event buffer is this big: 80 bytes each, 5 MB).
constexpr uint32_t kMaxEvents = 65536;

// One event exactly as the GPU reads it: 80 bytes, the same layout as `Event` in
// walk.comp (std430 rules: a vec4 is 16 bytes, aligned to 16). What the fields hold
// depends on the type:
//   DROP: p0.xy = center, p0.z = radius, color.rgb = ink color
//   COMB: p0.xy = origin (middle of the comb), p0.zw = direction of motion (length 1),
//         p1.x = tine spacing, p1.y = number of tines, p1.z = tine radius eps
//   SEGMENT: one straight piece of a stroke: p0.xy = start a, p0.zw = end b, p1.z = eps,
//            strokeStart = index of the stroke's first segment, aabb = bounding box of the
//            stroke's points up to this segment (min x, min y, max x, max y)
//   WAIT: time passes and the ink spreads: p0.x = dt (the spread also uses the scene's D)
struct GpuEvent {
    uint32_t type = 0, flags = 0, strokeStart = 0, pad1 = 0;   // the pad keeps p0 at byte 16
    float p0[4] = {};
    float p1[4] = {};
    float color[4] = {};
    float aabb[4] = {};
};
static_assert(sizeof(GpuEvent) == 80, "must match the Event struct in walk.comp");

struct Scene {
    float baseColor[4] = {0.96f, 0.945f, 0.90f, 1.0f};   // paper color where no ink is found
    float diffusivity = 0.0f;                            // D: how fast ink spreads during waits
    std::vector<GpuEvent> events;                        // oldest first
};

// Appends one straight piece (a to b) of a stroke. strokeStart is the index of the stroke's
// first segment. The new segment's aabb covers the stroke so far, so a sample far from it can
// skip this segment and all earlier ones of the stroke with one test.
void appendStrokeSegment(std::vector<GpuEvent>& events, uint32_t strokeStart, const float a[2], const float b[2],
                         float eps);

// Reads a scene file. Throws std::runtime_error with a readable message on problems.
Scene loadScene(const std::string& path);

// Writes a scene file that loadScene and the Python reference's load_scene can read.
// Segments that continue each other (same eps, each starting where the last ended) are
// written as one stroke again. Throws std::runtime_error if the file can't be written.
void saveScene(const std::string& path, const Scene& scene, const std::string& comment);
