#include "scene.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <stdexcept>

using json = nlohmann::json;
using ordered_json = nlohmann::ordered_json;   // keeps keys in the order we write them

namespace {
// Copies the first n numbers of a JSON array like [0.5, 0.25] into out.
void readFloats(const json& array, float* out, size_t n) {
    for (size_t i = 0; i < n; ++i) out[i] = array.at(i).get<float>();
}

// The shortest decimal that reads back as the same float. 0.53f is really
// 0.529999971...; written this way it stays "0.53" in the file.
double tidy(float value) {
    char text[32];
    auto result = std::to_chars(text, text + sizeof(text), value);
    *result.ptr = '\0';
    return std::strtod(text, nullptr);
}

ordered_json numbers(const float* values, size_t n) {
    ordered_json array = ordered_json::array();
    for (size_t i = 0; i < n; ++i) array.push_back(tidy(values[i]));
    return array;
}

// Is segment b part of the same stroke as segment a?
bool continues(const GpuEvent& a, const GpuEvent& b) {
    return b.type == kEventSegment && b.strokeStart == a.strokeStart;
}
}  // namespace

void appendStrokeSegment(std::vector<GpuEvent>& events, uint32_t strokeStart, const float a[2], const float b[2],
                         float eps) {
    GpuEvent segment;
    segment.type = kEventSegment;
    segment.strokeStart = strokeStart;
    segment.p0[0] = a[0];
    segment.p0[1] = a[1];
    segment.p0[2] = b[0];
    segment.p0[3] = b[1];
    segment.p1[2] = eps;
    float box[4] = {std::min(a[0], b[0]), std::min(a[1], b[1]), std::max(a[0], b[0]), std::max(a[1], b[1])};
    if (events.size() > strokeStart) {   // the stroke already has segments: grow their box
        const float* earlier = events.back().aabb;
        box[0] = std::min(box[0], earlier[0]);
        box[1] = std::min(box[1], earlier[1]);
        box[2] = std::max(box[2], earlier[2]);
        box[3] = std::max(box[3], earlier[3]);
    }
    std::copy(box, box + 4, segment.aabb);
    events.push_back(segment);
}

Scene loadScene(const std::string& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("cannot open scene " + path + " (run from the repo folder, or pass --scene)");

    Scene scene;
    try {
        json root = json::parse(file);

        const json& base = root.at("base");
        if (base.at("type") != "solid") throw std::runtime_error("unknown base type " + base.at("type").dump());
        readFloats(base.at("color"), scene.baseColor, 3);
        scene.diffusivity = root.value("diffusivity", 0.0f);

        for (const json& e : root.at("events")) {
            std::string type = e.at("type");
            GpuEvent ev;
            if (type == "drop") {
                ev.type = kEventDrop;
                readFloats(e.at("center"), ev.p0, 2);
                ev.p0[2] = e.at("radius").get<float>();
                readFloats(e.at("color"), ev.color, 3);
            } else if (type == "comb") {
                ev.type = kEventComb;
                readFloats(e.at("origin"), ev.p0, 2);
                float dir[2];
                readFloats(e.at("direction"), dir, 2);
                float length = std::hypot(dir[0], dir[1]);
                if (length == 0.0f) throw std::runtime_error("comb direction must not be (0, 0)");
                ev.p0[2] = dir[0] / length;   // stored with length 1, so the shader needn't normalize
                ev.p0[3] = dir[1] / length;
                ev.p1[0] = e.at("spacing").get<float>();
                ev.p1[1] = static_cast<float>(e.at("tines").get<int>());
                ev.p1[2] = e.at("eps").get<float>();
            } else if (type == "stroke") {
                // A freehand stroke is a polyline. Each straight piece becomes one SEGMENT
                // event, in drawing order, so the walk undoes the last piece first.
                const json& points = e.at("points");
                if (points.size() < 2) throw std::runtime_error("a stroke needs at least 2 points");
                float eps = e.at("eps").get<float>();
                uint32_t strokeStart = static_cast<uint32_t>(scene.events.size());
                for (size_t i = 0; i + 1 < points.size(); ++i) {
                    float a[2], b[2];
                    readFloats(points[i], a, 2);       // where this piece starts
                    readFloats(points[i + 1], b, 2);   // where it ends
                    appendStrokeSegment(scene.events, strokeStart, a, b, eps);
                }
                continue;   // the segments are already added
            } else if (type == "wait") {
                ev.type = kEventWait;
                ev.p0[0] = e.at("dt").get<float>();
            } else {
                throw std::runtime_error("event type '" + type + "' is not supported yet");
            }
            scene.events.push_back(ev);
        }
    } catch (const json::exception& err) {   // bad syntax, missing key, wrong value type
        throw std::runtime_error(path + ": " + err.what());
    }
    if (scene.events.size() > kMaxEvents)
        throw std::runtime_error(path + ": more than " + std::to_string(kMaxEvents) + " events");
    return scene;
}

void saveScene(const std::string& path, const Scene& scene, const std::string& comment) {
    std::vector<ordered_json> events;
    for (size_t i = 0; i < scene.events.size(); ++i) {
        const GpuEvent& e = scene.events[i];
        ordered_json out;
        if (e.type == kEventDrop) {
            out["type"] = "drop";
            out["center"] = numbers(e.p0, 2);
            out["radius"] = tidy(e.p0[2]);
            out["color"] = numbers(e.color, 3);
        } else if (e.type == kEventComb) {
            out["type"] = "comb";
            out["origin"] = numbers(e.p0, 2);
            out["direction"] = numbers(e.p0 + 2, 2);
            out["spacing"] = tidy(e.p1[0]);
            out["tines"] = static_cast<int>(e.p1[1]);
            out["eps"] = tidy(e.p1[2]);
        } else if (e.type == kEventWait) {
            out["type"] = "wait";
            out["dt"] = tidy(e.p0[0]);
        } else if (e.type == kEventSegment) {
            // A stroke: this segment plus every following one that continues it.
            ordered_json points = ordered_json::array({numbers(e.p0, 2), numbers(e.p0 + 2, 2)});
            while (i + 1 < scene.events.size() && continues(scene.events[i], scene.events[i + 1])) {
                ++i;
                points.push_back(numbers(scene.events[i].p0 + 2, 2));
            }
            out["type"] = "stroke";
            out["points"] = points;
            out["eps"] = tidy(e.p1[2]);
        }
        events.push_back(out);
    }

    // One event per line, the same layout as save_scene in reference/scene_io.py.
    std::ofstream file(path);
    if (!file) throw std::runtime_error("cannot write " + path);
    ordered_json base = {{"type", "solid"}, {"color", numbers(scene.baseColor, 3)}};
    file << "{\n  \"comment\": " << ordered_json(comment).dump() << ",\n";
    file << "  \"base\": " << base.dump() << ",\n";
    file << "  \"diffusivity\": " << ordered_json(tidy(scene.diffusivity)).dump() << ",\n";
    file << "  \"events\": [";
    for (size_t i = 0; i < events.size(); ++i) file << (i == 0 ? "\n    " : ",\n    ") << events[i].dump();
    file << "\n  ]\n}\n";
    if (!file) throw std::runtime_error("error while writing " + path);
}
