#include "scene.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <fstream>
#include <stdexcept>

using json = nlohmann::json;

namespace {
// Copies the first n numbers of a JSON array like [0.5, 0.25] into out.
void readFloats(const json& array, float* out, size_t n) {
    for (size_t i = 0; i < n; ++i) out[i] = array.at(i).get<float>();
}
}  // namespace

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
                for (size_t i = 0; i + 1 < points.size(); ++i) {
                    GpuEvent segment;
                    segment.type = kEventSegment;
                    readFloats(points[i], segment.p0, 2);         // a: where this piece starts
                    readFloats(points[i + 1], segment.p0 + 2, 2); // b: where it ends
                    segment.p1[2] = eps;
                    scene.events.push_back(segment);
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
