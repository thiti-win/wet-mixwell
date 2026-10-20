"""
Load scenes/*.json (the same files the Vulkan app reads) into the reference's event classes,
so the CPU and GPU versions always render exactly the same scene.

Scene format:
  {"base": {"type": "solid", "color": [r, g, b]},
   "diffusivity": D,
   "events": [   # oldest first
     {"type": "drop",   "center": [x, y], "radius": R, "color": [r, g, b]},
     {"type": "comb",   "origin": [x, y], "direction": [dx, dy], "spacing": s, "tines": n, "eps": e},
     {"type": "stroke", "points": [[x, y], ...], "eps": e},
     {"type": "wait",   "dt": t}]}
"""
import json
import numpy as np
from mixwell_ref import Drop, Comb, Stroke, Wait


def load_scene(path):
    """Returns (events, base_color, D). base_color(q) gives the paper color at points q (N,2)."""
    with open(path) as f:
        scene = json.load(f)

    base = scene["base"]
    if base["type"] != "solid":
        raise ValueError(f"unknown base type {base['type']!r}")
    paper = np.array(base["color"], float)
    base_color = lambda q: np.tile(paper, (len(q), 1))

    events = []
    for e in scene["events"]:
        kind = e["type"]
        if kind == "drop":
            events.append(Drop(tuple(e["center"]), e["radius"], tuple(e["color"])))
        elif kind == "comb":
            events.append(Comb(tuple(e["origin"]), tuple(e["direction"]), e["spacing"], e["tines"], e["eps"]))
        elif kind == "stroke":
            events.append(Stroke([np.array(p, float) for p in e["points"]], e["eps"]))
        elif kind == "wait":
            events.append(Wait(e["dt"]))
        else:
            raise ValueError(f"unknown event type {kind!r}")
    return events, base_color, scene.get("diffusivity", 0.0)
