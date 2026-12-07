"""
GPU timing table: runs the Release app on several scenes at 1920x1080 with vsync off and
reports the median GPU time of each pass over the last 300 frames (GPU timestamp queries).

Usage, from the repo folder after `cmake --workflow --preset release`:
  python tools/benchmark.py [--frames 2000] [--exe build/Release/wet_mixwell.exe]

Measure plugged in, with no other program using the GPU: on battery or next to another GPU
program the same scenes take about 2x longer. On one slow day the GPU memory clock also read
lower (see the README). The tool checks all three and writes the conditions next to the table
(build/benchmark.md).
"""
import argparse
import re
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCENES = ["drops", "stones", "combs", "stroke", "drawn", "scribbles", "marbling", "diffusion", "heavy"]
PASSES = ["walk", "resolve", "copy to screen", "UI overlay"]
# Below this share of its maximum, the memory clock makes timings incomparable. Seen so far:
# 0.75 on a slow day (heavy scenes 70% slower), 0.92 to 1.0 on normal days. Even on a normal
# day single readings dip to 0.75 for a moment (2026-12-07), so the check uses the median.
MIN_MEMORY_CLOCK_SHARE = 0.85


def memory_clock_under_load(readings=10):
    """The GPU memory clock during a heavy scene (median of several readings, half a second
    apart) and its maximum, in MHz. It can sit lower on some days although the laptop is
    plugged in, which slows heavy scenes a lot while light ones don't notice, so it has to be
    read under load."""
    cmd = [str(ROOT / "build" / "Release" / "wet_mixwell.exe"), "--scene", "scenes/scribbles.json",
           "--frames", "100000", "--no-vsync", "--hidden"]
    app = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(3.0)                                            # past startup, into the frames
    query = ["nvidia-smi", "--query-gpu=clocks.mem,clocks.max.memory", "--format=csv,noheader,nounits"]
    memory = []
    for _ in range(readings):
        now, max_memory = map(float, subprocess.run(query, capture_output=True, text=True).stdout.split(","))
        memory.append(now)
        time.sleep(0.5)
    app.terminate()
    app.wait()
    return sorted(memory)[len(memory) // 2], max_memory


def conditions():
    """GPU, driver, power source, memory clock under load and other GPU programs, as (text, warnings)."""
    query = ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]
    gpu = subprocess.run(query, capture_output=True, text=True).stdout.strip()
    others = subprocess.run(["nvidia-smi", "--query-compute-apps=name", "--format=csv,noheader"],
                            capture_output=True, text=True).stdout.strip()
    battery = subprocess.run(["powershell", "-NoProfile", "-Command",
                              "(Get-CimInstance Win32_Battery | Select-Object -First 1).BatteryStatus"],
                             capture_output=True, text=True).stdout.strip()
    power = {"1": "on battery", "2": "plugged in"}.get(battery, f"unknown ({battery or 'no battery'})")
    warnings = []
    if power == "on battery":
        warnings.append("on battery: the GPU is power-limited, times will be too high")
    if others:
        warnings.append(f"other programs are using the GPU: {others}")
    memory, max_memory = memory_clock_under_load()
    if memory < MIN_MEMORY_CLOCK_SHARE * max_memory:
        warnings.append(f"GPU memory clock under load is {memory:.0f} of {max_memory:.0f} MHz (median): heavy scenes "
                        "may be slower (one such day: scribbles.json 11.8 instead of 7.0 ms)")
    text = (f"{gpu} | power: {power}, memory clock under load {memory:.0f} of {max_memory:.0f} MHz | "
            f"other GPU programs: {others or 'none'} | {date.today()}")
    return text, warnings


def run_scene(exe, scene, frames, extra=()):
    """extra: more app options, e.g. ("--cutoff", "10")."""
    cmd = [str(exe), "--scene", f"scenes/{scene}.json", "--frames", str(frames), "--no-vsync", "--hidden", *extra]
    out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True).stdout
    events = int(re.search(r"\((\d+) events\)", out).group(1))
    summary = out.split("):", 1)[1].splitlines()[0]          # "walk 1.5 ms | resolve 0.05 ms | ..."
    times = {name.strip(): float(ms) for name, ms in re.findall(r"([a-zA-Z ]+?) ([\d.]+) ms", summary)}
    return events, [times[p] for p in PASSES]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frames", type=int, default=2000)
    parser.add_argument("--exe", type=Path, default=ROOT / "build" / "Release" / "wet_mixwell.exe")
    args = parser.parse_args()

    env, warnings = conditions()
    for w in warnings:
        print(f"WARNING: {w}")
    lines = [f"GPU time per pass in ms (1920x1080, 1 sample per pixel per frame, vsync off, median of "
             f"the last 300 of {args.frames} frames, Release build)", "", env, "",
             "| Scene | Events | " + " | ".join(PASSES) + " | Sum |",
             "| --- | ---: |" + " ---: |" * (len(PASSES) + 1)]
    for scene in SCENES:
        events, times = run_scene(args.exe.resolve(), scene, args.frames)
        lines.append(f"| `{scene}.json` | {events} | " + " | ".join(f"{t:.3f}" for t in times) + f" | {sum(times):.3f} |")
        print(lines[-1])
    if warnings:
        lines += [""] + [f"WARNING: {w}" for w in warnings]
    out = ROOT / "build" / "benchmark.md"
    out.write_text("\n".join(lines) + "\n")
    print(f"\n{env}\nwritten to {out}")


if __name__ == "__main__":
    main()
