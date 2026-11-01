# Wet Mixwell

Grid-free ink diffusion for real-time Vulkan marbling. Course term project (2110479 Computer
Graphics), built on *Mixwell* (James and James, ACM TOG 45(4), SIGGRAPH 2026, CC BY 4.0).

Status: Vulkan skeleton done (GPU timings per pass in an on-screen panel). Marbling on the
GPU matches the Python reference (ink drops, combs, strokes, smooth edges from averaging
jittered samples). Ink diffusion works: it matches the exact answer for a spreading edge,
and the Python reference (statistically) when mixed with stirring. Interactive marbling
works: strokes, ink drops, combs, waits, a diffusion slider, undo, saving and loading
scenes, zoom and pan. A heavy multi-pass scene with diffusion takes 4.65 ms per frame at
1080p (target 16.6 ms). Next: experiments (baselines, ablations, performance work).

## Build and run

Requirements: Windows 10/11, a GPU with Vulkan 1.3, the [LunarG Vulkan SDK](https://vulkan.lunarg.com/sdk/home),
Visual Studio 2022 Build Tools ("Desktop development with C++"), CMake 3.25 or newer.
GLFW, vk-bootstrap, VMA, Dear ImGui and nlohmann/json are downloaded automatically by CMake (the first
build takes about 1-2 minutes); shaders are compiled with the SDK's glslc during the build.

One command configures and builds (presets in `CMakePresets.json`):

```
cmake --workflow --preset release
build\Release\wet_mixwell.exe
```

For development, `cmake --workflow --preset debug` builds `build\Debug\wet_mixwell.exe`.

Drawing: **left-drag** draws a stroke, **right-click** drops ink, the **arrow keys** (or the
panel's buttons) pull a comb across the canvas in that direction (Right then Left gives the
Gel-Git pattern), and **W** (or the Wait button) lets time pass so the ink spreads. The
panel sets the drop radius and color, stroke and tine widths, tine spacing, the wait length
and the diffusivity D; **Z** (or Undo) removes the last action (a whole stroke, drop, comb
or wait), **Clear canvas** starts over, and **Save / Load** write and read scene files.
While a stroke is being drawn, D is treated as 0, so the preview stays sharp; the real D
returns when the mouse is released. The **mouse wheel** zooms around the cursor and
**middle-drag** pans: the picture is recomputed from the events, so it stays sharp at any
zoom. Under "View and samples", **max samples** with **Restart average** shows how the
average builds up (1 sample: grainy with D > 0). Unticking "shift Left/Up" makes a Left comb
run in a Right comb's tracks, and it undoes it exactly (marbling flow is reversible).
`scenes/stones.json` (60 ink drops) is a good starting canvas.

Debug builds run with the Vulkan validation layer and synchronization validation on and
print the number of validation messages at exit (target: 0). Release builds turn
validation off.

Options: `--scene FILE` picks the scene (default `scenes/drops.json`, so run from the repo
folder); `--size W H` sets the pixels computed per frame (default 1920 1080); `--view X0 Y0
X1 Y1` sets the canvas area shown (default: the full canvas height, centered); `--frames N`
quits after N frames; `--save FILE` saves the averaged image as a NumPy `.npy` file at exit
(after 1 frame unless `--frames` is given); `--hidden` renders into an invisible window (used
by the test tools); `--replay K` starts empty and adds the scene's events one by one, every K
frames; `--save-scene FILE` saves the scene's events at exit; `--no-vsync` starts with vsync
off. Key **V**
or the panel's checkbox toggles vsync. The on-screen panel shows the GPU time of each pass
(median of the last 300 frames, from GPU timestamp queries); the same numbers are printed
at exit.

Timing runs: Release build, vsync off, for example
`build\Release\wet_mixwell.exe --frames 3000 --no-vsync`.

## Tested on

| | |
| --- | --- |
| GPU | NVIDIA GeForce RTX 5070 Laptop GPU (8 GB) |
| Driver | 621.01 (Vulkan 1.4.357); earlier results also on 581.83 |
| OS | Windows 11 Home (build 26200) |
| Vulkan SDK | 1.4.363 |
| Compiler | MSVC 19.44 (Visual Studio 2022 Build Tools) |

## Python reference

The CPU version the GPU results are checked against. See `reference/README.md`.
`reference/scene_io.py` loads the same `scenes/*.json` files as the Vulkan app.

```
pip install numpy scipy matplotlib
python reference/run_experiments.py quick
```

## Checking the GPU against Python

```
python tools/compare.py scenes/marbling.json [--size 960 540] [--spp 4]
```

Runs the app for `spp` frames with `--save` (one jittered sample per pixel per frame,
averaged in 32-bit floats), renders the same scene, view, size and samples with the Python
reference's `render()` (same R2 jitter sequence), and prints the difference. A pixel counts
as different if it is off by more than 1e-4. A sample lying almost exactly on a color edge
can land on either side in 32-bit (GPU) vs 64-bit (Python) arithmetic, so a few differing
pixels are expected, and only near edges. PASS therefore compares the differing pixels with
the number of pixels near color edges: at most 3e-3 of them. A GPU | Python | difference
figure goes to `build/compare/`.

| Scene (4 samples per pixel) | Size | Differing pixels | Pixels near edges | Differing / edge | Result |
| --- | --- | ---: | ---: | ---: | --- |
| `drops.json` (6 drops) | 960x540 | 1 | 13,164 | 7.6e-5 | PASS |
| `combs.json` (60 drops, Gel-Git comb) | 960x540 | 5 | 130,080 | 3.8e-5 | PASS |
| `stroke.json` (6 drops, V-shaped stroke) | 960x540 | 1 | 15,737 | 6.4e-5 | PASS |
| `marbling.json` (F1 demo: drops, comb, swirl stroke) | 960x540 | 16 | 137,694 | 1.2e-4 | PASS |
| `heavy.json` without diffusion (140 events) | 480x270 | 18 | 72,178 | 2.5e-4 | PASS |
| *bug test:* sample sequence off by one, `drops.json` | 960x540 | 420 | 13,164 | 3.2e-2 | FAIL |
| *bug test:* sample sequence off by one, `combs.json` | 960x540 | 9,160 | 130,080 | 7.0e-2 | FAIL |

Real scenes stay below 2.5e-4 and the bug is above 3e-2, so the 3e-3 limit sits about 10x
from both. Two of the heavy scene's differing pixels are away from visible edges: sampled
densely, each contains a streak covering 0.1-0.7% of the pixel, thinner than the gap
between the reference's own samples. Other deliberately broken shaders also fail clearly
(removal map without its square root, comb drift without its factor 2, Euler instead of the
midpoint step in Algorithm 1). With diffusion, `heavy.json` passes the statistical check
(ratio 0.997, see below).

## Timing

```
python tools/benchmark.py
```

GPU time per pass in ms (GPU timestamp queries), 1920x1080, one sample per pixel per frame,
vsync off, median of the last 300 of 2000 frames, Release build, RTX 5070 Laptop GPU,
driver 621.01, plugged in, no other programs on the GPU (2026-10-25):

| Scene | Events | walk | resolve | copy to screen | UI overlay | Sum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `drops.json` | 6 | 0.077 | 0.027 | 0.017 | 0.024 | 0.145 |
| `stones.json` | 60 | 0.438 | 0.037 | 0.014 | 0.015 | 0.504 |
| `combs.json` | 62 | 0.818 | 0.054 | 0.017 | 0.017 | 0.906 |
| `stroke.json` | 8 | 0.379 | 0.032 | 0.014 | 0.015 | 0.440 |
| `marbling.json` | 86 | 1.933 | 0.070 | 0.017 | 0.017 | 2.037 |
| `diffusion.json` (with diffusion) | 50 | 0.945 | 0.056 | 0.018 | 0.018 | 1.037 |
| `heavy.json` (with diffusion) | 140 | 4.491 | 0.121 | 0.019 | 0.019 | 4.650 |

`heavy.json` is a multi-pass scene with diffusion between the passes (60 drops, Gel-Git, a
fine vertical comb, three wavy strokes, a fine horizontal comb): 4.65 ms per frame, within
the 16.6 ms target (and the 8 ms stretch target). It is our own scene, not the paper's
BirdWing benchmark. The resolve interval includes waiting for the swapchain image, which is
why it grows a little with heavier scenes although its work is the same.

Times depend on the laptop's power state: on battery, or with another program using the
GPU, the same scenes take about 2x longer. `tools/benchmark.py` checks both and warns.

## Checking ink diffusion against the exact answer

```
python tools/diffusion_test.py
```

A straight ink edge that only spreads (one wait) has an exact profile, an erfc curve. The
test renders `scenes/diffusion_edge.json` on the GPU at 1 to 1024 samples per pixel and
checks the error against it (the same setup as the Python reference's test T3):

| Samples per pixel | 1 | 4 | 16 | 64 | 256 | 1024 |
| --- | --- | --- | --- | --- | --- | --- |
| Relative L2 error | 22.5% | 11.3% | 5.7% | 2.7% | 1.4% | **0.65%** |

The error falls like samples^(-1/2) (fitted slope -0.51; target -0.5 +- 0.1), and 0.65% at
1024 samples meets the 2% target. A spread missing its factor 2 stalls at 3.5%, and random
numbers that don't change between samples never improve (slope 0.00), so both mistakes fail.

Diffusion mixed with stirring (`scenes/diffusion.json`: drops, spreading between two comb
passes) is compared statistically, because the GPU and Python use different random numbers:
`python tools/compare.py scenes/diffusion.json` renders Python twice with different seeds;
their difference is the pure noise level, and the GPU must differ from Python by no more
than that (ratio <= 1.1). Result: ratio 1.008 at 320x180 with 256 samples, 1.010 at 240x135
with 64 samples (the default). A spread missing its factor 2 gives 1.27 and fails.

Generated scenes (`combs.json`, ...) come from `python tools/make_scenes.py`, which uses the
same helpers as the reference figures.

## Data and licenses

- No datasets: all scenes and colors are procedural.
- [GLFW](https://www.glfw.org/) 3.4: zlib license.
- [vk-bootstrap](https://github.com/charles-lunarg/vk-bootstrap) 1.4.363: MIT license.
- [Vulkan Memory Allocator](https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator) 3.4.0: MIT license.
- [Dear ImGui](https://github.com/ocornut/imgui) 1.92.9: MIT license.
- [nlohmann/json](https://github.com/nlohmann/json) 3.12.0: MIT license.
- Mixwell paper (James and James 2026): CC BY 4.0. The code here is written from the
  paper's equations, not from the authors' code.
