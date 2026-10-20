# Wet Mixwell

Grid-free ink diffusion for real-time Vulkan marbling. Course term project (2110479 Computer
Graphics), built on *Mixwell* (James and James, ACM TOG 45(4), SIGGRAPH 2026, CC BY 4.0).

Status: Vulkan skeleton done (GPU timings per pass in an on-screen panel). Marbling shader
in progress: ink drops, combs and strokes match the Python reference; smooth edges
(averaging jittered samples) and diffusion next.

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

Debug builds run with the Vulkan validation layer and synchronization validation on and
print the number of validation messages at exit (target: 0). Release builds turn
validation off.

Options: `--scene FILE` picks the scene (default `scenes/drops.json`, so run from the repo
folder); `--size W H` sets the pixels computed per frame (default 1920 1080); `--frames N`
quits after N frames; `--save FILE` saves the rendered image as a NumPy `.npy` file at exit
(after 1 frame unless `--frames` is given); `--no-vsync` starts with vsync off. Key **V**
or the panel's checkbox toggles vsync. The on-screen panel shows the GPU time of each pass
(median of the last 300 frames, from GPU timestamp queries); the same numbers are printed
at exit.

Timing runs: Release build, vsync off, for example
`build\Release\wet_mixwell.exe --frames 3000 --no-vsync`.

## Tested on

| | |
| --- | --- |
| GPU | NVIDIA GeForce RTX 5070 Laptop GPU (8 GB) |
| Driver | 581.83 |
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
python tools/compare.py scenes/drops.json [--size 960 540]
```

Runs the app with `--save`, computes the same pixels with the Python reference, and prints
the difference (PASS when no pixel differs by more than 8-bit rounding, apart from at most
0.01% of pixels lying exactly on an edge). A GPU | Python | difference figure goes to
`build/compare/`.

| Scene | Size | Pixels beyond 8-bit rounding | Result |
| --- | --- | --- | --- |
| `drops.json` (6 drops) | 1920x1080 | 0 of 2,073,600 | PASS |
| `combs.json` (60 drops, Gel-Git comb) | 1920x1080 | 3 of 2,073,600 (edge pixels, 32- vs 64-bit) | PASS |
| `stroke.json` (6 drops, V-shaped stroke) | 1920x1080 | 0 of 2,073,600 | PASS |
| `marbling.json` (F1 demo: drops, comb, swirl stroke) | 1920x1080 | 13 of 2,073,600 (isolated pixels in sub-pixel detail) | PASS |

Deliberately broken shaders fail clearly (removal map without its square root: 6.9% of
pixels; comb drift without its factor 2: 4.4%; Euler instead of the midpoint step in
Algorithm 1: 1.1%), so these checks catch real math errors.

GPU time of the walk pass (Release, vsync off, 1920x1080, RTX 5070 Laptop): `combs.json`
0.63 ms, `stroke.json` 0.34 ms, `marbling.json` 1.89 ms.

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
