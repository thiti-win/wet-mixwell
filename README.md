# Wet Mixwell

Grid-free ink diffusion for real-time Vulkan marbling. Course term project (2110479 Computer
Graphics), built on *Mixwell* (James and James, ACM TOG 45(4), SIGGRAPH 2026, CC BY 4.0).

Status: Vulkan skeleton in progress (a compute shader draws a test pattern to the window).
Python reference done.

## Build and run

Requirements: Windows 10/11, a GPU with Vulkan 1.3, the [LunarG Vulkan SDK](https://vulkan.lunarg.com/sdk/home),
Visual Studio 2022 Build Tools ("Desktop development with C++"), CMake 3.24 or newer.
GLFW, vk-bootstrap, VMA and Dear ImGui are downloaded automatically by CMake; shaders are
compiled with the SDK's glslc during the build.

```
cmake -S . -B build
cmake --build build --config Debug
build\Debug\wet_mixwell.exe
```

Debug builds run with the Vulkan validation layer and synchronization validation on and
print the number of validation messages at exit (target: 0). Release builds
(`--config Release`) turn validation off.

Options: `--frames N` quits after N frames; `--no-vsync` starts with vsync off. Key **V**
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

```
pip install numpy scipy matplotlib
python reference/run_experiments.py quick
```

## Data and licenses

- No datasets: all scenes and colors are procedural.
- [GLFW](https://www.glfw.org/) 3.4: zlib license.
- [vk-bootstrap](https://github.com/charles-lunarg/vk-bootstrap) 1.4.363: MIT license.
- [Vulkan Memory Allocator](https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator) 3.4.0: MIT license.
- [Dear ImGui](https://github.com/ocornut/imgui) 1.92.9: MIT license.
- Mixwell paper (James and James 2026): CC BY 4.0. The code here is written from the
  paper's equations, not from the authors' code.
