# Wet Mixwell

Grid-free ink diffusion for real-time Vulkan marbling. Course term project (2110479 Computer
Graphics), built on *Mixwell* (James and James, ACM TOG 45(4), SIGGRAPH 2026, CC BY 4.0).
Project page: https://thiti-win.github.io/wet-mixwell/

Each pixel walks backward through the marbling events (ink drops, combs, strokes) in a Vulkan
compute shader to find its ink, so edges stay sharp at any zoom. Our addition is ink
diffusion: one random Gaussian step per wait, averaged over frames. The GPU matches a Python
reference on every test scene, and the diffusion matches the exact answer for a spreading
edge (0.65% error at 1024 samples). A heavy scene with diffusion takes 5.6 ms per frame at
1080p on an RTX 5070 Laptop GPU (target 16.6 ms). The app is interactive (strokes, drops,
combs, waits, undo, save/load, zoom and pan), and the experiments below cover a blur and a
grid solver as baselines, two ablations and the failure cases.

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
off; `--pipeline-stats` prints what the driver's compiler made of each shader (registers per
thread, binary size), if the GPU supports `VK_KHR_pipeline_executable_properties`;
`--cutoff C` sets how far strokes reach, in units of their eps (default 20; `none` turns
the cutoff off); `--noise M` picks the random numbers of the ink spreading (`independent`,
the default, `shared` or `sequence`; see the ablation below). Key **V**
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
| OS | Windows 11 Home (build 26300; earlier results on 26200) |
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
python tools/compare.py scenes/marbling.json [--size 960 540] [--spp 4] [--cutoff 20]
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
| `drawn.json` (60 drops, one stroke of 249 segments) | 960x540 | 3 | 73,487 | 4.1e-5 | PASS |
| `scribbles.json` (60 drops, 8 strokes of 99 segments) | 960x540 | 9 | 76,073 | 1.2e-4 | PASS |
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
driver 621.01, plugged in, no other programs on the GPU (2026-11-01):

| Scene | Events | walk | resolve | copy to screen | UI overlay | Sum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `drops.json` | 6 | 0.082 | 0.029 | 0.018 | 0.020 | 0.149 |
| `stones.json` | 60 | 0.405 | 0.037 | 0.014 | 0.015 | 0.471 |
| `combs.json` | 62 | 0.723 | 0.048 | 0.016 | 0.016 | 0.803 |
| `stroke.json` | 8 | 0.381 | 0.032 | 0.014 | 0.015 | 0.442 |
| `drawn.json` | 309 | 2.477 | 0.043 | 0.017 | 0.017 | 2.554 |
| `scribbles.json` | 852 | 6.985 | 0.108 | 0.017 | 0.020 | 7.130 |
| `marbling.json` | 86 | 1.957 | 0.070 | 0.017 | 0.017 | 2.061 |
| `diffusion.json` (with diffusion) | 50 | 0.890 | 0.054 | 0.018 | 0.018 | 0.980 |
| `heavy.json` (with diffusion) | 140 | 5.397 | 0.159 | 0.018 | 0.020 | 5.594 |

Rechecked on a fresh clone on 2026-12-07: every scene within 6%, `heavy.json` 5.6 ms.

`heavy.json` is a multi-pass scene with diffusion between the passes (60 drops, Gel-Git, a
fine vertical comb, three wavy strokes, a fine horizontal comb): 5.6 ms per frame, within
the 16.6 ms target (and the 8 ms stretch target). It is our own scene, not the paper's
BirdWing benchmark. The resolve's own work is about 0.03 ms, as in the lightest scene:
replaying a captured `marbling.json` frame in RenderDoc times the resolve dispatch alone at
0.028 ms. The resolve interval grows with the walk's cost although its work is the same;
what adds the extra is not established.

Times depend on the laptop's state: on battery, or with another program using the GPU, the
same scenes take about 2x longer. On one day heavy scenes were also slower: `scribbles.json`
took 11.8 instead of 7.0 ms while the light `stones.json` hardly changed, with the same power
limit and core clock, and the memory clock read 9001 instead of 11001-12001 MHz. The memory
clock also dips to 9001 MHz for moments in normal runs, so the cause is not established.
`tools/benchmark.py` checks all three (the memory clock as the median of 10 readings) and
warns.

### Making strokes cheaper

Strokes were the expensive part of the walk (58% of `heavy.json`), and a stroke's cost grew
with its number of segments; a stroke drawn with the mouse has hundreds. Three changes were
tried, each checked against Python and timed against the build before it:

1. **Read only the event fields each event type needs**, instead of copying the whole
   80-byte event on every step of the walk. Kept.
2. **Skip a whole stroke** when the sample is farther than the cutoff (20 eps) from the
   stroke's bounding box: then no segment can move it, so the image is unchanged. Each
   segment stores the box of its stroke so far, so the skip also works partway through a
   stroke. Kept.
3. **One Algorithm 1 run along the whole stroke**, the tip crossing the corners between
   segments, instead of one run per segment. Without the cutoff this takes 4x fewer steps
   (reference test T5: 66 vs 260 steps per point for a 249-segment stroke), but with the
   cutoff a sample only reaches the nearby segments anyway: 62 vs 57 steps per pixel. On the
   GPU it was slower (43 instead of 40 registers per thread, and a second loop over all
   segments). Not kept; the Python version stays as `rd_stroke`.

Walk pass in ms, before (changes 1 and 2) and after, two interleaved runs each, same
conditions as above:

| Scene | Before | After | Change |
| --- | ---: | ---: | ---: |
| `drops.json` | 0.077 | 0.077 | -1% |
| `stones.json` | 0.442 | 0.406 | -8% |
| `combs.json` | 0.807 | 0.726 | -10% |
| `stroke.json` | 0.378 | 0.378 | 0% |
| `drawn.json` (one stroke, 249 segments) | 3.915 | 2.414 | -38% |
| `scribbles.json` (8 strokes, 99 segments each) | 12.898 | 7.002 | -46% |
| `marbling.json` | 1.948 | 1.954 | 0% |
| `diffusion.json` | 0.917 | 0.899 | -2% |
| `heavy.json` | 4.545 | 5.394 | +19% |

The skip pays off for fine-brush strokes that cover part of the canvas, the usual case when
drawing with the mouse. It costs time in `heavy.json`, whose wide-brush strokes (eps 0.03,
so a cutoff of 0.6) reach almost every pixel: the skip rarely happens, and with diffusion
neighbouring samples skip at different events, so the 32 samples of a GPU warp stop running
the same code (+19% with diffusion, +7% without). A variant that skips only when all 32
agree (`subgroupAll`) was faster on `heavy.json` (4.95 ms) but slower on the stroke scenes
(`drawn.json` 2.69, `scribbles.json` 7.57), so the per-sample skip was kept. The skip code
also costs 3-7% on scenes without strokes compared with change 1 alone (`stones.json` 0.39
vs 0.41 ms, `combs.json` 0.67 vs 0.72 ms); `--pipeline-stats` shows 40 registers either way,
so the cause is likely in how the driver compiles the loop, which we could not inspect
further.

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

As a single number, the PSNR of GPU vs Python on `diffusion.json` at 256x256 is 29.4 dB at 64
samples, 35.5 dB at 256 and 41.4 dB at 1024 (target 30 dB, stretch 35 dB). It rises 6 dB for
every 4x more samples, as pure noise does; a systematic error would make it level off. Python
uses the same backward math: there is no separate forward particle simulation. The independent
check of the physics is the exact edge above.

Generated scenes (`combs.json`, ...) come from `python tools/make_scenes.py`, which uses the
same helpers as the reference figures.

## Ink spreading vs a plain blur

```
python tools/physics_vs_blur.py [--size 512] [--spp 1024]
```

Is spreading ink just a blur? Only if nothing moves the ink afterwards. The tool renders
the same drops and combs three ways on the GPU: spreading during the waits between the
combs (`diffusion.json`), the same total spreading after the last comb
(`diffusion_end.json`), and no spreading followed by a Gaussian blur of the same width
(sigma = sqrt(2 D T), T the total wait time). Each spread image is compared with the blur
relative to its own random noise. The noise is measured from the GPU runs: the first n/2
samples of an n-sample run are the same as in an n/2-sample run, so 2 x (n-sample image) -
(n/2-sample image) is the average of the second half alone, an independent copy.

| Size, samples | Spread between the combs vs blur | Spread after the last comb vs blur |
| --- | --- | --- |
| 512x512, 1024 | RMSE 0.0456 = 7.6x its noise (0.0060) | RMSE 0.0063 = 1.0x its noise (0.0063) |
| 256x256, 256 (Python's F3 setting) | 0.0454 = 3.8x noise (0.0121) | 0.0125 = 1.0x noise (0.0125) |

Spreading after the last comb equals the blur within the noise, as the math predicts.
Spreading between the combs does not: the second comb stretches the already-spread edges
into thin streaks again, which a blur cannot produce. At 256x256 with 256 samples the GPU
gives the same numbers as the Python reference's F3 (0.0455, 0.0126, noise 0.0121). The
figure (the four images and both difference maps) goes to `build/physics_vs_blur/`.

## Ablation: how far strokes reach (the cutoff)

```
python tools/cutoff_ablation.py [--size 1024] [--spp 16]
```

A stroke moves nothing farther than the cutoff (in units of its eps) from it; its flow
fades out over the last 25% of that distance. Far pixels then skip the stroke's work, but
the faded flow is no longer exactly incompressible, so ink areas can change. The tool
measures both sides on the GPU: the area of one white drop after 20 random strokes over it
(`scenes/area.json`, the Python reference's test T4; area = mean brightness, the canvas is
1 x 1), and the walk time at 1920x1080 as in the timing table (2026-11-03):

| Cutoff | Drop area change | `area.json` | `stroke.json` | `marbling.json` | `drawn.json` | `scribbles.json` | `heavy.json` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 eps (the paper's) | +2.80% | 0.552 | 0.257 | 1.481 | 1.515 | 2.622 | 4.399 |
| 20 eps (ours) | +0.05% | 0.894 | 0.378 | 1.929 | 2.313 | 6.901 | 5.302 |
| none | -0.01% | 1.685 | 0.412 | 2.035 | 9.382 | 27.913 | 5.428 |

(Area at 1024x1024 with 16 samples; walk times in ms.) The target was an area change of at
most 0.5%: 20 eps meets it and 10 eps does not, while having no cutoff barely changes the
area further. Speed-wise the cutoff matters most for long strokes with a fine brush: without
it, `drawn.json` and `scribbles.json` are 4x slower than with 20 eps, because every pixel
then works through every segment. Going from 20 to 10 eps is another 1.5-2.6x faster on
the stroke scenes, at the cost of the 2.8% area error. `heavy.json` hardly changes: its
wide strokes reach almost every pixel either way. GPU and Python agree at every cutoff: with
`--cutoff 10`, `20` and `none`, `compare.py` passes on `area.json` (no differing pixels) and
`marbling.json`, and at T4's own setting (512x512, 4 samples) the GPU gives exactly T4's
numbers (+2.77%, +0.05%, -0.02%). A figure of the drop with each cutoff and the differences
goes to `build/cutoff_ablation/`: at 10 eps the whole outline sits slightly outside the
uncut one.

## Ablation: random numbers for the ink spreading

```
python tools/noise_ablation.py
```

Each wait moves a sample by a Gaussian step made from two uniform random numbers
(Box-Muller). `--noise` picks where those come from (`diffusion_test.py` and `compare.py`
take the same option):

- `independent` (default): a hash of (pixel, sample, event), so fresh numbers everywhere.
- `shared`: a hash of (sample, event) only, so all pixels take the same step in a sample.
- `sequence` (low-discrepancy): sample s of a pixel uses start + s x step (mod 1), with a
  random start per pixel and irrational steps (the fractional parts of sqrt 2, sqrt 3,
  sqrt 5, ...), a different pair for each of the first 8 waits (later waits use
  independent numbers).

Relative L2 error of the exact ink edge (`diffusion_test.py`'s setup, one wait):

| Random numbers | 1 | 4 | 16 | 64 | 256 | 1024 samples | Slope |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| independent | 22.45% | 11.29% | 5.66% | 2.66% | 1.38% | 0.65% | -0.51 |
| shared | 24.66% | 12.12% | 6.61% | 2.56% | 0.87% | 0.52% | -0.58 |
| sequence | 22.21% | 7.12% | 2.94% | 1.26% | 0.56% | **0.21%** | -0.66 |

- **independent**: the error shrinks like samples^(-1/2), the Monte Carlo rate, and shows
  as fine grain.
- **shared**: about the same error per pixel (each pixel's numbers are just as random), but
  every frame is the whole picture shifted by one step, so at 8 samples each edge shows 8
  shifted copies instead of grain. The statistical check against Python still passes
  (ratio 0.99 on `diffusion.json`, 0.96 on `heavy.json`), as it only sees each pixel's error.
- **sequence**: 3x lower error at 1024 samples (independent numbers would need about 10x
  more samples for 0.21%) and the least grain. The gain shrinks as waits add random numbers:
  the noise variance halves on `diffusion.json` (2 waits; check ratio 0.87) but drops only
  about 15% on `heavy.json` (4 waits; ratio 0.96). Each wait needs its own steps: a
  deliberately broken version where all waits share one pair is biased and fails the check
  (ratio 1.26 at 64 samples, 2.02 at 256, growing because the bias does not average out).

Independent numbers stay the default: they converge at the textbook rate the diffusion test
checks, with nothing to get wrong for any number of waits. With `sequence`, the ink edge would
also meet the proposal's stretch target (0.21% at 1024 samples, target 0.5%). A figure (error
curves and `diffusion.json` at 8 samples with each choice) goes to `build/noise_ablation/`.

## Baseline: a grid solver

```
python tools/grid_baseline.py [--sizes 256 512 1024 2048]
```

A classic grid solver, given every advantage: it keeps the picture as a grid of colors and
applies each event with the same exact maps as the walk, reading the grid by bilinear
interpolation (semi-Lagrangian advection); a wait is an exact Gaussian blur of the grid. So
any difference from the walk comes from the grid alone. Compared with the GPU's grid-free
image at the same number of pixels, over the inner 80% of the canvas:

| Cells per side | `marbling.json` RMSE | `diffusion.json` RMSE | Drop area change | Smeared pixels, grid | Smeared pixels, grid-free |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 0.0763 | 0.0216 | -0.01% | 1.50% | 0.41% |
| 512 | 0.0575 | 0.0091 | +0.04% | 0.90% | 0.22% |
| 1024 | 0.0435 | 0.0077 | +0.06% | 0.51% | 0.11% |
| 2048 | 0.0326 | 0.0072 | +0.05% | 0.28% | 0.06% |

(Drop area and smeared pixels: `area.json`, one white drop on black after 20 strokes. Smeared
means neither ink nor background. Grid-free, the drop's area changes +0.05%.)

- **Sharp scenes favor the walk.** The grid's error falls only 25% for every doubling of cells
  per side, so halving it takes about 5x more cells per side, or 28x the memory. Its smeared
  band covers about 4x as many pixels as an antialiased edge. Thin filaments break into dots
  even at 2048 cells, and zooming can't bring them back, while the walk re-evaluates its
  formulas at any zoom (figure in `build/grid_baseline/`).
- **With spreading, the grid holds up.** At 2048 cells its error is 0.0072, where the noise of
  the grid-free image itself (1024 samples) is about 0.006: the spreading hides the smear, and
  a grid has no grain at all.
- **Ink area doesn't separate them.** Smearing moves ink without removing it, so the grid
  keeps the area as well as the walk does.
- **The costs have different shapes.** A grid does its work once per event, growing 4x for
  every doubling of cells per side (Python: 5, 20 and 80 s at 256, 512 and 1024), and then only
  shows the stored image. The walk stores only the events (80 bytes each) but repeats its work
  every frame, growing with the events (see below), so a long session with thousands of
  segments is where a grid's fixed cost per frame would pay off. The Python times only compare
  grid sizes, not the grid with the GPU.

## Failure cases

```
python tools/failure_cases.py [grain] [cost] [diffusivity] [zoom] [cap]
```

Where the method breaks, and what that looks like. Figures go to `build/failure_cases/`.

**Too few samples: grain.** `diffusion.json` against 4096 samples: RMSE 0.19 at 1 sample,
0.096 at 4, 0.048 at 16, 0.024 at 64, 0.012 at 256, 0.005 at 1024. Each 4x more samples
halves the error. A frame takes about 1 ms here, so 1024 samples take about a second without
vsync, or 17 s at 60 Hz.

**Many strokes: the cost grows with every segment.** Walk time at 1920x1080, the 60 drops
plus short mouse-like strokes (as in `scribbles.json`):

| Strokes (99 segments each) | 0 | 4 | 8 | 16 | 32 | 64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Walk ms | 0.40 | 3.92 | 7.05 | 13.21 | 29.73 | 59.56 |

That is a straight line of 0.94 ms per 100 segments, so about 1,800 segments fit in 16.6 ms.
A stroke across the whole canvas has up to 250 segments (the app adds a point every 0.004),
so about 7 of those. A grid-free walk has to undo every event within reach of a pixel: the
bounding box skip removes far strokes, not near ones. Drops behave differently: 60 drops take
0.40 ms, 240 take 0.74, 960 take 0.83 and 3840 take 0.85, because a walk ends at the newest
drop it lands inside, so once drops cover the canvas more of them add almost nothing.

**Large D: the structure washes out.** `diffusion.json` (2 waits); contrast is the standard
deviation of the colors at 1024 samples, relative to D = 0; noise is measured as in the blur
comparison, from 64 and 128 samples:

| D | Spread per wait | Contrast left | Noise at 64 samples | Samples for noise 0.01 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 100% | 0.0042 | 11 |
| 7.2e-5 (the scene's) | 0.012 | 82% | 0.0239 | 367 |
| 2.88e-4 | 0.024 | 68% | 0.0297 | 566 |
| 1e-3 (the slider's maximum) | 0.045 | 49% | 0.0347 | 772 |
| 4.6e-3 | 0.096 | 26% | 0.0374 | 895 |

The picture dissolves into soft color; the streaks of the last comb last longest, as no wait
follows them. The noise is not concentrated along the tines' paths: it sits wherever a random
step can land on a different color, so in bands around ink edges at small D and over the
whole canvas at large D. The GPU still matches Python here (statistical ratio 0.992 at
D = 1e-3, 1.001 at 4.6e-3).

**Deep zoom: 32-bit floats run out of digits.** `marbling.json`, zooming into an ink edge
at 256x256 with 4 samples, GPU (32-bit) vs Python (64-bit):

| Zoom | Pixel size | Differing pixels | Edge shift (pixels) |
| ---: | ---: | ---: | ---: |
| 10 | 3.9e-4 | 5 | 0 |
| 100 | 3.9e-5 | 53 | 0 |
| 1,000 | 3.9e-6 | 20 | 0 |
| 10,000 | 3.9e-7 | 88 | 0 |
| 100,000 | 3.9e-8 | 504 | 1 |
| 1,000,000 | 3.9e-9 | 2,436 | 4 |

Up to 10,000x the two look the same, and grid-free edges stay sharp. At 100,000x the edge
turns rough, and at 1,000,000x it breaks into visible blocks about 8 pixels wide: a pixel is
then smaller than the gap between neighbouring 32-bit floats (3e-8 near x = 0.38). The app
doesn't limit zoom, so this can be shown live.

The safe depth is about the same for every scene, but past it the error depends on the scene,
because rounding errors add up along the walk. How far the edge has moved, in pixels:

| Scene | 10,000x | 100,000x | 1,000,000x |
| --- | ---: | ---: | ---: |
| `drops.json` (6 drops) | 0 | 1 | 4 |
| `marbling.json` | 0 | 1 | 4 |
| `stones.json` | 0 | 3 | 34 |
| `scribbles.json` | 0 | 5 | 54 |
| `drawn.json` | 1 | 7 | 70 |

**Not a failure: the step limit.** The shader stops after 2048 steps per segment, so that a
bad input can't hang the GPU. A long stroke with the finest brush looks as if it could need
more, but only a point exactly on the stroke's line does (4001 steps for length 0.8, eps
0.002). Just 1e-7 off the line it takes 170 steps and 1e-3 off it takes 79, because a point's
distance from the tip grows quickly as the tip runs back, and the steps grow with it. The GPU
matches Python on that stroke.

## Data and licenses

- No datasets: all scenes and colors are procedural.
- [GLFW](https://www.glfw.org/) 3.4: zlib license.
- [vk-bootstrap](https://github.com/charles-lunarg/vk-bootstrap) 1.4.363: MIT license.
- [Vulkan Memory Allocator](https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator) 3.4.0: MIT license.
- [Dear ImGui](https://github.com/ocornut/imgui) 1.92.9: MIT license.
- [nlohmann/json](https://github.com/nlohmann/json) 3.12.0: MIT license.
- Mixwell paper (James and James 2026): CC BY 4.0. The code here is written from the
  paper's equations, not from the authors' code.
