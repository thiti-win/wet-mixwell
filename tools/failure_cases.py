"""
Failure cases: where the method breaks, and what that looks like.

Usage, from the repo folder after building the Release version:
  python tools/failure_cases.py [grain] [cost] [diffusivity] [zoom] [cap]   (default: all)

  grain:       low samples: diffusion.json at 1 to 1024 samples per pixel
  cost:        walk time as strokes or drops are added (how many fit in a 16.6 ms frame?)
  diffusivity: large D: how much structure survives, and how noisy it gets
  zoom:        32-bit floats run out of digits: GPU vs Python zooming into an ink edge
  cap:         the shader's limit of steps per segment (it turns out not to matter)

Figures go to build/failure_cases/. Timings need the usual conditions (plugged in, no other
programs on the GPU); the script warns otherwise.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "reference"))
import benchmark                        # noqa: E402  (run_scene, conditions)
import compare                          # noqa: E402  (check_exact, reference_image, gpu_image)
import make_scenes                      # noqa: E402  (scribble_strokes)
import run_experiments as rx            # noqa: E402  (stone_drops, PAPER)
from mixwell_ref import Drop, Stroke, render, rd_segment, walk_back   # noqa: E402
from scene_io import load_scene, save_scene                           # noqa: E402

OUT = ROOT / "build" / "failure_cases"
EXE = ROOT / "build" / "Release" / "wet_mixwell.exe"
FRAME_BUDGET_MS = 16.6


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def run_app(scene, size, spp, view=None):
    """The app's average of spp samples per pixel, as float64 (height, width, 3)."""
    path = OUT / f"{Path(scene).stem}_{size}_{spp}.npy"
    cmd = [str(EXE), "--scene", str(scene), "--size", str(size), str(size), "--frames", str(spp),
           "--save", str(path), "--hidden", "--no-vsync"]
    if view is not None:
        cmd += ["--view", *(repr(float(v)) for v in view)]
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(f"app failed (exit code {result.returncode}):\n{result.stderr.strip()}")
    return np.load(path).astype(np.float64)


def with_diffusivity(scene, D, name):
    """A copy of a scene file with another D."""
    data = json.loads(Path(scene).read_text())
    data["diffusivity"] = D
    path = OUT / f"{name}.json"
    path.write_text(json.dumps(data))
    return path


def rmse(a, b):
    return np.sqrt(np.mean((a - b) ** 2))


# ---- Grain: too few samples ----
def grain():
    scene = ROOT / "scenes/diffusion.json"
    size = 384
    exact = run_app(scene, size, 4096)               # many samples stand in for the exact answer
    samples = [1, 4, 16, 64, 256, 1024]
    images = {spp: run_app(scene, size, spp) for spp in samples}
    print("grain: diffusion.json, RMSE against 4096 samples:")
    for spp in samples:
        print(f"  {spp:5d} samples: {rmse(images[spp], exact):.4f}")
    plt = figure()
    fig, axs = plt.subplots(1, len(samples), figsize=(3 * len(samples), 3.3))
    for ax, spp in zip(axs, samples):
        ax.imshow(np.clip(images[spp], 0, 1))
        ax.set_title(f"{spp} samples, RMSE {rmse(images[spp], exact):.3f}", fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "grain.png", dpi=110)
    plt.close(fig)


# ---- Cost: walk time grows with the events a pixel has to go through ----
def walk_ms(events, name, frames=400):
    save_scene(OUT / f"{name}.json", events, rx.PAPER)
    return benchmark.run_scene(EXE, f"../build/failure_cases/{name}", frames)[1][0]


def fit_budget(counts, times, unit):
    """Straight line through the measurements: how many fit in one frame?"""
    slope, intercept = np.polyfit(counts, times, 1)
    print(f"  {slope * 100:.3f} ms per 100 {unit}; about {(FRAME_BUDGET_MS - intercept) / slope:.0f} {unit} "
          f"fit in {FRAME_BUDGET_MS} ms")


def cost():
    line, warnings = benchmark.conditions()
    print(line)
    for w in warnings:
        print(f"WARNING: {w}")
    drops = rx.stone_drops(np.random.default_rng(11), 60)
    print("cost: walk ms at 1920x1080, the 60 drops plus strokes of 99 segments each:")
    stroke_counts = [0, 4, 8, 16, 32, 64]
    stroke_times = []
    for n in stroke_counts:
        stroke_times.append(walk_ms(drops + make_scenes.scribble_strokes(n), f"cost_strokes_{n}"))
        print(f"  {n:3d} strokes ({99 * n:5d} segments): {stroke_times[-1]:7.3f} ms", flush=True)
    fit_budget([99 * n for n in stroke_counts], stroke_times, "segments")
    print("cost: walk ms at 1920x1080, drops only:")
    drop_counts = [60, 240, 960, 3840]
    drop_times = []
    for n in drop_counts:
        drop_times.append(walk_ms(rx.stone_drops(np.random.default_rng(11), n), f"cost_drops_{n}"))
        print(f"  {n:5d} drops: {drop_times[-1]:7.3f} ms", flush=True)
    plt = figure()
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
    axs[0].plot([99 * n for n in stroke_counts], stroke_times, "o-")
    axs[0].set_xlabel("stroke segments")
    axs[0].set_title("60 drops + mouse-like strokes", fontsize=10)
    axs[1].plot(drop_counts, drop_times, "o-")
    axs[1].set_xlabel("drops")
    axs[1].set_title("Drops only", fontsize=10)
    for ax in axs:
        ax.axhline(FRAME_BUDGET_MS, color="k", ls="--", lw=1)
        ax.set_ylabel("walk ms (dashed: 16.6 ms)")
    fig.tight_layout()
    fig.savefig(OUT / "cost.png", dpi=110)
    plt.close(fig)


# ---- Large D: the structure washes out, and the noise grows ----
def diffusivity():
    scene = ROOT / "scenes/diffusion.json"
    size = 384
    n = 64
    values = [0.0, 7.2e-5, 2.88e-4, 1e-3, 4.6e-3]    # the scene's D, 4x, the slider's maximum, 64x
    images, noise_maps = {}, {}
    print(f"diffusivity: diffusion.json (2 waits of dt 1); noise at {n} samples:")
    print("| D | Spread per wait | Contrast left | Noise | Samples for noise 0.01 |")
    print("| ---: | ---: | ---: | ---: | ---: |")
    contrast0 = None
    for i, D in enumerate(values):
        path = with_diffusivity(scene, D, f"diffusivity_{i}")
        a = run_app(path, size, n)                    # first n samples
        b = run_app(path, size, 2 * n)                # all 2n: 2b - a is the second n alone
        images[D] = run_app(path, size, 1024)
        noise_maps[D] = np.abs(a - (2 * b - a)).mean(axis=2) / np.sqrt(2)
        noise = rmse(a, 2 * b - a) / np.sqrt(2)
        contrast = images[D].std(axis=(0, 1)).mean()
        contrast0 = contrast0 or contrast
        need = n * (noise / 0.01) ** 2
        print(f"| {D:.2e} | {np.sqrt(2 * D):.3f} | {contrast / contrast0:.0%} | {noise:.4f} | {need:.0f} |")
    plt = figure()
    fig, axs = plt.subplots(2, len(values), figsize=(3 * len(values), 6.4))
    vmax = max(m.max() for m in noise_maps.values())
    for j, D in enumerate(values):
        axs[0, j].imshow(np.clip(images[D], 0, 1))
        axs[0, j].set_title(f"D = {D:.1e}, 1024 samples", fontsize=10)
        axs[1, j].imshow(noise_maps[D], cmap="magma", vmin=0, vmax=vmax)
        axs[1, j].set_title(f"where the noise is, {n} samples", fontsize=10)
    for ax in axs.flat:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "diffusivity.png", dpi=110)
    plt.close(fig)


# ---- Zoom: 32-bit floats have about 7 digits ----
def find_edge(events, base_color):
    """A point on an ink edge near the canvas middle, to 64-bit precision (bisection)."""
    rng = np.random.default_rng(0)
    color_at = lambda x: walk_back(np.array([[x, 0.5]]), events, 0.0, rng, base_color)[0]
    xs = np.linspace(0.3, 0.7, 801)
    colors = walk_back(np.stack([xs, np.full_like(xs, 0.5)], axis=1), events, 0.0, rng, base_color)
    changes = np.nonzero(np.abs(np.diff(colors, axis=0)).max(axis=1) > 0.1)[0]
    i = changes[np.argmin(np.abs(xs[changes] - 0.42))]
    lo, hi = xs[i], xs[i + 1]
    left = colors[i]
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if np.abs(color_at(mid) - left).max() < 1e-9:
            lo = mid
        else:
            hi = mid
    return lo


def edge_position(row):
    """Where a row of pixels first leaves the color of its first pixel by half the jump."""
    jump = np.abs(row - row[0]).max(axis=1)
    above = np.nonzero(jump > 0.5 * jump.max())[0]
    return above[0] if above.size else len(row)


def zoom():
    scene = ROOT / "scenes/marbling.json"
    events, base_color, _ = load_scene(scene)
    center = find_edge(events, base_color)
    size, spp = 256, 4
    print(f"zoom: marbling.json, centered on an ink edge at x = {center:.10f}, y = 0.5; {size}x{size}, {spp} samples")
    print("| Zoom | Pixel size | Differing pixels | Edge shift (pixels) |")
    print("| ---: | ---: | ---: | ---: |")
    zooms = [1e1, 1e2, 1e3, 1e4, 1e5, 1e6]
    shots = {}
    for z in zooms:
        half = 0.5 / z
        view = (center - half, 0.5 - half, center + half, 0.5 + half)
        gpu = run_app(scene, size, spp, view)
        ref, _ = render(events, size, size, extent=(view[0], view[2], view[1], view[3]), spp=spp, base_color=base_color)
        bad = np.abs(gpu - ref).max(axis=2) > compare.TOLERANCE
        shift = abs(edge_position(gpu[size // 2]) - edge_position(ref[size // 2]))
        print(f"| {z:.0e} | {2 * half / size:.1e} | {bad.sum()} of {bad.size} ({bad.mean():.1%}) | {shift} |", flush=True)
        shots[z] = (gpu, ref)
    plt = figure()
    fig, axs = plt.subplots(2, len(zooms), figsize=(3 * len(zooms), 6.4))
    for j, z in enumerate(zooms):
        for i, (image, name) in enumerate(zip(shots[z], ("GPU, 32-bit", "Python, 64-bit"))):
            axs[i, j].imshow(np.clip(image, 0, 1))
            axs[i, j].set_title(f"{name}, zoom {z:.0e}", fontsize=10)
            axs[i, j].axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "zoom.png", dpi=110)
    plt.close(fig)

    # Rounding errors add up along the walk, so past the limit it matters how much work a scene has.
    print("edge shift in pixels, by scene:")
    print("| Scene | 10,000x | 100,000x | 1,000,000x |")
    print("| --- | ---: | ---: | ---: |")
    for name in ("drops", "marbling", "stones", "scribbles", "drawn"):
        path = ROOT / f"scenes/{name}.json"
        events, base_color, _ = load_scene(path)
        center = find_edge(events, base_color)
        shifts = []
        for z in (1e4, 1e5, 1e6):
            half = 0.5 / z
            view = (center - half, 0.5 - half, center + half, 0.5 + half)
            gpu = run_app(path, size, spp, view)
            ref, _ = render(events, size, size, extent=(view[0], view[2], view[1], view[3]), spp=spp, base_color=base_color)
            shifts.append(abs(edge_position(gpu[size // 2]) - edge_position(ref[size // 2])))
        print(f"| `{name}.json` | " + " | ".join(str(s) for s in shifts) + " |", flush=True)


# ---- Step cap: a suspected failure that turned out not to be one ----
def cap():
    """The shader stops after 2048 steps per segment. A long stroke with the finest brush
    looks like it could need more (2 * length / (0.1 * eps) steps for a point on the stroke's
    line), but points off the line drift away from the tip quickly and then take long steps."""
    eps, length = 0.002, 0.8                          # the finest brush the app offers, a long stroke
    a, b = np.array([0.1, 0.5]), np.array([0.1 + length, 0.5])
    print(f"cap: one straight stroke, length {length}, eps {eps}; steps needed from a point at its end:")
    for offset in (0.0, 1e-7, 1e-5, 1e-3):
        steps = rd_segment(np.array([[b[0], 0.5 + offset]]), eps, a, b, count_steps=True)[1][0]
        print(f"  {offset:.0e} off the line: {steps} steps")
    path = OUT / "cap.json"
    save_scene(path, [Drop(tuple(a), 0.03, (0.8, 0.1, 0.1)), Stroke([a, b], eps)], rx.PAPER)
    width, height, spp = 960, 540, 4
    gpu, _ = compare.gpu_image(EXE, path, width, height, spp, OUT / "cap.npy")
    ref = compare.reference_image(path, width, height, spp, seed=1)
    print("  GPU vs Python: " + ("PASS" if compare.check_exact(gpu, ref, spp)[0] else "FAIL"))


PARTS = {"grain": grain, "cost": cost, "diffusivity": diffusivity, "zoom": zoom, "cap": cap}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("parts", nargs="*", choices=[*PARTS, []], help="which parts to run (default: all)")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for name in args.parts or PARTS:
        PARTS[name]()
        print()


if __name__ == "__main__":
    main()
