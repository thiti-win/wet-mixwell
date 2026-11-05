"""
Baseline: a classic grid solver vs the grid-free walk.

Usage, from the repo folder after building the Release version:
  python tools/grid_baseline.py [--sizes 256 512 1024 2048]

The solver keeps the picture as a grid of colors with N cells per canvas width, and applies
the events in drawing order. For each event, every cell asks where its paint was before
the event, using the same exact maps as the walk (the removal map, rd_comb, rd_polyline), and
reads the grid there by bilinear interpolation (semi-Lagrangian advection). A wait is an exact
Gaussian blur of the grid. So the only difference from the walk is the grid itself: colors
are resampled after every event, which smears edges (numerical diffusion), and detail finer
than a cell can't be stored. The grid reaches past the canvas (MARGIN), as paint can
be pulled in from outside.

Compared at N x N pixels with the GPU's grid-free image, over the inner 80% of the canvas:
  marbling.json: drops, combs and a stroke, no spreading (grid-free: 64 samples)
  diffusion.json: spreading between the combs (grid-free: 1024 samples, noise about 0.006)
  area.json: one white drop on black after 20 strokes (the reference's test T4): its area,
             and the share of pixels smeared to gray (neither ink nor background). Smearing
             moves ink without removing it, so the area alone doesn't show it.
Figures go to build/grid_baseline/. CPU times are for Python and only compare grid sizes.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "reference"))
from mixwell_ref import Comb, Drop, Stroke, Wait, rd_comb, rd_polyline   # noqa: E402
from scene_io import load_scene                                          # noqa: E402

OUT = ROOT / "build" / "grid_baseline"
EXE = ROOT / "build" / "Release" / "wet_mixwell.exe"
MARGIN = 0.25         # the grid covers the canvas plus this much on each side
BORDER = 0.1          # RMSE ignores 10% at each side of the canvas


def apply_event(grid, event, p, n, D):
    """The grid after one event. p: the position of every cell, (cells, 2). n: cells per canvas width."""
    def read(q):
        """Bilinear interpolation of the grid at positions q (edges: keep the nearest cell)."""
        coords = [(q[:, 1] + MARGIN) * n - 0.5, (q[:, 0] + MARGIN) * n - 0.5]    # rows, columns
        return np.stack([map_coordinates(grid[:, :, c], coords, order=1, mode="nearest").reshape(grid.shape[:2])
                         for c in range(3)], axis=2)

    if isinstance(event, Wait):
        sigma = np.sqrt(2 * D * event.dt) * n        # in cells
        return gaussian_filter(grid, (sigma, sigma, 0), mode="nearest") if D > 0 else grid
    if isinstance(event, Drop):
        rel = p - np.asarray(event.center)
        distance = np.sqrt(np.sum(rel * rel, axis=1))
        outside = distance > event.radius
        q = p.copy()
        q[outside] = event.center + rel[outside] * np.sqrt(1 - event.radius**2 / distance[outside, None] ** 2)
        # Ink covers the cells inside; a cell on the edge gets a mix, by how much of it is inside.
        ink = np.clip(0.5 - (distance - event.radius) * n, 0, 1).reshape(grid.shape[:2])[:, :, None]
        return ink * np.asarray(event.color) + (1 - ink) * read(q)
    if isinstance(event, Comb):
        return read(p + rd_comb(p, event.eps, event.origin, event.direction, event.spacing, event.n_tines))
    if isinstance(event, Stroke):
        return read(p + rd_polyline(p, event.eps, event.points))
    raise TypeError(f"unknown event {event!r}")


def grid_image(scene, n):
    """The canvas after all of the scene's events: (n, n, 3)."""
    events, base_color, D = load_scene(scene)
    pad = int(MARGIN * n)
    cells = n + 2 * pad
    centers = (np.arange(cells) + 0.5) / n - MARGIN
    xs, ys = np.meshgrid(centers, centers)
    p = np.stack([xs.ravel(), ys.ravel()], axis=1)
    grid = base_color(p).reshape(cells, cells, 3)
    for event in events:
        grid = apply_event(grid, event, p, n, D)
    return grid[pad:pad + n, pad:pad + n]


def gpu_image(scene, n, spp, view=None):
    path = OUT / f"gpu_{Path(scene).stem}_{n}_{spp}.npy"
    cmd = [str(EXE), "--scene", str(scene), "--size", str(n), str(n), "--frames", str(spp),
           "--save", str(path), "--hidden", "--no-vsync"]
    if view is not None:
        cmd += ["--view", *map(str, view)]
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(f"app failed (exit code {result.returncode}):\n{result.stderr.strip()}")
    return np.load(path).astype(np.float64)


def rmse(a, b):
    m = int(BORDER * a.shape[0])
    return np.sqrt(np.mean((a[m:-m, m:-m] - b[m:-m, m:-m]) ** 2))


def smeared(image):
    """The share of pixels that are neither ink (1) nor background (0)."""
    return np.mean((image[:, :, 0] > 0.05) & (image[:, :, 0] < 0.95))


def save_figure(path, marbling, n_small, n_large, view):
    """The same small piece of the canvas, from the grids and re-evaluated by the walk."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x0, y0, x1, y1 = view
    size = 512
    fine = gpu_image(ROOT / "scenes/marbling.json", size, 64, view)
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.3))
    for ax, n in zip(axs, (n_small, n_large)):
        i0, i1, j0, j1 = int(x0 * n), int(x1 * n), int(y0 * n), int(y1 * n)
        ax.imshow(np.clip(marbling[n][j0:j1, i0:i1], 0, 1), interpolation="bilinear")
        ax.set_title(f"Grid, {n} x {n} cells", fontsize=11)
    axs[2].imshow(np.clip(fine, 0, 1))
    axs[2].set_title(f"Grid-free walk, re-evaluated at {size} x {size}", fontsize=11)
    for ax in axs:
        ax.axis("off")
    fig.suptitle(f"The same piece of the canvas, {1 / (x1 - x0):.0f}x zoom", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sizes", type=int, nargs="+", default=[256, 512, 1024, 2048])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    marbling_scene, diffusion_scene, area_scene = (ROOT / f"scenes/{s}.json" for s in ("marbling", "diffusion", "area"))
    area_events = load_scene(area_scene)[0]
    drop_area = np.pi * area_events[0].radius ** 2
    marbling = {}
    print("| Cells per side | marbling.json RMSE | diffusion.json RMSE | Drop area change | Smeared pixels, grid | "
          "Smeared pixels, grid-free | CPU seconds (marbling.json) |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for n in args.sizes:
        start = time.time()
        marbling[n] = grid_image(marbling_scene, n)
        seconds = time.time() - start
        sharp = rmse(marbling[n], gpu_image(marbling_scene, n, 64))
        spread = rmse(grid_image(diffusion_scene, n), gpu_image(diffusion_scene, n, 1024))
        area = grid_image(area_scene, n)
        change = 100 * (area[:, :, 0].mean() / drop_area - 1)
        print(f"| {n} | {sharp:.4f} | {spread:.4f} | {change:+.2f}% | {smeared(area):.3%} | "
              f"{smeared(gpu_image(area_scene, n, 16)):.3%} | {seconds:.0f} |", flush=True)
    gpu_area = gpu_image(area_scene, 1024, 16)[:, :, 0].mean()
    print(f"grid-free on the GPU: drop area change {100 * (gpu_area / drop_area - 1):+.2f}% at 1024 x 1024, 16 samples")

    half = 0.0625                                     # 8x zoom, as in the reference's figure F4
    view = (0.42 - half, 0.5 - half, 0.42 + half, 0.5 + half)
    figure = OUT / "grid_vs_walk_zoom.png"
    save_figure(figure, marbling, args.sizes[0] if len(args.sizes) < 2 else args.sizes[1], args.sizes[-1], view)
    print(f"figure: {figure}")


if __name__ == "__main__":
    main()
