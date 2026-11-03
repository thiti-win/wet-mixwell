"""
Ablation: the stroke cutoff (10 eps as in the paper, our default 20 eps, or none).

Usage, from the repo folder after building the Release version:
  python tools/cutoff_ablation.py [--size N] [--spp N] [--frames N]

A stroke moves nothing farther than `cutoff` x eps from it (the drift fades out over the
last 25% of that distance), so far-away pixels skip the stroke's work. That is faster, but
the faded flow is no longer exactly incompressible, so ink areas can change. Two numbers
per cutoff:
  area: scenes/area.json (the Python reference's test T4): one white drop on black, then
        20 random strokes over it. Area = the image's mean brightness (the canvas is 1 x 1),
        compared with the drop's area before the strokes. Incompressible: no change.
  speed: GPU time of the walk pass at 1920x1080, as in tools/benchmark.py (Release, vsync
        off, median of the last 300 frames), on the scenes with strokes.
A figure of the drop with each cutoff and their differences (the canvas middle, 0.25..0.75)
goes to build/cutoff_ablation/.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import benchmark                        # noqa: E402  (run_scene, conditions)

OUT = ROOT / "build" / "cutoff_ablation"
CUTOFFS = ["10", "20", "none"]
SCENES = ["area", "stroke", "marbling", "drawn", "scribbles", "heavy"]


def render(exe, scene, size, spp, cutoff):
    path = OUT / f"{scene.stem}_{size}_{spp}_{cutoff}.npy"
    cmd = [str(exe), "--scene", str(scene), "--size", str(size), str(size), "--frames", str(spp),
           "--save", str(path), "--hidden", "--no-vsync", "--cutoff", cutoff]
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(f"app failed (exit code {result.returncode}):\n{result.stderr.strip()}")
    return np.load(path).astype(np.float64)


def save_figure(path, images):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = images["none"].shape[0]
    crop = slice(n // 4, 3 * n // 4)                 # canvas 0.25..0.75, where the strokes are
    images = {c: image[crop, crop] for c, image in images.items()}
    fig, axs = plt.subplots(1, 5, figsize=(17, 3.8))
    for ax, cutoff in zip(axs, CUTOFFS):
        ax.imshow(np.clip(images[cutoff], 0, 1))
        ax.set_title("no cutoff" if cutoff == "none" else f"cutoff {cutoff} eps", fontsize=10)
    diffs = {c: np.abs(images[c] - images["none"])[:, :, 0] for c in ("10", "20")}
    vmax = max(d.max() for d in diffs.values())
    for ax, (cutoff, d) in zip(axs[3:], diffs.items()):
        h = ax.imshow(d, cmap="magma", vmin=0, vmax=vmax)
        ax.set_title(f"|cutoff {cutoff} - no cutoff|", fontsize=10)
    fig.colorbar(h, ax=axs[3:], fraction=0.03)
    for ax in axs:
        ax.axis("off")
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--size", type=int, default=1024, help="pixels per side for the area test")
    parser.add_argument("--spp", type=int, default=16, help="samples per pixel for the area test")
    parser.add_argument("--frames", type=int, default=2000, help="frames per timing run")
    parser.add_argument("--exe", type=Path, default=ROOT / "build" / "Release" / "wet_mixwell.exe")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    # Area. The drop alone (the scene's first event) gives the area before the strokes.
    scene = ROOT / "scenes/area.json"
    data = json.loads(scene.read_text())
    data["events"] = data["events"][:1]
    drop_only = OUT / "area_drop_only.json"
    drop_only.write_text(json.dumps(data))
    before = render(args.exe, drop_only, args.size, args.spp, "20")[:, :, 0].mean()
    radius = data["events"][0]["radius"]
    print(f"area test, {args.size}x{args.size} pixels, {args.spp} samples: drop area {before:.5f} "
          f"(exact {np.pi * radius**2:.5f}, {100 * (before / (np.pi * radius**2) - 1):+.2f}% from the pixels)")
    images, area_change = {}, {}
    for cutoff in CUTOFFS:
        images[cutoff] = render(args.exe, scene, args.size, args.spp, cutoff)
        area_change[cutoff] = 100 * (images[cutoff][:, :, 0].mean() / before - 1)
    figure = OUT / f"cutoff_area_{args.size}_{args.spp}.png"
    save_figure(figure, images)

    # Speed.
    line, warnings = benchmark.conditions()
    print(line)
    for w in warnings:
        print(f"WARNING: {w}")
    times = {c: {s: benchmark.run_scene(args.exe, s, args.frames, ("--cutoff", c))[1][0] for s in SCENES}
             for c in CUTOFFS}

    print()
    print("| Cutoff | Drop area change | " + " | ".join(f"`{s}.json` walk ms" for s in SCENES) + " |")
    print("| --- | ---: | " + " | ".join("---:" for _ in SCENES) + " |")
    for c in CUTOFFS:
        label = "none" if c == "none" else f"{c} eps"
        print(f"| {label} | {area_change[c]:+.2f}% | " + " | ".join(f"{times[c][s]:.3f}" for s in SCENES) + " |")
    print(f"\nfigure: {figure}")


if __name__ == "__main__":
    main()
