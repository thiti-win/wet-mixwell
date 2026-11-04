"""
Ablation: where the random numbers of the ink-spreading steps come from.

Usage, from the repo folder after building:
  python tools/noise_ablation.py [--exe build/Release/wet_mixwell.exe]

Three choices (the app's --noise option):
  independent: fresh random numbers for every pixel, sample and wait (the default)
  shared:      all pixels use the same random numbers in a sample, so every frame is the
               whole picture shifted by one random step
  sequence:    low-discrepancy: each pixel walks an evenly spread sequence (start + sample
               x an irrational step, mod 1) from its own random start
All three average to the right answer. They differ in what the error looks like and how
fast it shrinks. Measured with the exact ink edge of tools/diffusion_test.py (one wait,
erfc profile) at 1 to 1024 samples per pixel, and shown on scenes/diffusion.json at a few
samples per pixel. A figure goes to build/noise_ablation/.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import diffusion_test as edge           # noqa: E402  (the exact edge test: gpu_image, exact_image, SAMPLES)

OUT = ROOT / "build" / "noise_ablation"
MODES = ["independent", "shared", "sequence"]
PREVIEW_SPP = 8                          # samples per pixel for the diffusion.json previews
PREVIEW_SIZE = 384


def preview(exe, mode):
    path = OUT / f"diffusion_{mode}_{PREVIEW_SPP}.npy"
    cmd = [str(exe), "--scene", "scenes/diffusion.json", "--size", str(PREVIEW_SIZE), str(PREVIEW_SIZE),
           "--frames", str(PREVIEW_SPP), "--save", str(path), "--hidden", "--no-vsync", "--noise", mode]
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(f"app failed (exit code {result.returncode}):\n{result.stderr.strip()}")
    return np.load(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exe", type=Path, default=ROOT / "build" / "Release" / "wet_mixwell.exe")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    exact = edge.exact_image()
    errors, slopes = {}, {}
    for mode in MODES:
        errors[mode] = []
        for spp in edge.SAMPLES:
            image, _ = edge.gpu_image(args.exe.resolve(), spp, OUT / f"edge_{mode}_{spp}.npy", mode)
            errors[mode].append(np.linalg.norm(image - exact) / np.linalg.norm(exact))
        slopes[mode] = np.polyfit(np.log(edge.SAMPLES), np.log(errors[mode]), 1)[0]

    print("Relative L2 error of the ink edge vs the exact erfc profile:")
    print("| Random numbers | " + " | ".join(f"{s} spp" for s in edge.SAMPLES) + " | Slope |")
    print("| --- | " + " | ".join("---:" for _ in edge.SAMPLES) + " | ---: |")
    for mode in MODES:
        print(f"| {mode} | " + " | ".join(f"{100 * e:.2f}%" for e in errors[mode]) + f" | {slopes[mode]:.2f} |")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 4, figsize=(17, 4.8))
    for mode, marker in zip(MODES, ("o-", "s-", "^-")):
        axs[0].loglog(edge.SAMPLES, errors[mode], marker, label=f"{mode} (slope {slopes[mode]:.2f})")
    first = errors["independent"][0]
    axs[0].loglog(edge.SAMPLES, first * (np.array(edge.SAMPLES) / edge.SAMPLES[0]) ** -0.5, "k--", lw=1,
                  label="slope -1/2")
    axs[0].set_xlabel("samples per pixel")
    axs[0].set_ylabel("relative L2 error (ink edge)")
    axs[0].legend(fontsize=8)
    for ax, mode in zip(axs[1:], MODES):
        ax.imshow(np.clip(preview(args.exe, mode), 0, 1))
        ax.set_title(f"{mode}, {PREVIEW_SPP} samples per pixel", fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    figure = OUT / "noise_ablation.png"
    fig.savefig(figure, dpi=110)
    plt.close(fig)
    print(f"figure: {figure}")


if __name__ == "__main__":
    main()
