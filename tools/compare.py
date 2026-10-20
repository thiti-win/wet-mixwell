"""
Check the GPU (Vulkan) image against the Python reference for the same scene.

Usage, from the repo folder after building:
  python tools/compare.py scenes/drops.json [--size 960 540] [--exe build/Debug/wet_mixwell.exe]

1. Runs the app with --save, which writes the GPU image to a .npy file.
2. Computes the same pixels with reference/mixwell_ref.py (same scene, view and size).
3. Prints how much they differ and saves a GPU | Python | difference figure in build/compare/.

For now the app takes one sample at each pixel center, so the Python side does the same
(walk_back at the pixel centers) and the scene must have no diffusion (D = 0).
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "reference"))
from mixwell_ref import walk_back      # noqa: E402
from scene_io import load_scene        # noqa: E402

# The app stores 8 bits per color channel, so its values are rounded to steps of 1/255.
# Differences up to half a step are rounding; anything above one step is a real mismatch.
TOLERANCE = 1.0 / 255
# Allowed share of mismatched pixels: samples lying almost exactly on an edge can land on
# the other side because the GPU computes in 32-bit floats and Python in 64-bit.
MAX_MISMATCH_FRACTION = 1e-4


def gpu_image(exe, scene, width, height, npy_path):
    cmd = [str(exe), "--scene", str(scene), "--size", str(width), str(height), "--save", str(npy_path)]
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    print(result.stdout.strip())
    if result.returncode != 0:
        sys.exit(f"app failed (exit code {result.returncode}):\n{result.stderr.strip()}")
    rgba = np.load(npy_path)                       # (height, width, 4) bytes
    return rgba[:, :, :3].astype(np.float64) / 255.0


def reference_image(scene, width, height):
    events, base_color, D = load_scene(scene)
    if D != 0:
        sys.exit("this comparison needs D = 0 (diffusion is random; compared differently later)")
    half = 0.5 * width / height                     # same view as the app: canvas height 0..1, centered
    x0, x1, y0, y1 = 0.5 - half, 0.5 + half, 0.0, 1.0
    rows, cols = np.mgrid[0:height, 0:width]
    px = x0 + (cols.ravel() + 0.5) / width * (x1 - x0)    # pixel centers, like the app
    py = y0 + (rows.ravel() + 0.5) / height * (y1 - y0)
    color = walk_back(np.stack([px, py], axis=1), events, D, np.random.default_rng(0), base_color)
    return color.reshape(height, width, 3)


def save_figure(path, gpu, ref, err, bad):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(15, 3.4))
    axs[0].imshow(np.clip(gpu, 0, 1))
    axs[0].set_title("GPU (Vulkan)")
    axs[1].imshow(np.clip(ref, 0, 1))
    axs[1].set_title("Python reference")
    h = axs[2].imshow(err, cmap="magma", vmin=0, vmax=max(err.max(), TOLERANCE))
    ys, xs = np.nonzero(bad)
    axs[2].scatter(xs, ys, s=12, facecolors="none", edgecolors="cyan", linewidths=0.8)
    axs[2].set_title(f"|GPU - Python| (circled: > 1/255, {bad.sum()} px)")
    fig.colorbar(h, ax=axs[2], fraction=0.03)
    for ax in axs:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scene", type=Path)
    parser.add_argument("--size", type=int, nargs=2, default=[960, 540], metavar=("W", "H"))
    parser.add_argument("--exe", type=Path, default=ROOT / "build" / "Debug" / "wet_mixwell.exe")
    args = parser.parse_args()
    width, height = args.size
    scene = args.scene.resolve()

    out_dir = ROOT / "build" / "compare"
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"{scene.stem}_{width}x{height}"

    gpu = gpu_image(args.exe.resolve(), scene, width, height, out_dir / f"{name}_gpu.npy")
    ref = reference_image(scene, width, height)

    err = np.abs(gpu - ref).max(axis=2)            # worst color channel, per pixel
    bad = err > TOLERANCE
    mse = np.mean((gpu - ref) ** 2)
    psnr = float("inf") if mse == 0 else 10 * np.log10(1.0 / mse)
    print(f"max error {err.max():.4f} | mean error {err.mean():.6f} | PSNR {psnr:.1f} dB")
    print(f"pixels beyond 8-bit rounding (> 1/255): {bad.sum()} of {bad.size} ({100 * bad.mean():.4f}%)")

    figure = out_dir / f"{name}.png"
    save_figure(figure, gpu, ref, err, bad)
    print(f"figure: {figure}")

    passed = bad.mean() <= MAX_MISMATCH_FRACTION
    print("PASS" if passed else f"FAIL (more than {100 * MAX_MISMATCH_FRACTION:.2f}% of pixels differ)")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
