"""
Check the GPU (Vulkan) image against the Python reference for the same scene.

Usage, from the repo folder after building:
  python tools/compare.py scenes/marbling.json [--size 960 540] [--spp 4] [--exe build/Debug/wet_mixwell.exe]

1. Runs the app (in a hidden window) for `spp` frames with --save. Each frame adds one sample per pixel at a
   jittered position (R2 sequence); the app saves their average as float32 RGB (.npy).
2. Renders the same scene, view, size and samples with render() from
   reference/mixwell_ref.py, which uses the same R2 sequence.
3. Prints how much they differ and saves a GPU | Python | difference figure in build/compare/.

For now the scene must have no diffusion (D = 0).
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "reference"))
from mixwell_ref import render         # noqa: E402
from scene_io import load_scene        # noqa: E402

# Both sides are floats now. A difference above this is not rounding: some sample of that
# pixel landed on a different color.
TOLERANCE = 1e-4
# A sample lying almost exactly on a color edge can land on the other side (32-bit GPU vs
# 64-bit Python). Allowed: this share of all samples (pixels x samples per pixel); the worst
# real result so far is 8e-6 (marbling.json), so this keeps a margin of about 4x.
MAX_FLIP_FRACTION = 3e-5


def gpu_image(exe, scene, width, height, spp, npy_path):
    cmd = [str(exe), "--scene", str(scene), "--size", str(width), str(height),
           "--frames", str(spp), "--save", str(npy_path), "--hidden"]
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    print(result.stdout.strip())
    if result.returncode != 0:
        sys.exit(f"app failed (exit code {result.returncode}):\n{result.stderr.strip()}")
    samples = int(re.search(r"(\d+) samples per pixel", result.stdout).group(1))
    return np.load(npy_path).astype(np.float64), samples      # (height, width, 3)


def reference_image(scene, width, height, spp):
    events, base_color, D = load_scene(scene)
    if D != 0:
        sys.exit("this comparison needs D = 0 (diffusion is random; compared differently later)")
    half = 0.5 * width / height                     # same view as the app: canvas height 0..1, centered
    image, _ = render(events, width, height, extent=(0.5 - half, 0.5 + half, 0.0, 1.0),
                      spp=spp, D=D, base_color=base_color)
    return image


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
    axs[2].set_title(f"|GPU - Python| (circled: > {TOLERANCE:g}, {bad.sum()} px)")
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
    parser.add_argument("--spp", type=int, default=4, help="samples per pixel (frames)")
    parser.add_argument("--exe", type=Path, default=ROOT / "build" / "Debug" / "wet_mixwell.exe")
    args = parser.parse_args()
    width, height = args.size
    scene = args.scene.resolve()

    out_dir = ROOT / "build" / "compare"
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"{scene.stem}_{width}x{height}"

    gpu, samples = gpu_image(args.exe.resolve(), scene, width, height, args.spp, out_dir / f"{name}_gpu.npy")
    if samples != args.spp:
        print(f"note: the app accumulated {samples} samples (asked for {args.spp}); Python uses {samples}")
    ref = reference_image(scene, width, height, samples)

    err = np.abs(gpu - ref).max(axis=2)            # worst color channel, per pixel
    bad = err > TOLERANCE
    allowed = MAX_FLIP_FRACTION * bad.size * samples
    print(f"{samples} samples per pixel | max error {err.max():.2e} | mean error {err.mean():.2e}")
    print(f"pixels differing by more than {TOLERANCE:g}: {bad.sum()} of {bad.size} "
          f"(allowed: {allowed:.0f}, i.e. {MAX_FLIP_FRACTION:g} of all samples)")

    figure = out_dir / f"{name}.png"
    save_figure(figure, gpu, ref, err, bad)
    print(f"figure: {figure}")

    passed = bad.sum() <= allowed
    print("PASS" if passed else "FAIL (too many pixels differ)")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
