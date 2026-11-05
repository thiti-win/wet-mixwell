"""
Check the GPU (Vulkan) image against the Python reference for the same scene.

Usage, from the repo folder after building:
  python tools/compare.py scenes/marbling.json [--size W H] [--spp N] [--cutoff C|none]
                         [--noise independent|shared|sequence] [--exe build/Debug/wet_mixwell.exe]

1. Runs the app (in a hidden window) for `spp` frames with --save. Each frame adds one
   sample per pixel at a jittered position (R2 sequence); the app saves their average as
   float32 RGB (.npy).
2. Renders the same scene, view, size and samples with render() from
   reference/mixwell_ref.py, which uses the same R2 sequence.
3. Prints how much they differ and saves a GPU | Python | difference figure in build/compare/.

Scenes without diffusion (D = 0) must match pixel for pixel (defaults: 960x540, 4 samples).
Scenes with diffusion (D > 0) are random, and GPU and Python use different random numbers,
so they are compared statistically (defaults: 240x135, 64 samples; about a minute, as
Python is slow): see check_random(). A spread missing its factor 2 gives ratio 1.27: FAIL.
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

# D = 0. Both sides are floats. A difference above this is not rounding: some sample of
# that pixel landed on a different color.
TOLERANCE = 1e-4
# A sample lying almost exactly on a color edge can land on the other side (32-bit GPU vs
# 64-bit Python). That can only happen near edges, so the differing pixels are counted
# relative to the pixels near edges. Calibration (README): real scenes give 4e-5 to 2.5e-4,
# a sample sequence off by one gives 3e-2 to 7e-2; this limit sits about 10x from both.
MAX_EDGE_FLIP_RATE = 3e-3
# D > 0. RMSE(GPU, Python) / RMSE(Python seed 1, Python seed 2) must stay below this.
MAX_NOISE_RATIO = 1.1


def gpu_image(exe, scene, width, height, spp, npy_path, cutoff="20", noise="independent"):
    cmd = [str(exe), "--scene", str(scene), "--size", str(width), str(height),
           "--frames", str(spp), "--save", str(npy_path), "--hidden", "--cutoff", cutoff, "--noise", noise]
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    print(result.stdout.strip())
    if result.returncode != 0:
        sys.exit(f"app failed (exit code {result.returncode}):\n{result.stderr.strip()}")
    samples = int(re.search(r"(\d+) samples per pixel", result.stdout).group(1))
    return np.load(npy_path).astype(np.float64), samples      # (height, width, 3)


def reference_image(scene, width, height, spp, seed, cutoff="20"):
    events, base_color, D = load_scene(scene)
    half = 0.5 * width / height                     # same view as the app: canvas height 0..1, centered
    image, _ = render(events, width, height, extent=(0.5 - half, 0.5 + half, 0.0, 1.0),
                      spp=spp, D=D, base_color=base_color, seed=seed,
                      cutoff=None if cutoff == "none" else float(cutoff))
    return image


def near_edges(ref, radius=2):
    """Pixels with a color change within `radius` pixels in the reference image. Only there
    can a sample land on a different color (a boundary must pass close to it)."""
    h, w, _ = ref.shape
    pad = np.pad(ref, ((radius, radius), (radius, radius), (0, 0)), mode="edge")
    edge = np.zeros((h, w), bool)
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            edge |= np.abs(pad[dy:dy + h, dx:dx + w] - ref).max(axis=2) > TOLERANCE
    return edge


def check_exact(gpu, ref, samples):
    """D = 0: count the pixels where some sample landed on a different color, relative to
    the number of pixels near color edges. Differing pixels away from visible edges are
    reported too: they are expected only for streaks thinner than the sample spacing,
    which the reference's own samples can miss."""
    err = np.abs(gpu - ref).max(axis=2)             # worst color channel, per pixel
    bad = err > TOLERANCE
    edge = near_edges(ref)
    off_edge = bad & ~edge
    rate = bad.sum() / max(edge.sum(), 1)
    print(f"{samples} samples per pixel | max error {err.max():.2e} | mean error {err.mean():.2e}")
    print(f"pixels differing by more than {TOLERANCE:g}: {bad.sum()} of {bad.size} "
          f"({off_edge.sum()} of them away from visible edges)")
    print(f"pixels near color edges: {edge.sum()}; differing / edge pixels: {rate:.1e} "
          f"(PASS if <= {MAX_EDGE_FLIP_RATE:g})")
    title = f"|GPU - Python| (circled: > {TOLERANCE:g}, {bad.sum()} px)"
    return rate <= MAX_EDGE_FLIP_RATE, err, bad, title


def check_random(gpu, ref, ref2, samples):
    """D > 0: the difference between two Python runs with different seeds is the pure noise
    level. If the GPU is right, its noise is the same size, so GPU vs Python differs by about
    as much (ratio about 1). A systematic error (bias) adds to the difference: ratio > 1."""
    rmse = lambda a, b: np.sqrt(np.mean((a - b) ** 2))
    noise, diff = rmse(ref, ref2), rmse(gpu, ref)
    ratio = diff / noise
    print(f"{samples} samples per pixel | RMSE(GPU, Python) {diff:.4f} | "
          f"RMSE(Python seed 1, Python seed 2) {noise:.4f} (noise level)")
    print(f"PSNR(GPU, Python) {-20 * np.log10(diff):.1f} dB (colors 0..1)")
    print(f"ratio {ratio:.3f} (about 1 if the GPU is right; PASS if <= {MAX_NOISE_RATIO})")
    err = np.abs(gpu - ref).max(axis=2)
    title = "|GPU - Python| (random noise only, if correct)"
    return ratio <= MAX_NOISE_RATIO, err, None, title


def save_figure(path, gpu, ref, err, bad, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(15, 3.4))
    axs[0].imshow(np.clip(gpu, 0, 1))
    axs[0].set_title("GPU (Vulkan)")
    axs[1].imshow(np.clip(ref, 0, 1))
    axs[1].set_title("Python reference")
    h = axs[2].imshow(err, cmap="magma", vmin=0, vmax=max(err.max(), TOLERANCE))
    if bad is not None:
        ys, xs = np.nonzero(bad)
        axs[2].scatter(xs, ys, s=12, facecolors="none", edgecolors="cyan", linewidths=0.8)
    axs[2].set_title(title)
    fig.colorbar(h, ax=axs[2], fraction=0.03)
    for ax in axs:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scene", type=Path)
    parser.add_argument("--size", type=int, nargs=2, metavar=("W", "H"))
    parser.add_argument("--spp", type=int, help="samples per pixel (frames)")
    parser.add_argument("--cutoff", default="20", help="stroke cutoff in eps, or none (default 20)")
    parser.add_argument("--noise", default="independent",
                        help="the GPU's random numbers for waits: independent (default), shared or sequence")
    parser.add_argument("--exe", type=Path, default=ROOT / "build" / "Debug" / "wet_mixwell.exe")
    args = parser.parse_args()
    scene = args.scene.resolve()
    random = load_scene(scene)[2] > 0
    width, height = args.size or ((240, 135) if random else (960, 540))
    spp = args.spp or (64 if random else 4)

    out_dir = ROOT / "build" / "compare"
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"{scene.stem}_{width}x{height}"
    if args.cutoff != "20":
        name += f"_cutoff_{args.cutoff}"
    if args.noise != "independent":
        name += f"_noise_{args.noise}"

    gpu, samples = gpu_image(args.exe.resolve(), scene, width, height, spp, out_dir / f"{name}_gpu.npy", args.cutoff,
                             args.noise)
    if samples != spp:
        print(f"note: the app accumulated {samples} samples (asked for {spp}); Python uses {samples}")
    ref = reference_image(scene, width, height, samples, seed=1, cutoff=args.cutoff)
    np.save(out_dir / f"{name}_python.npy", ref)
    if random:
        ref2 = reference_image(scene, width, height, samples, seed=2, cutoff=args.cutoff)
        passed, err, bad, title = check_random(gpu, ref, ref2, samples)
    else:
        passed, err, bad, title = check_exact(gpu, ref, samples)

    figure = out_dir / f"{name}.png"
    save_figure(figure, gpu, ref, err, bad, title)
    print(f"figure: {figure}")
    print("PASS" if passed else "FAIL")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
