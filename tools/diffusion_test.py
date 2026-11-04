"""
Ink diffusion on the GPU vs the exact answer (the reference's test T3, run on the GPU).

A straight ink edge at x = 0.5 that only spreads (one wait, spread sigma = sqrt(2 D dt))
has an exact profile: ink fraction = erfc((x - 0.5) / (sigma * sqrt(2))) / 2.
This runs the app on scenes/diffusion_edge.json in T3's setup (128 x 32 pixels showing
x 0..1, y 0..0.25) at 1, 4, ..., 1024 samples per pixel and checks the proposal's targets:
  - relative L2 error at 1024 samples <= 2%
  - error shrinking like samples^(-1/2): log-log slope -0.5 +- 0.1 (Monte Carlo convergence)

Usage, from the repo folder after building:
  python tools/diffusion_test.py [--noise independent|shared|sequence] [--exe build/Debug/wet_mixwell.exe]
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.special import erfc

ROOT = Path(__file__).resolve().parent.parent
SCENE = ROOT / "scenes" / "diffusion_edge.json"
WIDTH, HEIGHT = 128, 32
VIEW = (0.0, 0.0, 1.0, 0.25)                    # x0, y0, x1, y1 (same as T3's extent)
SIGMA = 0.04
SAMPLES = [1, 4, 16, 64, 256, 1024]


def gpu_image(exe, spp, npy_path, noise="independent"):
    cmd = [str(exe), "--scene", str(SCENE), "--size", str(WIDTH), str(HEIGHT),
           "--view", *map(str, VIEW), "--frames", str(spp), "--no-vsync", "--save", str(npy_path), "--hidden",
           "--noise", noise]
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(f"app failed (exit code {result.returncode}):\n{result.stdout}\n{result.stderr}")
    if "validation messages: 0" not in result.stdout:
        sys.exit(f"validation messages reported:\n{result.stdout}")
    samples = int(re.search(r"(\d+) samples per pixel", result.stdout).group(1))
    return np.load(npy_path)[:, :, 0].astype(np.float64), samples   # ink fraction = red channel


def exact_image():
    # The exact profile averaged over each pixel's width (fine sub-sampling), as in T3.
    x0, _, x1, _ = VIEW
    xs = x0 + (np.arange(WIDTH)[:, None] + (np.arange(64)[None, :] + 0.5) / 64) / WIDTH * (x1 - x0)
    profile = (0.5 * erfc((xs - 0.5) / (SIGMA * np.sqrt(2)))).mean(axis=1)
    return np.tile(profile, (HEIGHT, 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exe", type=Path, default=ROOT / "build" / "Debug" / "wet_mixwell.exe")
    parser.add_argument("--noise", default="independent", help="independent (default), shared or sequence")
    args = parser.parse_args()
    out_dir = ROOT / "build" / "compare"
    out_dir.mkdir(parents=True, exist_ok=True)

    exact = exact_image()
    errors, images = [], {}
    for spp in SAMPLES:
        image, samples = gpu_image(args.exe.resolve(), spp, out_dir / f"diffusion_edge_{spp}.npy", args.noise)
        assert samples == spp, f"asked for {spp} samples, got {samples}"
        images[spp] = image
        errors.append(np.linalg.norm(image - exact) / np.linalg.norm(exact))
        print(f"{spp:5d} samples per pixel: relative L2 error {100 * errors[-1]:.2f}%")
    slope = np.polyfit(np.log(SAMPLES), np.log(errors), 1)[0]
    print(f"convergence slope {slope:.2f} (expect -0.5 +- 0.1); error at 1024 samples "
          f"{100 * errors[-1]:.2f}% (target <= 2%)")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
    x = VIEW[0] + (np.arange(WIDTH) + 0.5) / WIDTH * (VIEW[2] - VIEW[0])
    axs[0].plot(x, images[1][HEIGHT // 2], ".", ms=3, alpha=0.6, label="GPU, 1 sample (one row)")
    axs[0].plot(x, images[1024][HEIGHT // 2], "-", label="GPU, 1024 samples (one row)")
    axs[0].plot(x, exact[HEIGHT // 2], "k--", lw=1, label="exact erfc")
    axs[0].set_xlabel("x")
    axs[0].set_ylabel("ink fraction")
    axs[0].set_title("Ink edge after spreading (GPU)")
    axs[0].legend(fontsize=8)
    axs[1].loglog(SAMPLES, errors, "o-", label="GPU")
    axs[1].loglog(SAMPLES, errors[0] * (np.array(SAMPLES) / SAMPLES[0]) ** -0.5, "k--", lw=1, label="slope -1/2")
    axs[1].set_xlabel("samples per pixel")
    axs[1].set_ylabel("relative L2 error")
    axs[1].set_title("Averaging converges (GPU)")
    axs[1].legend(fontsize=8)
    fig.tight_layout()
    figure = out_dir / "diffusion_edge.png"
    fig.savefig(figure, dpi=150)
    plt.close(fig)
    print(f"figure: {figure}")

    passed = errors[-1] <= 0.02 and abs(slope + 0.5) <= 0.1
    print("PASS" if passed else "FAIL")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
