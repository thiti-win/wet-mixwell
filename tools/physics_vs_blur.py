"""
Ink spreading vs a plain blur, on the GPU (the GPU version of the Python reference's F3).

Usage, from the repo folder after building (Release is faster):
  python tools/physics_vs_blur.py [--size N] [--spp N] [--exe build/Release/wet_mixwell.exe]

Renders three versions of the same drops and combs (scenes/diffusion*.json):
  interleaved: the ink spreads during the waits between the combs (diffusion.json)
  end only:    the same total spreading, all after the last comb (diffusion_end.json)
  sharp:       no spreading (diffusion.json with D = 0), then a Gaussian blur of the same
               total width, sqrt(2 D T) with T the total wait time
Spreading is a plain blur only if nothing moves the ink afterwards. So "end only" should
equal the blurred sharp image up to the random noise, and "interleaved" should not: the
combs after the first wait stretch the already-spread edges.

The noise level comes from the GPU itself: the app runs for n/2 and for n samples per
pixel. With A = average of the first n/2 samples and B = average of all n, C = 2B - A is
the average of the second n/2 alone, independent of A, so RMSE(A, C) / 2 is the noise of B.
A figure goes to build/physics_vs_blur/.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "reference"))
from mixwell_ref import Wait            # noqa: E402
from scene_io import load_scene         # noqa: E402

OUT = ROOT / "build" / "physics_vs_blur"
BORDER = 0.1    # ignore 10% at each side: the blur can't know what lies beyond the image


def render(exe, scene, size, spp):
    """The app's average of spp jittered samples per pixel, size x size pixels showing the
    canvas square 0..1."""
    path = OUT / f"{scene.stem}_{size}_{spp}.npy"
    cmd = [str(exe), "--scene", str(scene), "--size", str(size), str(size), "--frames", str(spp),
           "--save", str(path), "--hidden", "--no-vsync"]
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(f"app failed (exit code {result.returncode}):\n{result.stderr.strip()}")
    return np.load(path).astype(np.float64)


def inner(image):
    m = int(BORDER * image.shape[0])
    return image[m:-m, m:-m]


def rmse(a, b):
    return np.sqrt(np.mean((inner(a) - inner(b)) ** 2))


def render_with_noise(exe, scene, size, spp):
    """Image with spp samples per pixel, and its noise level (see the top of the file)."""
    a = render(exe, scene, size, spp // 2)
    b = render(exe, scene, size, spp)
    return b, rmse(a, 2 * b - a) / 2


def save_figure(path, sharp, spread, end_only, blur, size, spp):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 4, figsize=(14, 7))
    panels = [(sharp, "No spreading (Mixwell)"), (spread, "Spread between the combs"),
              (end_only, "Same spread, after the last comb"), (blur, "No spreading + Gaussian blur")]
    for ax, (image, title) in zip(axs[0], panels):
        ax.imshow(np.clip(image, 0, 1))
        ax.set_title(title, fontsize=10)
    diffs = [np.abs(spread - blur).mean(axis=2), np.abs(end_only - blur).mean(axis=2)]
    vmax = max(d.max() for d in diffs)
    for ax, d, title in zip(axs[1, 1:3], diffs, ("|between - blur|", "|after - blur| (noise only)")):
        h = ax.imshow(d, cmap="magma", vmin=0, vmax=vmax)
        ax.set_title(title, fontsize=10)
    fig.colorbar(h, ax=axs[1, 1:3], fraction=0.03)
    for ax in axs.flat:
        ax.axis("off")
    fig.suptitle(f"GPU, {size}x{size} pixels, {spp} samples per pixel")
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--spp", type=int, default=1024, help="samples per pixel (even)")
    parser.add_argument("--exe", type=Path, default=ROOT / "build" / "Release" / "wet_mixwell.exe")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    spread_scene, end_scene = ROOT / "scenes/diffusion.json", ROOT / "scenes/diffusion_end.json"
    events, _, D = load_scene(spread_scene)
    total_wait = sum(e.dt for e in events if isinstance(e, Wait))
    sharp_scene = OUT / "diffusion_D0.json"                    # the same events without spreading
    scene = json.loads(spread_scene.read_text())
    scene["diffusivity"] = 0.0
    sharp_scene.write_text(json.dumps(scene))

    spread, spread_noise = render_with_noise(args.exe, spread_scene, args.size, args.spp)
    end_only, end_noise = render_with_noise(args.exe, end_scene, args.size, args.spp)
    sharp = render(args.exe, sharp_scene, args.size, args.spp)
    sigma = np.sqrt(2 * D * total_wait)                        # total spread, canvas units
    blur = np.stack([gaussian_filter(sharp[:, :, c], sigma * args.size, mode="nearest") for c in range(3)], axis=2)

    print(f"{args.size}x{args.size} pixels, {args.spp} samples per pixel; D {D:g}, total wait {total_wait:g}, "
          f"blur sigma {sigma:.4f} ({sigma * args.size:.1f} pixels); RMSE over the inner {1 - 2 * BORDER:.0%}")
    results = []
    for name, image, noise in (("spread between the combs", spread, spread_noise),
                               ("spread after the last comb", end_only, end_noise)):
        diff = rmse(image, blur)
        beyond = np.sqrt(max(diff**2 - noise**2, 0.0))         # the part the noise doesn't explain
        results.append(diff / noise)
        print(f"  {name:26s} vs blur: RMSE {diff:.4f} = {diff / noise:4.1f}x its noise ({noise:.4f}); "
              f"beyond the noise: {beyond:.4f}")
    path = OUT / f"physics_vs_blur_{args.size}_{args.spp}.png"
    save_figure(path, sharp, spread, end_only, blur, args.size, args.spp)
    print(f"figure: {path}")
    as_predicted = results[0] > 3 and results[1] < 1.1
    print("as predicted (after = blur within the noise, between != blur)" if as_predicted else "NOT as predicted")


if __name__ == "__main__":
    main()
