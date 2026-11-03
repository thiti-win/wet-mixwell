"""
Wet Mixwell: validation tests and demo figures for the CPU reference.

Run:  python run_experiments.py          (all, a few minutes)
      python run_experiments.py quick    (lower resolution, faster)

Outputs go to ./figures/. Every number printed here is something the GPU version
must reproduce later.
"""
import sys
import time
from pathlib import Path
import numpy as np
from scipy.special import erfc
from scipy.ndimage import gaussian_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))   # works from any folder
from mixwell_ref import (xi_series, xi_exact, rd_segment, rd_segment_reference, rd_polyline, rd_stroke,
                         Drop, Comb, Stroke, Wait, render)

QUICK = len(sys.argv) > 1 and sys.argv[1] == "quick"
OUT = Path(__file__).parent / "figures"
OUT.mkdir(exist_ok=True)

PAPER = (0.96, 0.945, 0.90)
INKS = [(0.85, 0.35, 0.19), (0.11, 0.62, 0.46), (0.09, 0.37, 0.65),
        (0.94, 0.62, 0.15), (0.55, 0.13, 0.26)]


def save_img(path, img):
    plt.imsave(path, np.clip(img, 0, 1))


# ---------------------------------------------------------------------------
# Test 1: the fast drift series vs the exact elliptic-integral formula
# ---------------------------------------------------------------------------
def test_xi():
    eta = np.logspace(-1, 1.7, 4000)
    rel = np.abs(xi_series(eta) - xi_exact(eta)) / np.abs(xi_exact(eta))
    print(f"[T1] drift series vs exact, eta in [0.1, 50]: max relative error {rel.max():.1e}")
    print(f"     reference value at eta=1: {float(xi_series(np.array([1.0]))[0]):.6f} (paper: -0.393175)")


# ---------------------------------------------------------------------------
# Test 2: rdSegment (Algorithm 1) vs SciPy DOP853 reference, error vs step size
# ---------------------------------------------------------------------------
def test_rdsegment():
    rng = np.random.default_rng(1)
    eps, a, b = 0.125, np.array([-0.5, 0.0]), np.array([0.5, 0.0])   # paper's Fig. 12 setup
    p = rng.uniform(-1, 1, (150 if QUICK else 400, 2))
    ref = rd_segment_reference(p, eps, a, b)
    alphas = [0.3, 0.1, 0.03, 0.01]
    means, maxs = [], []
    for al in alphas:
        err = np.linalg.norm(rd_segment(p, eps, a, b, alpha=al, cutoff=None) - ref, axis=1) / eps
        means.append(err.mean())
        maxs.append(err.max())
    slope = np.polyfit(np.log(alphas), np.log(means), 1)[0]
    print(f"[T2] rdSegment error (units of eps): alpha=0.1 mean {means[1]:.1e}, max {maxs[1]:.1e}; "
          f"convergence order {slope:.2f} (expect ~2)")
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    ax.loglog(alphas, means, "o-", label="mean")
    ax.loglog(alphas, maxs, "s--", label="max")
    ax.set_xlabel("step-size scale alpha")
    ax.set_ylabel("error (units of tine radius)")
    ax.set_title("rdSegment vs. DOP853 reference")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "t2_rdsegment_error.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Test 3: pure diffusion of a straight ink edge vs the exact erfc profile
# ---------------------------------------------------------------------------
def test_diffusion_edge():
    W, H = 128, 32
    sigma = 0.04                      # spread after the wait: sqrt(2*D*dt)
    D, dt = sigma**2 / 2, 1.0
    ink_left = lambda q: np.where((q[:, 0] < 0.5)[:, None], 1.0, 0.0) * np.ones((1, 3))
    events = [Wait(dt)]
    # exact answer, averaged over each pixel's width (fine sub-sampling)
    xs = (np.arange(W)[:, None] + (np.arange(64)[None, :] + 0.5) / 64) / W
    exact = (0.5 * erfc((xs - 0.5) / (sigma * np.sqrt(2)))).mean(axis=1)
    exact_img = np.tile(exact, (H, 1))
    spps = [1, 4, 16, 64, 256, 1024]
    _, shots = render(events, W, H, extent=(0, 1, 0, 0.25), spp=spps[-1], D=D,
                      base_color=ink_left, seed=3, snapshots=spps)
    errs = []
    for s in spps:
        est = shots[s][:, :, 0]
        errs.append(np.linalg.norm(est - exact_img) / np.linalg.norm(exact_img))
    slope = np.polyfit(np.log(spps), np.log(errs), 1)[0]
    print(f"[T3] ink edge vs erfc: relative L2 error at 1024 spp = {100 * errs[-1]:.2f}% "
          f"(target <= 2%); convergence slope {slope:.2f} (expect -0.5)")
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
    x = (np.arange(W) + 0.5) / W
    axs[0].plot(x, shots[1][H // 2, :, 0], ".", ms=3, alpha=0.6, label="1 spp (one row)")
    axs[0].plot(x, shots[1024][H // 2, :, 0], "-", label="1024 spp (one row)")
    axs[0].plot(x, exact, "k--", lw=1, label="exact erfc")
    axs[0].set_xlabel("x")
    axs[0].set_ylabel("ink fraction")
    axs[0].set_title("Ink edge after spreading")
    axs[0].legend(fontsize=8)
    axs[1].loglog(spps, errs, "o-", label="measured")
    axs[1].loglog(spps, errs[0] * (np.array(spps) / spps[0]) ** -0.5, "k--", lw=1, label="slope -1/2")
    axs[1].set_xlabel("samples per pixel")
    axs[1].set_ylabel("relative L2 error")
    axs[1].set_title("Averaging converges")
    axs[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "t3_diffusion_edge.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Test 4: incompressibility, an ink drop keeps its area after 20 strokes
# ---------------------------------------------------------------------------
def area_scene():
    """T4: one white drop (radius 0.12) in the middle, then 20 random short strokes over it."""
    rng = np.random.default_rng(7)
    drop = Drop((0.5, 0.5), 0.12, (1.0, 1.0, 1.0))
    strokes = []
    for _ in range(20):
        a = rng.uniform(0.3, 0.7, 2)
        b = np.clip(a + rng.uniform(-0.2, 0.2, 2), 0.25, 0.75)
        strokes.append(Stroke([a, b], eps=0.02))
    return drop, strokes


def test_area():
    drop, strokes = area_scene()
    R = drop.radius
    black = lambda q: np.zeros((len(q), 3))
    n = 256 if QUICK else 512
    def area(events, cutoff):
        t0 = time.time()
        img, _ = render(events, n, n, spp=4, base_color=black, cutoff=cutoff, seed=1)
        return img[:, :, 0].mean(), time.time() - t0      # canvas is 1 x 1
    a0, _ = area([drop], 10.0)
    true = np.pi * R**2
    print(f"[T4] drop area: true {true:.5f}; measured before strokes {a0:.5f} "
          f"({100 * (a0 / true - 1):+.2f}% = pixel discretization)")
    # The cutoff skips far-away math (faster) but the faded edge is not perfectly
    # area-preserving. This is a speed vs. accuracy tradeoff worth reporting.
    for cut in (10.0, 20.0, None):
        a, secs = area([drop] + strokes, cut)
        label = "no cutoff" if cut is None else f"cutoff {cut:.0f}*eps"
        print(f"     after 20 strokes, {label:>15}: area change {100 * (a / a0 - 1):+.2f}% "
              f"(target |change| <= 0.5%), CPU time {secs:.1f}s")


# ---------------------------------------------------------------------------
# Test 5: stepping along a whole stroke (rd_stroke) vs one run per segment (rd_polyline)
# ---------------------------------------------------------------------------
def test_stroke_stepping():
    rng = np.random.default_rng(5)
    eps = 0.01
    # (a) A one-segment stroke must give exactly the old rd_segment result.
    p = rng.uniform(0, 1, (500, 2))
    a, b = np.array([0.2, 0.4]), np.array([0.7, 0.6])
    diff = max(np.abs(rd_stroke(p, eps, [a, b], cutoff=c) - rd_segment(p, eps, a, b, cutoff=c)).max()
               for c in (None, 20.0))
    print(f"[T5] one-segment stroke: rd_stroke vs rd_segment, max difference {diff:.1e} (expect 0)")

    # (b) A wavy stroke made of many short segments, like one drawn with the mouse.
    t = np.linspace(0, 1, 250)
    pts = np.stack([0.05 + 0.9 * t, 0.5 + 0.2 * np.sin(2 * np.pi * 1.5 * t)], axis=1)
    n_far, n_near = (30, 10) if QUICK else (80, 20)
    p = np.concatenate([rng.uniform([0.0, 0.25], [1.0, 0.75], (n_far, 2)),
                        pts[rng.integers(0, 250, n_near)] + rng.normal(0, 2 * eps, (n_near, 2))])
    # Exact answer (no cutoff): undo each segment exactly with SciPy DOP853, last one first.
    exact = p.copy()
    for k in range(len(pts) - 2, -1, -1):
        exact += rd_segment_reference(exact, eps, pts[k], pts[k + 1])
    exact -= p
    print(f"[T5] wavy stroke, {len(pts) - 1} segments of length {np.mean(np.linalg.norm(np.diff(pts, axis=0), axis=1)):.4f}, "
          f"eps {eps}, {len(p)} points (no cutoff):")
    rows = []
    for al in (0.2, 0.1, 0.05):
        for name, fn in (("one run per segment", rd_polyline), ("whole stroke", rd_stroke)):
            d, steps = fn(p, eps, pts, alpha=al, cutoff=None, count_steps=True)
            err = np.linalg.norm(d - exact, axis=1) / eps
            rows.append((al, name, err.mean(), err.max(), steps.mean()))
            print(f"     alpha {al:<4} {name:20s}: error mean {err.mean():.1e} eps, max {err.max():.1e} eps; "
                  f"{steps.mean():6.1f} steps per point")
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    for name, marker in (("one run per segment", "s--"), ("whole stroke", "o-")):
        r = [row for row in rows if row[1] == name]
        ax.loglog([row[4] for row in r], [row[2] for row in r], marker, label=name)
        for row in r:
            ax.annotate(f"{row[0]}", (row[4], row[2]), textcoords="offset points", xytext=(4, 4), fontsize=7)
    ax.set_xlabel("steps per point (2 kernel evaluations each)")
    ax.set_ylabel("mean error (units of eps)")
    ax.set_title("Wavy stroke, 249 segments (labels: alpha)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "t5_stroke_stepping.png", dpi=150)
    plt.close(fig)

    # (c) The same stroke as rendered: with the 20 eps cutoff, over a grid of pixels. Far
    #     segments are then skipped by both methods, which removes most of the saving.
    nx, ny = (80, 45) if QUICK else (160, 90)
    xs, ys = np.meshgrid(np.linspace(0, 1, nx), np.linspace(0, 1, ny))
    grid = np.stack([xs.ravel(), ys.ravel()], axis=1)
    _, old = rd_polyline(grid, eps, pts, cutoff=20.0, count_steps=True)
    _, new = rd_stroke(grid, eps, pts, cutoff=20.0, count_steps=True)
    moved = new > 0
    print(f"[T5] with the 20 eps cutoff, {nx}x{ny} pixels ({moved.mean():.0%} within reach of the stroke): "
          f"{old[moved].mean():.0f} steps per pixel one run per segment, {new[moved].mean():.0f} whole stroke "
          f"(the GPU keeps one run per segment)")


# ---------------------------------------------------------------------------
# Demo scenes
# ---------------------------------------------------------------------------
def stone_drops(rng, n):
    return [Drop(tuple(rng.uniform(0.05, 0.95, 2)), rng.uniform(0.05, 0.09),
                 INKS[i % len(INKS)]) for i in range(n)]


def gel_git(eps, spacing, offset=0.0):
    """Two staggered comb passes: left-to-right, then right-to-left (chevron pattern)."""
    return [Comb((0.5, 0.5 + offset), (1, 0), spacing, int(1.2 / spacing), eps),
            Comb((0.5, 0.5 + offset + spacing / 2), (-1, 0), spacing, int(1.2 / spacing), eps)]


def swirl_stroke(eps):
    t = np.linspace(0, 1, 25)
    pts = np.stack([0.15 + 0.7 * t, 0.5 + 0.22 * np.sin(2 * np.pi * 1.5 * t)], axis=1)
    return Stroke(list(pts), eps)


def demo_marbling():
    rng = np.random.default_rng(11)
    events = stone_drops(rng, 60) + gel_git(0.012, 0.06) + [swirl_stroke(0.04)]
    n = 256 if QUICK else 384
    t0 = time.time()
    img, _ = render(events, n, n, spp=16)
    save_img(OUT / "f1_marbling_D0.png", img)
    # resolution independence: zoom 8x into a small window and re-render at the same pixel count
    cx, cy, half = 0.42, 0.5, 0.0625
    zoom, _ = render(events, n, n, extent=(cx - half, cx + half, cy - half, cy + half), spp=16)
    j0, j1 = int((cy - half) * n), int((cy + half) * n)
    i0, i1 = int((cx - half) * n), int((cx + half) * n)
    crop = img[j0:j1, i0:i1]
    upscaled = np.kron(crop, np.ones((n // crop.shape[0], n // crop.shape[1], 1)))
    fig, axs = plt.subplots(1, 2, figsize=(8, 4.2))
    axs[0].imshow(np.clip(upscaled, 0, 1))
    axs[0].set_title("8x zoom: enlarge stored pixels")
    axs[1].imshow(np.clip(zoom, 0, 1))
    axs[1].set_title("8x zoom: re-evaluate formulas")
    for ax in axs:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "f4_zoom_resolution_independence.png", dpi=120)
    plt.close(fig)
    print(f"[F1] marbling demo + zoom rendered in {time.time() - t0:.0f}s")


def diffusion_scene(rng, spread_order="interleaved"):
    drops = stone_drops(rng, 45)
    combs1 = gel_git(0.014, 0.07)
    combs2 = [Comb((0.5, 0.5), (0, 1), 0.08, 15, 0.016)]
    if spread_order == "interleaved":
        return drops + [Wait(1.0)] + combs1 + [Wait(1.0)] + combs2
    if spread_order == "end_only":
        return drops + combs1 + combs2 + [Wait(2.0)]
    return drops + combs1 + combs2                      # no spreading


def demo_diffusion_and_blur():
    n = 192 if QUICK else 256
    spp = 128 if QUICK else 256
    sigma_one_wait = 0.012                    # spread per wait: sqrt(2*D*dt)
    D = sigma_one_wait**2 / 2
    t0 = time.time()
    phys, shots = render(diffusion_scene(np.random.default_rng(5), "interleaved"), n, n,
                         spp=spp, D=D, seed=1, snapshots=(1, 4, 16, 64, spp))
    phys_b, _ = render(diffusion_scene(np.random.default_rng(5), "interleaved"), n, n,
                       spp=spp, D=D, seed=2)
    sharp, _ = render(diffusion_scene(np.random.default_rng(5), "none"), n, n, spp=16)
    end_only, _ = render(diffusion_scene(np.random.default_rng(5), "end_only"), n, n,
                         spp=spp, D=D, seed=3)
    sigma_total_px = np.sqrt(2) * sigma_one_wait * n      # two waits -> total spread
    blur = np.stack([gaussian_filter(sharp[:, :, c], sigma_total_px, mode="nearest")
                     for c in range(3)], axis=2)
    m = int(0.1 * n)                                      # ignore borders
    rmse = lambda u, v: np.sqrt(np.mean((u[m:-m, m:-m] - v[m:-m, m:-m]) ** 2))
    noise = rmse(phys, phys_b) / np.sqrt(2)
    print(f"[F2/F3] {time.time() - t0:.0f}s. RMSE vs plain blur: interleaved physics "
          f"{rmse(phys, blur):.4f}, spread-only-at-end {rmse(end_only, blur):.4f}; "
          f"Monte Carlo noise floor {noise:.4f}")

    fig, axs = plt.subplots(1, 5, figsize=(14, 3.2))
    for ax, s in zip(axs, (1, 4, 16, 64, spp)):
        ax.imshow(np.clip(shots[s], 0, 1))
        ax.set_title(f"{s} spp")
        ax.axis("off")
    fig.suptitle("Ink spreading: averaging more samples removes the grain")
    fig.tight_layout()
    fig.savefig(OUT / "f2_diffusion_convergence.png", dpi=120)
    plt.close(fig)

    diff = np.abs(phys - blur).mean(axis=2)
    fig, axs = plt.subplots(1, 4, figsize=(14, 3.6))
    panels = [(sharp, "No spreading (Mixwell)"), (phys, "Spread between stirs (ours)"),
              (blur, "Sharp result + Gaussian blur"), (None, "|ours - blur|")]
    for ax, (im, title) in zip(axs, panels):
        if im is None:
            h = ax.imshow(diff, cmap="magma", vmin=0, vmax=max(diff.max(), 1e-6))
            fig.colorbar(h, ax=ax, fraction=0.046)
        else:
            ax.imshow(np.clip(im, 0, 1))
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "f3_physics_vs_blur.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    test_xi()
    test_rdsegment()
    test_diffusion_edge()
    test_area()
    test_stroke_stepping()
    demo_marbling()
    demo_diffusion_and_blur()
    print(f"Figures written to {OUT}")
