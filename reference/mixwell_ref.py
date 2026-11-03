"""
Wet Mixwell: CPU reference implementation (NumPy).

This is the slow-but-trusted version of the project. The GPU (Vulkan) version must
produce the same pictures; we compare the two pixel by pixel.

Big idea, in one paragraph
--------------------------
The artist does a list of EVENTS in order: drop ink, wait, drag a comb, drag a stroke...
To color one pixel, we walk BACKWARD through that list ("where was this bit of paint
before the last event? and before the one before that?"). Each Mixwell event has a
formula that answers that question (a "reverse-drift function", RDF). When we reach
the start, we read the original paint color there. No grid is ever stored, so the
picture is sharp at any zoom.

Our extension (ink diffusion): during a WAIT event the ink spreads. In the backward
walk we add a small random step (a 2D Gaussian vector, spread sqrt(2*D*dt) per axis).
One sample per pixel is grainy; averaging many samples gives the exact spread-out
result (this is the Feynman-Kac idea).

Paper: D. L. James and E. James, "Mixwell: Sharp 2D Fluid Brushes for Progressive
Physics-Based Mixing", ACM TOG 45(4), 2026. Section/equation numbers below refer to it.
"""
from dataclasses import dataclass, field
import numpy as np

# ---------------------------------------------------------------------------
# 1. Infinite straight strokes (comb tines): the 1D drift xi (Sec. 3.3, App. B)
# ---------------------------------------------------------------------------
# A tine of radius eps moving along an infinitely long straight line drags nearby
# paint along the line. How far depends only on the distance to the line (in units
# of eps). The exact answer uses elliptic integrals (eq. 15); the paper gives a fast
# 3-piece approximation (App. B), used here. It is checked against the exact formula
# in run_experiments.py.

Y_NEAR = 0.8220844420096408
Y_FAR = 6.50416858646776
DELTA = 0.002  # regularization of the log singularity right on the tine path (App. B)


def _x_near(y):
    y2 = y * y
    return (-0.039720771 - 0.16369764 * y2 + 0.0076619254 * y2**2
            - 0.00096477622 * y2**3 + 0.00015811568 * y2**4
            + (0.5 + 0.09375 * y2 - 0.0073242188 * y2**2
               + 0.0010681152 * y2**3 - 0.00018775463 * y2**4) * np.log(y))


def _x_mid(y):
    g = y - 2.3
    num = (-0.0413839 - 0.0937878 * g - 0.043355 * g**2 - 0.0068946 * g**3
           + 1.77539e-6 * g**4 - 1.01973e-7 * g**5)
    den = (1 + 3.26035 * g + 3.66495 * g**2 + 2.08615 * g**3 + 0.665761 * g**4
           + 0.115772 * g**5 + 0.00875686 * g**6)
    return num / den


def _x_far(y):
    return -np.pi / 256 * (64 / y**3 - 192 / y**5 + 600 / y**7 - 1960 / y**9 + 6615 / y**11)


def xi_series(eta):
    """1D reverse drift for a unit-radius tine, as a function of distance eta to its path.
    Negative: paint ends up pulled back against the tine's direction of motion."""
    y = np.sqrt(np.asarray(eta, dtype=float) ** 2 + DELTA**2)
    out = np.empty_like(y)
    near, far = y < Y_NEAR, y > Y_FAR
    mid = ~(near | far)
    out[near] = _x_near(y[near])
    out[mid] = _x_mid(y[mid])
    out[far] = _x_far(y[far])
    return 2.0 * out


def xi_exact(eta):
    """Exact 1D drift (eq. 15), via SciPy's complete elliptic integrals. For checking only."""
    from scipy.special import ellipk, ellipe
    eta = np.abs(np.asarray(eta, dtype=float))
    m = -4.0 / eta**2
    return -(1.0 / eta) * ((eta**2 + 2) * ellipk(m) - eta**2 * ellipe(m))


def rd_line(p, eps, origin, direction):
    """Reverse drift of points p (N,2) for one tine moving along an infinite line (eq. 33)."""
    d = np.asarray(direction, float)
    d = d / np.linalg.norm(d)
    d_perp = np.array([-d[1], d[0]])
    dist = (p - np.asarray(origin, float)) @ d_perp
    return (eps * xi_series(np.abs(dist) / eps))[:, None] * d[None, :]


def rd_comb(p, eps, origin, direction, spacing, n_tines):
    """A comb = several parallel tines. 1D drifts simply add up (Sec. 5.7, 'Line combs')."""
    d = np.asarray(direction, float)
    d = d / np.linalg.norm(d)
    d_perp = np.array([-d[1], d[0]])
    total = np.zeros_like(p)
    for k in range(n_tines):
        offset = (k - (n_tines - 1) / 2) * spacing
        total += rd_line(p, eps, np.asarray(origin, float) + offset * d_perp, d)
    return total


# ---------------------------------------------------------------------------
# 2. The Mixwell brush kernel (Sec. 4, eqs. 25-27)
# ---------------------------------------------------------------------------
def apply_kernel_body(r, v, eps):
    """Body-frame kernel K^B(r) applied to vectors v:  K^B v = (A-1) v + B r (r.v).
    r: (N,2) position relative to the brush tip. Simple algebra, no special functions."""
    rn = np.linalg.norm(r, axis=1)
    reps = np.sqrt(rn * rn + eps * eps)
    a_minus_1 = -rn * (rn * rn + 2 * eps * eps) / reps**3
    safe = np.maximum(rn, 1e-12)
    b = eps * eps / (safe * reps**3)          # B*r*(r.v) -> 0 smoothly as r -> 0
    rv = np.sum(r * v, axis=1)
    return a_minus_1[:, None] * v + (b * rv)[:, None] * r


# ---------------------------------------------------------------------------
# 3. Finite straight strokes: rdSegment (Algorithm 1, adaptive midpoint method)
# ---------------------------------------------------------------------------
def _smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def dist_to_segment(p, a, b):
    ab = b - a
    t = np.clip(((p - a) @ ab) / (ab @ ab), 0.0, 1.0)
    return np.linalg.norm(p - (a + t[:, None] * ab), axis=1)


def rd_segment(p0, eps, a, b, alpha=0.1, cutoff=20.0, count_steps=False):
    """Reverse drift for a tine of radius eps dragged from a to b.

    Algorithm 1: run the brush BACKWARD (b -> a) and step the paint particle along,
    in coordinates relative to the brush tip. Step size grows with distance from the tip.

    cutoff: localization mask (Sec. 5.4.2). Points farther than cutoff*eps from the
    segment get no drift (smoothly faded to 0 over the last 25%), and we skip their
    math entirely. This is the 'bounding-box culling' idea. Use cutoff=None to disable.
    Default 20, not the paper's 10: with 10, test T4 shows ink drops gaining 2.8% area.
    count_steps: also return how many steps each point took (2 kernel evaluations each).
    """
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    out = np.zeros_like(p0)
    steps = np.zeros(len(p0), int)
    seg_len = np.linalg.norm(a - b)
    if seg_len == 0.0:
        return (out, steps) if count_steps else out

    if cutoff is None:
        idx = np.arange(len(p0))
        weight = np.ones(len(p0))
    else:
        dmax = cutoff * eps
        dist = dist_to_segment(p0, a, b)
        idx = np.nonzero(dist < dmax)[0]           # early rejection: skip far points
        weight = 1.0 - _smoothstep(0.75 * dmax, dmax, dist[idx])
    if idx.size == 0:
        return (out, steps) if count_steps else out

    lhat = (a - b) / seg_len                       # reverse brush direction
    x = np.tile(b, (idx.size, 1))                  # brush tip, per particle
    r = p0[idx] - x                                # particle relative to tip
    remaining = np.full(idx.size, seg_len)
    active = np.arange(idx.size)
    while active.size:
        rn = np.linalg.norm(r[active], axis=1)
        dl = np.minimum(remaining[active], alpha * np.maximum(eps, rn))
        dx = dl[:, None] * lhat[None, :]
        r_mid = r[active] + 0.5 * apply_kernel_body(r[active], dx, eps)   # midpoint
        r[active] += apply_kernel_body(r_mid, dx, eps)
        x[active] += dx
        remaining[active] -= dl
        steps[idx[active]] += 1
        active = active[remaining[active] > 1e-15]
    out[idx] = weight[:, None] * ((x + r) - p0[idx])
    return (out, steps) if count_steps else out


def rd_segment_reference(p0, eps, a, b):
    """Slow, very accurate version of rd_segment (SciPy DOP853 in float64, as the paper does)."""
    from scipy.integrate import solve_ivp
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    seg_len = np.linalg.norm(a - b)
    lhat = (a - b) / seg_len
    out = np.zeros_like(p0)
    for i, p in enumerate(p0):
        def f(s, r):
            return apply_kernel_body(r[None, :], lhat[None, :], eps)[0]
        sol = solve_ivp(f, (0.0, seg_len), p - b, method="DOP853", rtol=1e-12, atol=1e-14)
        out[i] = (a + sol.y[:, -1]) - p
    return out


def rd_polyline(p, eps, points, alpha=0.1, cutoff=20.0, count_steps=False):
    """A freehand stroke = a chain of segments. Undo the LAST segment first.
    Each segment gets its own Algorithm 1 run, so the cost grows with the number of
    segments, even far away where one step could cover several tiny segments."""
    q = p.copy()
    steps = np.zeros(len(p), int)
    for i in range(len(points) - 2, -1, -1):
        d, n = rd_segment(q, eps, points[i], points[i + 1], alpha, cutoff, count_steps=True)
        q += d
        steps += n
    return (q - p, steps) if count_steps else q - p


def rd_stroke(p0, eps, points, alpha=0.1, cutoff=20.0, count_steps=False):
    """Reverse drift for a whole stroke (polyline) in one Algorithm 1 run: the tip moves back
    along the path from its last point to its first, and each step of length
    alpha * max(eps, |r|) may cross segment corners (the paper's curve version of the idea).
    Near the tip the steps are tiny and follow every corner; far away a few steps cover the
    whole stroke. The tip's motion in a step is the straight chord between its old and new
    positions on the path.

    cutoff: points farther than cutoff*eps from the whole stroke get no drift (faded out over
    the last 25% of that distance, by the distance to the nearest segment).
    count_steps: also return how many steps each point took (2 kernel evaluations each)."""
    P = np.asarray(points, float)
    seg_len = np.linalg.norm(P[1:] - P[:-1], axis=1)
    total = seg_len.sum()
    out = np.zeros_like(p0)
    steps = np.zeros(len(p0), int)
    if total == 0.0:
        return (out, steps) if count_steps else out

    # dist_back[k] = path length from point k to the stroke's last point (dist_back[-1] = 0)
    dist_back = np.concatenate([np.cumsum(seg_len[::-1])[::-1], [0.0]])

    def tip_at(s):
        """Tip position after moving back a path length s from the stroke's end."""
        # segment k (from P[k] to P[k+1]) holds s when dist_back[k+1] <= s <= dist_back[k]
        k = np.clip(len(seg_len) - np.searchsorted(dist_back[::-1], s, side="right"), 0, len(seg_len) - 1)
        frac = np.where(seg_len[k] > 0, (s - dist_back[k + 1]) / np.where(seg_len[k] > 0, seg_len[k], 1.0), 0.0)
        return P[k + 1] + frac[:, None] * (P[k] - P[k + 1])

    if cutoff is None:
        idx = np.arange(len(p0))
        weight = np.ones(len(p0))
    else:
        dmax = cutoff * eps
        dist = np.min([dist_to_segment(p0, P[k], P[k + 1]) for k in range(len(seg_len)) if seg_len[k] > 0], axis=0)
        idx = np.nonzero(dist < dmax)[0]
        weight = 1.0 - _smoothstep(0.75 * dmax, dmax, dist[idx])
    if idx.size == 0:
        return (out, steps) if count_steps else out

    s = np.zeros(idx.size)                          # path length the tip has moved back
    x = tip_at(s)                                   # tip position, per particle
    r = p0[idx] - x                                 # particle relative to tip
    remaining = np.full(idx.size, total)
    active = np.arange(idx.size)
    while active.size:
        rn = np.linalg.norm(r[active], axis=1)
        dl = np.minimum(remaining[active], alpha * np.maximum(eps, rn))
        x_new = tip_at(s[active] + dl)
        dx = x_new - x[active]                      # chord of the tip's move (may span corners)
        r_mid = r[active] + 0.5 * apply_kernel_body(r[active], dx, eps)
        r[active] += apply_kernel_body(r_mid, dx, eps)
        x[active] = x_new
        s[active] += dl
        remaining[active] -= dl
        steps[idx[active]] += 1
        active = active[remaining[active] > 1e-15]
    out[idx] = weight[:, None] * ((x + r) - p0[idx])
    return (out, steps) if count_steps else out


# ---------------------------------------------------------------------------
# 4. Events and the backward walk (renderer)
# ---------------------------------------------------------------------------
@dataclass
class Drop:            # ink drop: a disk of new color that pushes old paint outward (App. C)
    center: tuple
    radius: float
    color: tuple

@dataclass
class Comb:            # straight comb pass (infinite tines)
    origin: tuple
    direction: tuple
    spacing: float
    n_tines: int
    eps: float

@dataclass
class Stroke:          # freehand stroke (polyline of finite segments)
    points: list
    eps: float

@dataclass
class Wait:            # time passes; with D > 0 the ink spreads (our extension)
    dt: float


def walk_back(p, events, D, rng, base_color, alpha=0.1, cutoff=20.0, stroke_method="segments"):
    """One sample per point: walk the event list backward and return the color found.
    stroke_method: "segments" = rd_polyline (one run per segment, as the GPU does), or
    "path" = rd_stroke (whole stroke in one run; tried in Step F, see T5 in run_experiments)."""
    p = p.copy()
    color = np.zeros((len(p), 3))
    alive = np.ones(len(p), bool)          # samples that haven't landed inside a drop yet
    for ev in reversed(events):
        idx = np.nonzero(alive)[0]
        if idx.size == 0:
            break
        q = p[idx]
        if isinstance(ev, Wait):
            if D > 0:
                q = q + np.sqrt(2.0 * D * ev.dt) * rng.standard_normal(q.shape)
        elif isinstance(ev, Drop):
            c = np.asarray(ev.center, float)
            rel = q - c
            rn2 = np.sum(rel * rel, axis=1)
            hit = rn2 < ev.radius**2
            color[idx[hit]] = ev.color
            alive[idx[hit]] = False
            keep = ~hit                      # removal map: contract toward the center
            q[keep] = c + rel[keep] * np.sqrt(1.0 - ev.radius**2 / rn2[keep])[:, None]
        elif isinstance(ev, Comb):
            q = q + rd_comb(q, ev.eps, ev.origin, ev.direction, ev.spacing, ev.n_tines)
        elif isinstance(ev, Stroke):
            if stroke_method == "path":
                q = q + rd_stroke(q, ev.eps, ev.points, alpha, cutoff)
            else:
                q = q + rd_polyline(q, ev.eps, ev.points, alpha, cutoff)
        p[idx] = q
    idx = np.nonzero(alive)[0]
    color[idx] = base_color(p[idx])
    return color


R2_A1, R2_A2 = 0.7548776662466927, 0.5698402909980532   # Roberts R2 sequence (Sec. 6.1)


def render(events, width, height, extent=(0.0, 1.0, 0.0, 1.0), spp=16, D=0.0,
           base_color=None, seed=0, snapshots=(), alpha=0.1, cutoff=20.0, stroke_method="segments"):
    """Progressive rendering: each 'frame' adds one jittered sample per pixel and we keep
    the running average. Returns the final image (H,W,3) and any requested snapshots."""
    if base_color is None:
        base_color = lambda q: np.tile([0.96, 0.945, 0.90], (len(q), 1))
    x0, x1, y0, y1 = extent
    rng = np.random.default_rng(seed)
    jj, ii = np.mgrid[0:height, 0:width]
    acc = np.zeros((height * width, 3))
    shots = {}
    for s in range(1, spp + 1):
        ju = (0.5 + s * R2_A1) % 1.0             # same jitter for all pixels this frame
        jv = (0.5 + s * R2_A2) % 1.0
        px = x0 + (ii.ravel() + ju) / width * (x1 - x0)
        py = y0 + (jj.ravel() + jv) / height * (y1 - y0)
        p = np.stack([px, py], axis=1)
        acc += walk_back(p, events, D, rng, base_color, alpha, cutoff, stroke_method)
        if s in snapshots:
            shots[s] = (acc / s).reshape(height, width, 3).copy()
    return (acc / spp).reshape(height, width, 3), shots
