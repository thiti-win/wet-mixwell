# Wet Mixwell: CPU reference (Python)

The slow-but-trusted version of the project. The Vulkan version must reproduce these
pictures and numbers.

## Run

```
pip install numpy scipy matplotlib
python run_experiments.py          # full run, about 10 minutes
python run_experiments.py quick    # lower resolution, about 3 minutes
```

Figures are written to `figures/`.

## Files

- `mixwell_ref.py`: the algorithm. Drift series (paper App. B), comb tines (rdLine),
  finite strokes (rdSegment, Algorithm 1; `rd_stroke` is a tried variant that runs
  Algorithm 1 along a whole stroke, see T5), ink drops (App. C), our diffusion
  (Gaussian steps during `Wait` events), and the progressive renderer.
- `run_experiments.py`: five tests and three demo figures.

## Results (full run)

| Test | Result | Target |
| --- | --- | --- |
| T1 drift series vs exact elliptic formula | max relative error 6e-4 | match |
| T2 rdSegment vs SciPy DOP853 (alpha = 0.1) | mean error 1.5e-4 of tine radius, convergence order 2.01 | <= 1e-3 |
| T3 ink edge vs exact erfc, 1024 spp | 0.65% relative L2, slope -0.51 | <= 2%, slope -0.5 |
| T4 drop area after 20 strokes | no cutoff -0.02%, cutoff 20 eps +0.05%, cutoff 10 eps +2.77% | <= 0.5% |
| T5 249-segment stroke: one run per segment vs whole stroke (alpha = 0.1) | no cutoff: 260 vs 66 steps per point, error 8.3e-5 vs 1.5e-4 eps; cutoff 20 eps: 57 vs 62 steps per pixel | fewer steps, error <= 1e-3 |
| F3 spreading vs plain blur (RMSE) | interleaved 0.0455, spread-only-at-end 0.0126, noise floor 0.0121 | interleaved > noise |

Findings worth reporting:

- **Cutoff tradeoff:** skipping far-away strokes (the 10 eps cutoff Mixwell uses) is
  2.6x faster on CPU but drops gain 2.8% area; 20 eps keeps area within 0.05% and is
  still 1.4x faster than no cutoff.
- **Stepping along a whole stroke** saves steps only without a cutoff: with the 20 eps
  cutoff, far segments are skipped anyway, so the GPU keeps one run per segment.
- **Physics vs blur:** spreading *between* stirs keeps the comb structure and differs
  clearly from a blur. Spreading only *after the last stir* equals a blur (within noise),
  as the math predicts.
