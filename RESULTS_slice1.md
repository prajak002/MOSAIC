# MOSAIC slice 1: results (2026-12-10). Gates pre-registered in GATES.md, unchanged.

Counterfactual box prediction, mean per-Gaussian error (mm), 3 seeds (± std). Raw data: results_remote/.

| model | ID g=9.81 | low g=4.9 | high g=14.7 | rigidity viol. ID |
|---|---|---|---|---|
| static (box never moves) | 31.53 | 42.58 | 29.69 | 0 |
| P1 analytic push+slide | 22.48 | 28.47 | 22.80 | 0 |
| M0 no context | 7.34 ± 0.02 | 15.19 | 6.67 | 0 |
| N1 latent GRU | 4.46 ± 0.04 | 8.41 | 4.51 | 0.86 |
| N2 unbound 4DGS field | 4.20 ± 0.01 | 8.09 | 4.42 | 0.65 |
| N3 mechanism-bound | 4.34 ± 0.01 | 8.14 | 4.45 | 0 |
| N4 token transformer | **4.07 ± 0.02** | 7.83 | 4.05 | 0 |
| H1 analytic + residual | 4.72 ± 0.01 | 8.92 | 4.60 | 0 |
| P2 exact MuJoCo sys-ID (same engine as truth; upper bound) | **1.74** | 3.26 | 1.73 | 0 |

Gates:
- G1 binding: FAIL. N3 is 3% worse than N2; N2 rigidity violation is only 0.65 mm (< 2 mm).
- G2 context: PASS. N4 is 45% better than M0.
- G3 mechanism (H1 vs best neural): FAIL. H1 is 16% worse than N4. The hand-written model is too wrong (22 mm) for a residual to help.
- G4 OOD gravity: FAIL. H1 and N4 grow the same (low g 1.89x vs 1.92x; high g ~1.0x).
- G5 interpretability: FAIL on the probe criterion, PASS on patching.
  - z probe R^2(log mu) = 0.58 vs raw-trajectory probe 0.79: the latent holds less linearly readable friction than the input.
  - Mass: latent R^2 ~ 0.00 vs raw 0.60. The models discard mass because it barely changes the outcome.
  - Full-z patch from the same scene at mu2 cuts error vs MuJoCo's mu2 re-simulation by 42-43% (N1) and 45% (N3); shift-size correlation with truth 0.90.
  - Rank-1 steering along the probe direction cuts only 9% (N1) and 15-23% (N3). Friction is not stored in one linear direction.

Takeaways:
1. The real mechanism, P2 (identify parameters, then re-simulate), is 2.3x better than any learned model in distribution and on OOD gravity. The value is in the solver, not in binding Gaussians to bodies.
2. Rigid binding gives no accuracy gain on a single rigid box. Unbound fields are already nearly rigid, so G1 needs articulated or multi-body scenes before it can show anything.
3. The scene is weak at testing hidden physics: changing mu shifts the true outcome by only 6.3 mm, because the push is nearly quasi-static.

Next options: a scene where mu, m or g matter more (sliding after a throw, multi-body, articulated); a differentiable or gradient sys-ID as the hybrid in place of the crude analytic model; GS rendering with images as input.

## Audit (2026-12-10, after the fact; frozen results unchanged). Paired bootstrap over 1000 test scenes, seed-averaged; raw in results_remote/results_diag_slice1.json
- G1 N3 vs N2: -3.3% [95% CI -5.0, -1.6]. Binding is slightly and reliably worse here.
- G2 N4 vs M0: +44.5% [40.9, 47.9].
- G3 H1 vs N4: -15.9% [-21.6, -10.8].
- P2 (exact sys-ID) vs N4: +57.2% [53.7, 60.6].
- Why G3 failed: H1 loses to N4 in every tercile of P1 quality, and loses most where P1 is worst (corr(H1 err, P1 err) = 0.32 vs 0.06 for N4). P1's fitted deceleration sits at the grid ceiling in 71% of scenes: the analytic base is misspecified (no arm lag, no rotation), so the residual inherits its errors. The mechanism idea itself is not refuted (P2 is far ahead), so the slice-2 hybrid uses the correct engine (MuJoCo/MJX) as its base.
