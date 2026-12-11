# MOSAIC slice-1 experiments — pre-registered gates (written 2026-12-10, before any results)

Task: a 3-link arm strikes a box on a table (MuJoCo). Hidden: box mass m, friction mu (and gravity g for OOD sets).
Protocol (same for every model): observe one FACTUAL rollout (tip path + box pose, 3 s), then predict the box's
pose trajectory under a NEW action (counterfactual) in the same scene. Ground truth = MuJoCo.
Box is rendered as 64 surface Gaussians; the error metric is mean per-Gaussian position error (mm) over the
counterfactual rollout, plus final-pose error and rigidity violation.

Model matrix:
- M0 no-context: mechanism-bound pose decoder that never sees the factual rollout (lower bar).
- N1 latent-dynamics: GRU encoder of factual -> latent z; GRU decoder rolls out box pose given new tip path.
- N2 unbound 4DGS: same encoder; deformation field predicts each Gaussian's xy track independently (no rigidity).
- N3 mechanism-bound: same encoder; predicts box SE(2) trajectory, Gaussians follow rigidly.
- N4 token transformer: factual + cf tip path as tokens, transformer predicts box pose tokens.
- P1 analytic physics: hand-written push+slide model, mu*g fitted to factual.
- P2 exact physics: MuJoCo grid system-ID of (mu, m) on factual, then re-simulate (upper bound; same engine as truth).
- H1 hybrid: P1 + learned residual (N3 architecture predicting the correction).

Test splits: ID (g = 9.81), OOD-low-g (g = 4.9), OOD-high-g (g = 14.7). Training only on ID. 3 seeds for learned models.

Gates (pass/fail, decided now):
- G1 binding: N3 (bound) beats N2 (unbound) on per-Gaussian error by >= 20% ID, and N2's rigidity violation > 2 mm.
- G2 context matters: best learned model beats M0 by >= 25% ID (otherwise the task does not test inference of hidden physics).
- G3 mechanism helps counterfactuals: H1 beats the best pure-neural model (N1/N2/N3/N4) by >= 20% ID.
- G4 OOD: on both OOD-g splits H1's error grows <= 2x its ID error, while the best pure-neural model grows > 2x.
- G5 interpretability: a linear probe on N1's latent predicts log(mu) with R^2 at least 0.10 above a probe on the raw
  factual trajectory features; AND patching z from the same scene simulated at a different mu moves N1's
  counterfactual prediction toward MuJoCo's re-simulation at that mu, cutting error vs no patch by >= 30%.
If a gate fails, it is reported as failed; gates are not changed after results.
