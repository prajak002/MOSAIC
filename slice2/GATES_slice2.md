# MOSAIC slice 2: pre-registered gates (v2, 2026-12-10). Rewritten after the user's plan and before any model is trained.

Central question: does a Gaussian world model learn object-level physical structure that transfers to unseen physical conditions,
rather than memorising how Gaussian positions change? Slice 1 is frozen (../RESULTS_slice1.md).

Benchmark (scene2.py, frozen after pilot2.py): a 3-joint arm (IK-planned) strikes an articulated object (A1 + A2 joined by a
damped vertical hinge) that slides and may hit a free box B. Hidden: mu, mA1, mA2, mB, hinge damping dh.
Pilot: changing mu moves final positions by a median of 57 mm, mA1 26 mm, dh 6 mm; A hits B in 61% of scenes.
Task: observe one factual rollout, predict the outcome of a new strike (counterfactual) in the same scene.
Observations: 144 Gaussians (48 per body, given unordered with no body labels) and/or 64x64 RGB frames rendered with gsplat.

Splits: train / val / test_id (mu in [0.15,0.8], masses as sampled, g = 9.81);
held-out physics: test_mu_lo (mu in [0.06,0.15]), test_heavy (mA1, mB in [1.0,2.5]), test_g (g = 4.9);
interventions on test_id: the same scene re-simulated with a new mu, mA1 or dh (for counterfactual-intervention scoring and the Atlas).

One architecture, switchable parts (all learned parts share the same encoder/GRU sizes unless noted):
- E1 position-only: Gaussian xyz tracks -> world model with oracle body binding.
- E2 RGB: rendered frames only (the t0 Gaussians are given) -> same world model.
- E3 3DGS: Gaussian tracks with geometry/appearance attributes (xyz + scale + normal + colour).
- E4 4DGS: per-Gaussian deformation field, no bodies.
- E5 body-conditioned: learned soft assignment of Gaussians to K = 4 slots; each slot moves rigidly in SE(2); no body labels.
- E6 differentiable sys-ID hybrid: amortized net infers (mu, mA1, mA2, mB, dh), MJX gradient refinement on the factual, MuJoCo re-simulates the counterfactual. Scene geometry and joint layout are given; only parameters are inferred.
- E7 full MOSAIC: E5's learned binding and encoder + physics-parameter head; the world model is conditioned on the inferred parameters and on the MuJoCo rollout made with them (the residual-on-correct-engine fix for slice-1 G3).
- E8 controls: E7 with the physics pathway removed, replaced by an equal-width learned latent (parameter-matched within 5%).
Learned models: 3 seeds; CIs by paired bootstrap over test scenes.

Metrics: trajectory error per body (mm), Gaussian position error and Chamfer (mm), collision consistency (predicted vs true A-B contact),
sys-ID error (|log| error per parameter), held-out-split and intervention error; PSNR, SSIM and LPIPS are reported but not used as evidence of physics.

Gates:
- S1 structure discovery: E5's learned assignment recovers the 3 bodies with ARI >= 0.8 on test_id.
- S2 structure helps transfer: E5 beats E4 by >= 15% Gaussian error averaged over the three held-out splits (CI excluding 0).
- S3 visual grounding: E2 or E3 beats E1 by >= 10% trajectory error on test_id (CI excluding 0).
- S4 inference: E6's refined mu beats its amortized mu on |log mu| error by >= 20%; and E6 beats the best of E1-E5 by >= 20% on test_id.
- S5 transfer: E7 beats E8 by >= 20% averaged over the held-out splits (CI excluding 0), and beats the best of E1-E5 there.
- S6 intervention: on the test_id interventions, E7's prediction after changing only its inferred mu (or mA1) moves toward MuJoCo's re-simulation, cutting error vs no change by >= 30%.
- S7 Atlas: in E5/E7, a linear probe on the latent reads log mu with R^2 >= the raw-input probe's + 0.05, and rank-1 steering along that direction cuts intervention error by >= 30%.
Failed gates are reported as failed. These gates will not be changed after results.
