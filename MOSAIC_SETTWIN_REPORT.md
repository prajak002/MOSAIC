# MOSAIC set-valued physical twin: architecture research report

**Status:**
- Research report, 2026-12-11. No implementation, no GPU use, and no existing document, protocol or gate has been
  modified.
- It evaluates the proposed direction, "MOSAIC: an intervention-aware, set-valued physical twin", against literature
  read at full-text level.
- It refines and partly supersedes §D–§F of `MOSAIC3D_BLUEPRINT.md`. That file is left unchanged for the record.

**Reading depth:**
- 22 papers were read through arXiv HTML by reader agents.
- Typically the first ~40,000 characters were read verbatim and the remainder through an extracted summary.
- Claims that rest on the summary part are marked [S].
- Not read in full: three PDFs that exceeded the fetch limit, and the IDPP paper (not found).

---

## 0. Recommendation

**PROCEED, with a revised and narrower claim.** The core gap survived full-text reading. No paper read builds a set of
twins that are executable, consistent with the observation, and vary in **geometry, mechanism and parameters**, with
**counterfactual response sets calibrated against real performed interventions**.

However:
- each ingredient has a close neighbour;
- one ingredient (generic discrepancy attribution) cannot be delivered as proposed;
- one formula in the proposal (the active objective) is wrong as written (§7).

Three contributions are defensible:

| # | Contribution | Strength |
|---|---|---|
| **K1** | **Geometry→mechanics propagation in a set-valued executable twin.** Geometry hypotheses come from a calibrated reconstruction posterior. Mass, inertia, contact shapes and joint placement are derived *per hypothesis* under consistency constraints. | Strongest; no prior work found |
| **K2** | **Object-level calibrated counterfactual response sets** on real performed interventions: whole-trajectory scores, with the object as the exchangeable unit | Strong; it needs about 20 or more objects with ground-truth outcomes per dataset |
| **K3** | **Response-targeted disambiguation by partitioning the observation space** over structurally different twins, covering extra interactions *and* extra camera views | Moderate. Closest work: PhysCast (linear PDE sensor design), ASID/SPI-Active (parameter Fisher information, offline), FisherRF (expected information gain for appearance only). |
| (K4) | Discrepancy attribution | **Downgraded to a diagnostic.** Geometry, parameter, mechanism, observation and solver shares can be estimated. **Model-form error cannot be attributed before the outcome is seen** (§6). |

**Venue reality (unchanged):**
- SIGGRAPH Asia 2027, or ICCV/CoRL 2027, are realistic.
- SIGGRAPH 2027 (about 7 weeks away) is not.
- The fit with SIGGRAPH depends on the rendered set visualisations; that fit is moderate.

## 1. Precise novelty statement (candidate, to be stress-tested)

> Given real video (optionally with measured force) of a rigid or articulated interaction, we construct a finite set of
> executable simulator twins **jointly** sampled over visual/collision geometry, mechanism and physical parameters. Each
> twin reproduces the observation within a calibrated tolerance, and mass, inertia, contact and joint placement are
> **derived from each geometry hypothesis** rather than estimated independently. For a user-specified intervention, the
> system returns a whole-trajectory response region whose **coverage is calibrated on real performed interventions,
> with the object as the exchangeable unit**. It also selects the next interaction or view that minimises the expected
> ambiguity of *that* response.

**Not claimed:**
- that set-valued prediction, conformal prediction, ensembles or active system identification are new;
- any guarantee beyond marginal coverage over the population of objects;
- deformables, fluids or glass.

## 2. Overlap matrix (full-text reading)

Legend:
- **SV** = set/distribution over twins
- **G→M** = geometry uncertainty propagated into mechanics
- **RealCF** = evaluated on real performed counterfactual or held-out interactions
- **Cal** = coverage/calibration metric
- **Act** = active selection
- **Attr** = error attribution

| Work | Setting | SV | G→M | RealCF | Cal | Act | Attr | Key fact found |
|---|---|---|---|---|---|---|---|---|
| PhysCast, arXiv 2612.13403 (Yu & Wang, 8 Dec 2026) | Linear and nonlinear PDE fields, wind farms, wave tank | states set ℰε | ✘ | ✘ ("certifying… will require dedicated physical experiments") | sim posterior ≈ 90% | ✔ sensor placement along ker O \ ker R, linear | ✘ | Defines response ambiguity; minimax floor ½Δ; linear noiseless criterion ker O ⊆ ker R. **The theory layer is theirs: cite it and build on it.** |
| VideoPhysEdit, 2609.35134 (Fudan, Dec 2026) | Monocular video of rigid scenes → PyBullet → video diffusion | ✘ (point η*; Laplace only on the motion prior) | ✘ | ✘ (synthetic PCVE-RigidBench; real data qualitative only) | ✘ | ✘ | ✘ | States that the same 2D observation fits "different combinations of scene geometry, 3D states, and physical parameters", then picks one. Mass only up to scale per group. |
| PhyCoVE, 2611.29184 (Fudan, Nov 2026) | Benchmark | n/a | n/a | **✔: 25 real performed edits** (20 groups) and 508 simulated | ✘ | ✘ | ✘ | Possible **real counterfactual validation data** (monocular; rigid subset small). Code, HF dataset `ccmoony/PhyCoVE`. |
| ForceTwin, 2609.21751 (ETH and others, Sep 2026) | Hoi! gripper F/T, Aria poses, RGB-D; doors and drawers | ✘ | ✘ | ✔ (closing time, goal completion; inertia ground truth on 4 objects, 29.5% error) | ✘ | ✘ | ✘ | **Explicitly says the decomposition "is not generally unique"**; Coulomb + viscous friction, no Stribeck; no moving base. |
| HapTwin, 2611.41593 (TUM, 30 Nov 2026) | Fingertip force + RGB-D; 4 objects, 9 takes | ✘ | ✘ | partly (unseen contact points; no held-out interactions) | ✘ | ✘ | ✘ | Fixed base; no uncertainty; validated in Newton |
| PhysTwin, 2503.17973 | 3 × RGB-D, deformables, spring-mass | ✘ | ✘ | ✔ (unseen interactions, real video) | ✘ | ✘ | ✘ | Point estimates; uses a TRELLIS shape prior for unseen geometry |
| Prob. physics twin, 2610.19336 | 2 × RGB-D, rigid, placement stability | ✔ samples of m, μ, COM (prior; posterior "not implemented") | margin only | ✘ (simulation; user study) | ✘ | ✘ | ✘ | Closest on per-query probabilities |
| VPTwin, 2609.33104 | Single RGB, Isaac/PhysX | uniform randomisation ranges (agent-chosen, "not physically measured") | dimensions randomised | robot decisions (7 and 5 trials) | ✘ | ✘ | ✘ | — |
| PhysGS-Bayes, 2511.18570 | Images + VLM; NIG per material | ✔ (properties, not dynamics) | mass from Gaussian volume | ✘ | ✘ | ✘ | ✘ | No simulation at all |
| Phys2Real, 2510.11689 | VLM + RMA ensemble; COM only | inverse-variance fusion | mesh → policy | policy success | ✘ | ✘ | ✘ | — |
| FreeArtGS, 2603.22102 | Monocular RGB-D; 2-part articulated | ✘ | n/a (no physics) | n/a | ✘ | ✘ | ✘ | Axis error about 1–2° on synthetic data; **reusable kinematic front end** (code status unknown) |
| GSCollision / NGFF, 2602.00148 | Multi-view; learned force fields | ✘ | ✘ | real data qualitative only | ✘ | ✘ | ✘ | 4.25 TB of synthetic data; ICLR status not verified |
| Real collision videos, 2605.23845 | 4 × RGB-D, about 500 videos | ✘ | ✘ | held-out rollouts, pseudo ground truth | ✘ | ✘ | ✘ | No mass or friction labels; data "will be released" |
| ASID (ICLR 2024); SPI-Active (2505.14266) | Robot system ID | point + Fisher information | ✘ | ✔ robot | ✘ | ✔ **parameter** A-optimal design, offline, one-shot | ✘ | Not response-targeted; no structural hypotheses; no view choice |
| Bayes' Rays; FisherRF; View-CP for 3DGS (2609.10307) | Radiance-field uncertainty | variances only (no geometry samples) | ✘ | ✘ | View-CP: colour coverage | FisherRF: view selection | ✘ | **No method samples geometry**; Bayes' Rays' Laplace deformation field is the natural basis to start from |
| CopulaCPTS; CP-Traj; single-trajectory CP | Trajectory conformal prediction | — | — | — | ✔ | — | — | Calibration unit = whole i.i.d. trajectories; ensemble scores (PCP min-distance) are fine; blocking needs stationarity |

**What remains unclaimed by anyone read:**
- (i) jointly sampled geometry, mechanism and parameter twins with derived mechanics;
- (ii) coverage measured on *real performed* interventions;
- (iii) response-targeted selection over **structural** hypotheses, including views.

**What is not ours:**
- the ambiguity concept and the floor (PhysCast);
- the observation that explanations are non-unique (VideoPhysEdit, ForceTwin);
- Fisher-based exploration (ASID);
- trajectory conformal prediction (CopulaCPTS, CP-Traj).

## 3. Mathematical formulation

**Executable twin:** `T = (G, M, θ, x₀)`.

| Symbol | Meaning |
|---|---|
| G | Visual + collision geometry (Gaussians, plus a watertight surface per part) |
| M | Mechanism: parts, joint graph (types, axes, origins, limits), contact pairs |
| θ | Densities (or a mass scale), friction (Coulomb/Stribeck), damping, restitution |
| x₀ | Initial state |

**Derived mechanics** (this is K1): mass, COM, inertia, collision shapes and joint anchors are *functions*

`m_k, c_k, I_k, C_k = Φ(G, M, ρ_k)`

They are never free parameters. This makes geometry and mechanics consistent **by construction**.

**Observation model:** `y = 𝓡(G, M, x_{0:T}; cams) + ε`, with `x_{t+1} = 𝒮_e(x_t, u_t, b_t; Φ(G,M,θ), θ)`.

- 𝒮_e is engine e.
- Forces u and base motion b are inputs when measured.

**Observation-consistent set:**

`𝒯_ε(V,F) = { T ∈ 𝔽 : ℓ(T; V, F) ≤ ℓ* + ε }`

- 𝔽 is the feasible set: physical bounds, COM inside the hull, the joint axis consistent with part boundaries.
- `ε` is calibrated on **held-out frames and views** of the *observed* sequence, never on outcomes.
- In practice the set is a weighted finite set `{T_k, w_k}` (§5).

**Response:** for an intervention `a′`, `Y_k(a′) = r(𝒮_e(T_k, a′))`: part-pose trajectories over a horizon H.

**Ambiguity:** `A(a′) = max_{k,l: w>0} d(Y_k, Y_l)`, an empirical estimate of PhysCast's Δamb.

**Engine discrepancy:** `E(a′) = max_k d(r(𝒮_{e1}(T_k,a′)), r(𝒮_{e2}(T_k,a′)))`, plus a dt-halving check.

**Determinacy labels** (defensible because each is a measured quantity with a stated threshold):

| Label | Condition |
|---|---|
| *engine-limited* | `E(a′) > max(A(a′), τ)` |
| *determined* | not engine-limited and `A(a′) ≤ τ` |
| *ambiguous* | otherwise |

τ is task-specified, for example 5 mm or 2°.

**Calibrated region** (K2):
- Score: `s = min_k d_traj(Y_real, Y_k) / σ̂(a′)`.
  - `d_traj` = max over time of the pose error (whole trajectory, giving joint coverage over the horizon).
  - σ̂ = a normaliser from the set spread (normalised conformal), so regions adapt per query.
- Region: `C(a′) = ⋃_k Ball(Y_k, q̂·σ̂)`.
- `q̂` is the ⌈(1−β)(n+1)⌉-th smallest score over n **calibration objects**: one randomly chosen intervention per object
  per draw, averaged over draws for efficiency.
- **Guarantee:** marginal coverage ≥ 1−β for a new object drawn exchangeably from the object population. Nothing per
  object.

**Response equivalence:**
- `T_k ~_Q T_l` iff `d(Y_k(a), Y_l(a)) ≤ τ` for all `a ∈ Q`.
- The quotient set (clusters) is what the user sees ("3 distinct explanations"), and what the attribution acts on.

**Bayesian reading (optional):** the counterfactual distribution `p(Y_{a′} | V,F) = ∫ p(Y | T) p(T | V,F) dT` as
proposed.
- The weights `w_k` approximate this posterior.
- Calibration is still done conformally, because the likelihood (photometric) is misspecified. Coverage must not rely
  on it.

## 4. Architecture and module interfaces

| Module | Input → output | Implementation basis | Notes |
|---|---|---|---|
| **A. Visual-geometry posterior** | frames, cams → `{G_j, w_j}` | gsplat reconstruction. Laplace posterior over a low-dimensional per-part deformation field (Bayes' Rays style), **sampled**, keeping draws within the held-out-view loss. Separate **prior-filled** hypotheses for unobserved regions (symmetric completion; a generative shape prior as in PhysTwin/TRELLIS), labelled as prior-driven. | Open question 1 (§12): avoid "arbitrary noise" by sampling only directions the data cannot constrain (Fisher null space) and occluded volume |
| **B. Mechanism hypothesis graph** | tracks, `{G_j}` → `{M_i}` | Part segmentation and joint fitting from tracks (FreeArtGS-style front end); screw fit with BIC over joint types (as ForceTwin); keep all types within ΔBIC ≤ 6. RBO-Dyn v2 calibration for force data. | Hypotheses = discrete structure × continuous axis bootstrap |
| **C. Joint inference** | `{G_j}×{M_i}`, V, F → `{T_k, w_k}` | Derived mechanics Φ. Batched simulation (Newton/MuJoCo Warp). Gradient-free search per structure (CMA-ES restarts) plus local Fisher. Accept/reject against ε. Sequential Monte Carlo over (G, M) with θ refined inside. | Infeasible combinations removed by 𝔽 and by Φ (a single mass can't imply an impossible inertia) |
| **D. Counterfactual response engine** | `{T_k}`, a′ → `{Y_k}` | Batched rollouts on engine e1, plus a subset on e2 and at dt/2 | GPU |
| **E. Calibration and diagnostics** | `{Y_k}`, calibration objects → `C(a′)`, label, attribution | Split conformal by object; §6 attribution | CPU |
| **F. Disambiguation planner** | `{T_k}`, candidate experiments 𝒜 (interactions, views, measurements) → ranked a* | §7 | GPU (rendering of candidate views) |
| **G. Renderer** | `{T_k}`, cams → videos | Gaussians posed by simulated states at real cameras; ghosted members; trajectory tubes; contact and force glyphs | Lighting baked: stated |

**Files:**
- Twin package `.mosaic`: `geometry/` (Gaussians, meshes per j), `mechanism.json` (per i), `twins.parquet` (k: j, i, θ,
  w, ℓ), `calib.json` (q̂, β, n objects, dataset hash), `provenance.json`.

## 5. Inference procedure (no learned training in the core)

1. Reconstruct; build the geometry posterior. Draw J ≈ 8–32 geometry hypotheses.
2. Fit the mechanism; keep I ≈ 1–4 structures.
3. For each (j, i): run a CMA-ES search over θ under batched simulation, using tracks/mocap/forces as the cheap
   likelihood. The top candidates are re-scored with the rendering loss.
4. Accept twins with ℓ ≤ ℓ* + ε. Weight them by `exp(−ℓ)`, tempered so that ε corresponds to the held-out-frame noise
   level.
5. Cluster into response-equivalence classes for the default query set Q.
6. Answer queries by D → E, on request F, then G.

**Optional later:** amortise steps 3–4 with a learned proposal. It is not needed for the claims.

## 6. Identifiability and discrepancy attribution

**Known structural non-identifiabilities** (reported as invariants, not as failures):
- without force: absolute mass and force scale (only ratios);
- ForceTwin's split between friction and mechanism residual;
- VideoPhysEdit's per-group mass scale;
- stiffness against friction build-up (PersistGS);
- density against hidden geometry: this one is the reason K1 exists.

**Local analysis:**
- Fisher rank at each accepted twin;
- profile likelihood for chosen parameters;
- reported per query as "the query depends on unconstrained directions" (Fisher-null-space projection of the response
  Jacobian). This is the nonlinear, local analogue of PhysCast's linear criterion `ker O ⊆ ker R`.

**Attribution** (per query; a variance decomposition over the twin set):

| Source | Measure | Estimable before the outcome? |
|---|---|---|
| Geometry | First-order share of response variance from j (hold i, θ-cluster fixed; nested sampling) | ✔ |
| Mechanism | Share from i | ✔ |
| Parameters | Share from θ within (j, i) | ✔ |
| Observation | `A(a′)` large **and** some candidate experiment in 𝒜 would reduce it (§7) | ✔ |
| Solver | E(a′), dt-halving gap | ✔ |
| Model form (missing physics) | Real outcome outside `C(a′)` beyond the conformal level, *aggregated over objects* | **✘ per query, before the outcome.** Only a population-level coverage deficit per scenario type can indicate it. |

**Change vs the proposal:** "model-form-limited" cannot be a per-query label without the real outcome. Claiming
otherwise would be an unsupported claim.

## 7. Active disambiguation

**A correction to the proposed objective.** The proposal maximises `D(𝒴(a)) − λC(a)`, the disagreement of the
*experiment's own outcomes*. That selects experiments that split twins in *any* direction, including directions
irrelevant to the user's query.

The correct target is the **expected reduction in the query's ambiguity**:

`a* = argmax_{a∈𝒜} [ A_q(𝒯) − Σ_c P(c | a) · A_q(𝒯_c^a) ] − λ C(a)`

- `{𝒯_c^a}` = the partition of the twin set by **predicted observations** of experiment a. Twins are in the same cell
  if their predicted observations differ by less than the observation noise.
  - For a view: rendered images.
  - For a force probe: the predicted trajectory/force.
  - For a scale: the mass.
- `P(c | a)` = the total weight in cell c.

This works for discrete, structural hypotheses and non-Gaussian sets. It needs no Fisher information. It covers
views, interactions and measurements uniformly.

Relation to prior work:
- It is the response-targeted, nonlinear, structural generalisation of PhysCast's sensor design.
- It differs from ASID/SPI-Active (A-optimal design on parameters, offline) and FisherRF (expected information gain for
  appearance).

**Validation without a robot: retrospective selection.**
- Candidates are restricted to interactions **that were actually recorded** for the same object:
  - Hoi!: 4 embodiments per object;
  - RBO: other sequences;
  - Physics 101: other scenarios and angles;
  - own capture: a pre-recorded probe library.
- Observe the selected recording, update the set, and measure the reduction in target-query ambiguity and the
  **realised** error against random and fixed-order selection.
- This is honest and falsifiable. On-line selection with a live capture is a demo only.

## 8. Datasets and capture

**Calibration-unit constraint (from the conformal-prediction reading):**
- The exchangeable unit is the **object**.
- A 90% guarantee needs n ≥ 9 calibration objects formally, and about **20 or more** for a useful width, plus separate
  test objects.

| Dataset | Objects | Real interventions with outcome | Parameter ground truth | Role |
|---|---|---|---|---|
| **Physics 101** (BMVC 2016; 101 objects; tar 4.5 GB on phys101.csail.mit.edu; **licence not stated**) | 101 | Same object across scenarios and ramp angles | Mass and volume: our 2026-12-10 audit found per-object tables (101 entries; 1 missing). The reader agent could not open the PDF. | **Primary rigid K2 dataset** (enough objects). Licence must be clarified before redistributing derived data. |
| **Hoi!** (CVPR 2026; CC BY 4.0; 381 articulated parts; 3,048 sequences; F/T only with the Hoi! gripper; download index failed to load, Bonn DOI pages returned 404/410) | 381 | Cross-embodiment on the same part | None for objects (ForceTwin has inertia ground truth for 4 objects, not released) | **Primary articulated K2/K3 dataset**, *if the download works* (Stage 0b check) |
| **RBO** (on laptop; CC BY 4.0) | 14 | 4–7 force sequences per object | None | Too few objects for K2. K1/K3 case studies, plus RBO-Dyn v2. |
| **PhyCoVE real** (25 performed edits, 20 groups) | about 20 | **Yes: real counterfactual pairs** | Partial (edit known) | Independent external **test** of K2. Monocular; check the licence. |
| IDPP | — | — | μ measured (from our earlier audit) | **Paper identity not re-verified today.** Use only after verification. |
| **Own capture** | ≥ 20 rigid + ≥ 6 articulated | Pre-planned probe library | Kitchen-scale mass; incline friction; known hidden weights | Demo quality and the K1 "hidden mass/geometry" test. **Biggest effort; you would need to do it.** |
| Synthetic (Newton + Blender) | unlimited | exact | exact | Correctness of sets, labels and attribution. Never used as real validation. |

## 9. Experimental protocol (pre-registered per stage)

**Systems compared** (the six requested, plus baselines):

| ID | System | Tests |
|---|---|---|
| S1 | Single best-fit twin | — |
| S2 | Uncalibrated ensemble (parameter-only, fixed G and M) | — |
| S3 | Geometry samples used **only for rendering** (no Φ propagation) | — |
| S4 | Joint G-M-θ set (K1) | K1: S4 vs S3 |
| S5 | S4 + object-level conformal (K2) | K2: S5 vs S2 + conformal and S1 + conformal |
| S6 | S5 + active disambiguation (K3) | K3: S6 vs random and fixed selection |

External baselines, where code exists:
- VideoPhysEdit point inversion (rigid);
- ForceTwin/HapTwin-style non-negative least squares point twins (articulated);
- VPTwin-style range randomisation;
- deep ensemble of a learned dynamics model.

**Metrics, fixed before evaluation:**
- coverage at 80/90/95%;
- region size (mean tube radius and volume);
- trajectory error of the set median;
- intervention response error;
- for K3: active cost (number of extra recordings) and ambiguity reduction per experiment;
- runtime and memory.

**Splits:**
- Objects are split into calibration/test (e.g. 50/50, seeded).
- Within test objects, observed vs intervention recordings are fixed before running.
- The test set is single-use; sealed loader.

**Falsification criteria:**

| Claim | Falsified if |
|---|---|
| K1 | Coverage of S4 at matched width (or width at matched coverage) is not better than S3 on queries sensitive to inertia or contact (paired by object, bootstrap CI). **Also** on the own-capture hidden-weight set, S4's set fails to contain the true behaviour more often than S3's. |
| K2 | Real coverage of S5 is below 1−β−0.05 with the CI excluding 1−β, on Physics 101 test objects; or the regions are not narrower than S2 + conformal at equal coverage |
| K3 | Retrospective selection gives no greater reduction in target-query ambiguity than random selection (paired, CI), or the realised error does not decrease |
| Labels | On synthetic data, *determined* queries exceed τ more than 10% of the time, or *engine-limited* fires on fewer than 80% of injected solver-discrepancy cases |

**Shift tests:**
- long horizon (1 s → 3 s);
- changed conditions (ramp angle; gravity in synthetic data);
- held-out object categories.

These are reported as is. **No guarantee is claimed under shift.**

## 10. Computational feasibility

| Item | Estimate |
|---|---|
| Twin set per object | J (16) × I (2) × CMA-ES (about 30 generations × 64) ≈ 6×10⁴ rollouts of 1–2 s at 1 ms, i.e. about 10⁸ steps → minutes on one RTX 5090 with batched Newton (to be measured in Stage 1) |
| Geometry posterior | 1 reconstruction + Laplace + J samples ≈ 20–40 min per object |
| Active views | Rendering J·I·k twins at about 10 candidate views: seconds |
| Programme | 400–800 GPU-hours, as in the blueprint |

Stage 1 is synthetic and runs on CPU plus about 30–60 GPU-hours.

## 11. Visual demonstrations

1. **Drawer, "pull faster?"**
   - Three response-equivalence classes (for example: short drawer with low friction / deep drawer with high friction /
     Stribeck latch).
   - Their tubes, and the calibrated region.
   - Attribution: "62% geometry (drawer depth unseen)".
   - Suggested experiment: "pull fully open once", or "view from the side". Then the set collapses.
2. **Hidden weight**: two identical-looking boxes (own capture). K1 in one picture.
3. **Ramp angle**: Physics 101 or own capture. The real 20° outcome sits inside the calibrated tube; the point twin
   misses.
4. **Engine-limited**: a contact-rich stack where the two engines disagree. The label fires; we do not pretend.
5. **Failure gallery**: coverage misses, with attribution and the real frames.

## 12. Open research questions (answers proposed; each needs a Stage 1 test)

| # | Question | Proposed answer |
|---|---|---|
| 1 | Plausible geometries vs noise | Sample only Fisher-null and occluded directions of a Laplace deformation posterior; filter by held-out views; label prior-filled regions |
| 2 | Geometry→collision/physics | Φ: per-part mesh → mass properties and convex decomposition; joint anchors snapped to part boundaries |
| 3 | Inconsistent combinations | Derived mechanics plus the feasible set 𝔽 (COM in hull, axis on boundary, density ranges by material class) |
| 4 | Response equivalence | `~_Q` with threshold τ over query set Q (§3) |
| 5 | Trajectory regions | Whole-trajectory max-score with the object as unit (§3). Copula methods need more data than available. |
| 6 | Correlated steps, objects, shift | Max over time handles the steps. Objects are the unit. Shift is reported, not guaranteed. |
| 7 | Separating error sources | §6. Model form only at the population level. |
| 8 | Response-reducing experiment | §7 partition objective |
| 9 | Determined / ambiguous / engine-limited | §3 labels, with thresholds stated a priori |

## 13. Failure conditions and what we do

| Condition | Action |
|---|---|
| Stage 0b finds a paper with real-world calibrated counterfactual sets for reconstructed rigid/articulated twins | Abandon K2 as a claim. Pivot to K1 + K3 only, or stop. |
| Hoi! not downloadable, **and** own capture not feasible | Articulated K2 is impossible (RBO has 14 objects): restrict K2 to rigid (Physics 101) |
| K1 null (geometry propagation does not matter on real data) | Report it. The paper becomes K2 + K3, which is weaker. Reconsider the venue. |
| K2 undercoverage | Negative result. Analyse it by attribution. Do not retune on test data. |
| The sets are always huge | Show the K3 collapse; otherwise report that real video under-determines these counterfactuals (a valid scientific finding) |

## 14. Staged plan (nothing starts without your approval)

| Stage | Content | Gate |
|---|---|---|
| 0b (reading, no compute) | Read the remaining full texts: PhysCast's Methods/Supplement, VideoPhysEdit Appendix D, ForceTwin tail, NGFF tables. Verify downloads and licences (Hoi! index, Physics 101 licence, PhyCoVE HF, IDPP identity). | Novelty statement §1 survives; ≥ 1 articulated and ≥ 1 rigid dataset with ≥ 20 objects confirmed |
| — | Independent RBO-Dyn v2 review (separate prerequisite) | Your approval |
| 1 (synthetic) | Modules A–F on Newton + Blender ground truth | Label and coverage gates (§9) on synthetic data |
| 2 | Physics 101 K2 + K1 | §9 K1, K2 |
| 3 | Hoi!/own capture: articulated K2 + K3 | §9 K2, K3 |
| 4 | Demos, renderer, paper | — |

---

### Sources

All were read through arXiv HTML unless noted.
- **PhysCast:** https://arxiv.org/html/2612.13403
- **VideoPhysEdit:** https://arxiv.org/html/2609.35134
- **PhyCoVE:** https://arxiv.org/html/2611.29184
- **ForceTwin:** https://arxiv.org/html/2609.21751
- **HapTwin:** https://arxiv.org/html/2611.41593v1
- **PhysTwin:** https://arxiv.org/html/2503.17973
- **NGFF / GSCollision:** https://arxiv.org/html/2602.00148
- **Real collision videos:** https://arxiv.org/html/2605.23845
- **FreeArtGS:** https://arxiv.org/html/2603.22102v1
- **VPTwin:** https://arxiv.org/html/2609.33104v1
- **Probabilistic physics twin:** https://arxiv.org/html/2610.19336
- **PhysGS-Bayes:** https://arxiv.org/html/2511.18570v1
- **Phys2Real:** https://arxiv.org/html/2510.11689v2
- **ASID:** https://arxiv.org/html/2404.12308v2
- **SPI-Active:** https://arxiv.org/html/2505.14266v1
- **Bayes' Rays:** https://arxiv.org/html/2309.03185v1
- **FisherRF:** https://arxiv.org/html/2311.17874v2
- **View-CP for 3DGS:** https://arxiv.org/html/2609.10307
- **CopulaCPTS:** https://arxiv.org/html/2212.03281v4
- **CP-Traj:** https://arxiv.org/html/2508.13362v1
- **Single-trajectory CP:** https://arxiv.org/html/2406.01570
- **Hoi!:** https://arxiv.org/html/2512.04884v2 and https://timengelbracht.de/Hoi-Dataset-Website/
- **Physics 101:** https://phys101.csail.mit.edu/ and https://bmva-archive.org.uk/bmvc/2016/papers/paper039/index.html
