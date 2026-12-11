# MOSAIC methodology revision v2 (for independent review)

**Status:**
- 2026-12-11. A targeted revision of `MOSAIC_SETTWIN_REPORT.md`, which is **not modified**.
- No implementation, no locking of protocols, no GPU use.

**Scope:** the three headline contributions are unchanged.
- **K1:** geometry→mechanics propagation.
- **K2:** object-level calibrated response sets.
- **K3:** response-targeted disambiguation.
- K4 (attribution) is a diagnostic only.

**References:**
- Statistics references marked ◇ are cited from my own knowledge and were **not read today**. They must be checked in
  Stage 0b before they are cited in a paper.
- Papers read today are cited by arXiv ID.

**Notation:**

| Symbol | Meaning |
|---|---|
| O | An object |
| ξ | An intervention descriptor |
| y | The observed interaction |
| Y | The real outcome trajectory of the intervention |
| 𝒯 = {T_k, w_k} | The represented twin set |
| Ŷ_k(ξ) | Twin k's simulated outcome |
| ℋ | The hypothesis class (geometry, interior, mechanism and parameter families the system can represent) |

---

## 1. Conformal calibration (K2)

### 1.1 What the guarantee covers

Before any calibration, three things are fixed in a **target population document**:
- **Object population** `P_O`: e.g. "Physics 101 objects of the material classes {wood, plastic, metal, foam, rubber},
  ramp scenario".
- **Intervention family** `Ξ`: a declared set with a descriptor space, e.g. `ξ = (Δramp angle ∈ {+10°, −10°})`, or for
  drawers `ξ = (pull-speed class ∈ {slow, medium, fast}, contact region ∈ {handle})`.
- **Intervention distribution** `P_Ξ|O`: how a query is drawn for an object, e.g. uniformly over the recorded
  interventions of that object that belong to Ξ.

**Guarantee (and only this one):** for a new object `O ~ P_O` and a query `ξ ~ P_Ξ|O`,

`P( Y(O, ξ) ∈ C(O, ξ) ) ≥ 1 − β`

- The probability is over the draw of calibration objects, the test object and the query.
- It is **marginal over the declared object-and-intervention population**.
- It says nothing about a specific object, a specific ξ, or any ξ outside Ξ.

### 1.2 Exchangeable unit and the averaging problem

The unit is the object. Interventions within an object are correlated, so treating them as exchangeable would be
invalid.

**Primary method (exact finite-sample guarantee):**
- Each calibration object contributes **exactly one** score.
- That score uses one intervention, drawn **once** from `P_Ξ|O` with a seed fixed in the population document before
  any outcome is loaded.
- No repeated draws and no averaged quantiles. The previous report's "averaged over draws" is **withdrawn**, because
  the standard split-conformal guarantee does not hold for an averaged quantile.

**Secondary method (more data-efficient, weaker or different guarantee), reported separately:**
- Hierarchical conformal methods for two-layer data. Dunn, Wasserman & Ramdas, "Distribution-free prediction sets for
  two-layer hierarchical models" ◇.
- They describe pooled-CDF and subsampling variants. As I recall, the repeated-subsampling variant guarantees about
  1 − 2β rather than 1 − β (to be verified).
- If used, the weaker bound is the one stated.

### 1.3 Score and region

- Trajectory distance: `d(Y, Ŷ) = max_t ‖pose(Y_t) − pose(Ŷ_t)‖_W`.
  - `W` is a fixed per-unit weighting (mm and degrees, set in the population document). The max over t gives joint
    coverage over the horizon.
- Normaliser: `σ(O, ξ) = max(σ_min, median_k d(Ŷ_k, Ŷ_med))`. It is computed from the twin set only (no outcome).
- Score: `s(O, ξ) = min_k d(Y, Ŷ_k) / σ(O, ξ)`.
- Region: `C = ⋃_k { Y : d(Y, Ŷ_k) ≤ q̂ · σ }`, where `q̂` = the ⌈(1−β)(n_cal+1)⌉-th smallest calibration score.

### 1.4 Query matching

- Each query is mapped to a descriptor ξ by a deterministic rule written before calibration (e.g. speed class from the
  commanded or annotated speed).
- If ξ ∉ Ξ, or ξ lies outside the range of calibration descriptors, the system returns the twin set with the label
  **"uncalibrated: outside the calibrated intervention family"** and no coverage claim.
- Example: a "much faster pull" outside the calibrated speed classes gets this label.

**Optional stratified (Mondrian) calibration by ξ-bin:**
- Allowed only if each bin has ≥ 20 calibration objects.
- Gives `P(Y ∈ C | ξ-bin) ≥ 1 − β`.

### 1.5 Leakage prevention

- The split is by **object ID**, plus **source group** (the same physical item, variants, or PhyCoVE source group),
  into three sets: **dev / cal / test**.
- Every recording of an object, observed or intervention, goes to the same split.
- Dev objects only are used for:
  - all choices of ε (the acceptance tolerance), σ_min, W, sampler settings, J/I/K counts, descriptor rules and bin
    edges.
- Cal objects are used only to compute scores.
- Test objects are sealed (one-shot loader, as in RBO-Dyn v2).

### 1.6 Algorithm

1. Write the population document; record its hash.
2. Split objects by group into dev/cal/test with a fixed seed.
3. Tune everything on dev.
4. Freeze.
5. For each cal object:
   - build 𝒯 from its observed recording;
   - draw ξ (fixed seed);
   - simulate `Ŷ_k(ξ)`;
   - load the real Y;
   - compute s.
6. Compute q̂.
7. Unseal test; for each test object, run step 5 with q̂ and record whether Y ∈ C and the region size.

### 1.7 Assumptions

- Exchangeability of (object, drawn query) between cal and test, which follows from the random split of a fixed
  population.
- The intervention family on test is the same as on cal.
- **No guarantee under covariate shift.** Weighted conformal prediction (Tibshirani et al. 2019 ◇) would need a known
  likelihood ratio; it is not used.

### 1.8 Baselines

All baselines receive the same conformal step, so that only the base set differs:
- S1 + conformal: residual of the point twin.
- S2 + conformal: parameter-only ensemble.
- S4 uncalibrated (q̂ = 1).
- Bayesian posterior-predictive credible region without conformal.

### 1.9 Falsification

- Test coverage below 1 − β − 0.05 with the exact binomial (Clopper–Pearson) 95% CI excluding 1 − β, **or**
- S4 + conformal not narrower than S2 + conformal at equal coverage (paired by object, bootstrap CI).

**Reported, not claimed:**
- coverage per ξ-bin;
- the out-of-family label rate on deliberately out-of-family queries.

### 1.10 Cost

- n_cal twin-set constructions plus one rollout set per object. Calibration arithmetic is negligible.
- Minimum sizes: n_cal ≥ 9 for β = 0.1 to be possible at all. Planned: ≥ 40 cal and ≥ 40 test objects (Physics 101).
  With n_test = 40, the CI on coverage is about ±10 points. Stated.

---

## 2. Geometry → mechanics (K1)

### 2.1 Formulation

For part k with geometry `G_k` and interior hypothesis `h`:

| Quantity | Formula |
|---|---|
| Mass | `m = ∫_{Ω_k(G,h)} ρ(x) dV` |
| Centre of mass | `c = (1/m) ∫ ρ(x) x dV` |
| Inertia | `I = ∫ ρ(x) (‖x−c‖² I₃ − (x−c)(x−c)ᵀ) dV` |

**Interior hypotheses `h`** (this is where geometry alone is insufficient):
- **solid**;
- **shell** of thickness `t ∈ [t_min, t_max]` (boxes and drawers are hollow);
- **shell + lump**: a point or ellipsoid mass `m_ℓ` at `p_ℓ ∈ interior`.

Density field: `ρ(x) = ρ_k` (one per material region), plus the lump term in the shell+lump hypothesis.

**Priors (declared in advance):**
- `ρ_k ~ LogUniform(ρ_min(class), ρ_max(class))`. The class ranges come from engineering tables, fixed in a prior
  document. Unknown class → a wide range.
- `t`, `m_ℓ`, `p_ℓ` uniform over feasible ranges.

### 2.2 Status taxonomy (reported per quantity, per object)

| Status | Definition | Examples |
|---|---|---|
| **Geometry-derived** | Depends only on G (and the declared interior hypothesis) | Volume of Ω; collision shapes; hull; joint-anchor feasibility; COM *under the uniform-density hypothesis*; `I/m` under uniform density |
| **Density-dependent** | Depends on ρ or on the lump | m, absolute I, COM under non-uniform hypotheses |
| **Measured** | Independently measured, used as conditioning | Scale mass (own capture, Physics 101 tables); measured force |
| **Identified** | Constrained by dynamics plus measured force, with bounded profile likelihood | `I_eff`, `m·r_c`, μ (with force); ratios (without force) |
| **Unidentifiable** | In the Fisher null space or with an unbounded profile | Absolute mass without force or scale; lump position for rotationally symmetric pushes |

**K1 claim, restated precisely:**
- MOSAIC guarantees **geometric and kinematic consistency** of each twin (mechanics are computed, not free).
- It propagates **density and interior uncertainty** through the declared hypothesis class.
- It claims **physical correctness** only for quantities whose status is *measured* or *identified*.

### 2.3 Algorithm

1. For each geometry sample `G_j` and interior hypothesis `h`, triangulate a watertight mesh per part.
2. Compute volume integrals in closed form (divergence theorem over the triangles) for the uniform density; add the
   lump analytically.
3. Sample ρ (and t, m_ℓ, p_ℓ). Condition on measured mass where available (rejection, or exact reparameterisation
   ρ = m_meas / V_eff).
4. Pass the mass properties to the simulator. Collision shapes come from a convex decomposition of `G_j`.
5. Acceptance against the observation (§6) then filters the combinations.

### 2.4 Assumptions

- Rigid parts.
- Density piecewise constant, plus at most one lump per part.
- The interior hypothesis class is declared. Anything outside it, such as fluid inside or moving internal parts, is
  model-form error, which K2 calibration can expose only at population level.

### 2.5 Baselines

- Point mesh at a single nominal density (S1-style).
- A VLM or material-prior density (PhysGS-like).
- Geometry samples used for rendering only, with mechanics from the mean mesh (**S3**: the key ablation).
- The solid-only hypothesis (no shell or lump).

### 2.6 Falsification

Own capture with **independently measured** ground truth for ≥ 20 objects:
- mass: scale;
- COM: knife-edge or two-point suspension;
- moment of inertia about one axis: trifilar pendulum.

The capture includes ≥ 6 hidden-lump pairs (Experiment B) and ≥ 4 hidden-depth drawers (Experiment A).

**K1 fails if:**
- (a) the S4 credible intervals for (m, c, I) cover the measured values no better than S3's, **or**
- (b) on held-out pushes, S4's calibrated regions are not narrower at equal coverage, or not better covered at equal
  width, than S3's, on inertia- or contact-sensitive queries (paired CI), **or**
- (c) for the hidden-lump pairs, S4 does not keep both lump hypotheses when the observation cannot distinguish them, or
  does not separate them when it can (checked against a synthetic replica).

### 2.7 Cost

- Mass properties: milliseconds per mesh.
- The interior hypotheses multiply the twin count by about 3 (solid / shell / shell + lump), before acceptance prunes
  them.

---

## 3. Determinacy labels

### 3.1 Formulation

- `A_𝒯(ξ) = max_{k,l ∈ 𝒯} d(Ŷ_k, Ŷ_l)`: ambiguity *within the represented set*.
- The true ambiguity within the hypothesis class is `Δ_ℋ(ξ) = sup_{T,T' ∈ ℰ_ε ∩ ℋ} d(Ŷ_T, Ŷ_T')` (PhysCast's Δamb,
  restricted to ℋ).

**The key asymmetry:** if every member of 𝒯 is accepted (it lies in ℰ_ε ∩ ℋ), then

`A_𝒯 ≤ Δ_ℋ`

- So *ambiguous within the represented set* is a **sound** statement about ℋ: the ambiguity is at least that large.
- *Determined within the represented set* is **not sound**: a missed hypothesis can break it.
- Neither says anything about physics outside ℋ.

**Labels (renamed):**

| Label | Condition |
|---|---|
| **Ambiguous (lower bound)** | `A_𝒯 > τ` |
| **Determined within the represented set** | `A_𝒯 ≤ τ` **and** the adversarial probe (§6.3) fails to find a twin with `d > τ` |
| **Determined within the set (unprobed)** | `A_𝒯 ≤ τ`, probe not run or inconclusive |
| **Solver-sensitive** | §3.2 |
| **Uncalibrated** | ξ ∉ Ξ (§1.4) |

"Physically determined" is never claimed.

### 3.2 Numerical convergence and solver sensitivity

For representative twins (one per response-equivalence cluster), compute:

| Quantity | Definition |
|---|---|
| Time-step refinement | `δ_dt = d(Ŷ_h, Ŷ_{h/2})` and `δ_dt' = d(Ŷ_{h/2}, Ŷ_{h/4})`. Converged if `δ_dt' ≤ τ_num` and `δ_dt' ≤ 0.5·δ_dt` (contraction). |
| Solver-iteration / tolerance refinement | `δ_it` (iterations × 4, tolerance ÷ 10) |
| Integrator swap | `δ_int` (implicit ↔ RK4 where supported) |
| Cross-engine difference | `δ_eng` (MuJoCo CPU vs Newton): contact-model differences, **not an error measure** |
| Event sensitivity | Change in contact-event times (stick/slip, impact) under the refinements |

**Solver-sensitive** if `max(δ_dt', δ_it, δ_int, δ_eng) > κ · max(A_𝒯, τ)`, with κ = 0.5 (dev-tuned). Every component
is reported. The text says "the prediction depends on solver choices by X", never "the engine is wrong".

### 3.3 Assumptions

- Representatives per cluster stand in for their cluster's numerical behaviour. This is checked on dev by also running
  random non-representative members.

### 3.4 Baselines

- Labels from a raw parameter ensemble (S2).
- Ensemble variance thresholds with no probe.

### 3.5 Falsification

**(a) Synthetic with analytic solutions:**
- a block on an incline (Coulomb), a pendulum with viscous damping, and an elastic impact.
- The solver-sensitive label must fire on ≥ 80% of cases where an injected time-step or contact setting changes the
  outcome by more than τ.
- It must fire on ≤ 10% of converged cases.

**(b) Missing-hypothesis test:**
- Remove the true hypothesis region from the sampler (e.g. forbid shell interiors).
- Measure how often "determined within the represented set" is then wrong.
- Report this miss rate, with and without the adversarial probe.

### 3.6 Cost

- About 4–6× rollouts per labelled query, but only for cluster representatives (typically 3–10): seconds to minutes per
  query on one GPU.

---

## 4. Attribution (K4, diagnostic)

### 4.1 Why a plain variance decomposition is invalid here

G, M and θ are **dependent** under the posterior: density compensates volume, and friction compensates joint
placement. Consequences:
- Sobol first-order indices for dependent inputs do not sum to 1 (Kucherenko et al. ◇).
- Shapley effects (Owen 2014; Song, Nelson & Staum 2016 ◇) do sum to `Var(Y)`, but they split shared variance by
  averaging over orderings. That is an accounting convention, not a causal statement.
- A "62% geometry" figure is therefore **not shown** in the paper or demo unless §4.4 validates it.

### 4.2 Candidates, all computed on the weighted finite set

| Measure | Definition | Property |
|---|---|---|
| Ordered decomposition (law of total variance) | `Var(Y) = Var(E[Y|G]) + E[Var(E[Y|G,M]|G)] + E[Var(Y|G,M)]` | Exact and sums to the total, but **order-dependent**. Report all 6 orders; if the leading factor changes with order, attribution is "inconclusive". |
| Conditional (first-order) index | `S_X = Var(E[Y|X]) / Var(Y)` | Includes effects transmitted through correlated factors |
| Shapley effect | `Sh_X = Σ_{U⊆F\X} w_U [c(U∪X) − c(U)]`, with `c(U) = Var(E[Y|X_U])` | Sums to the total; averaging convention |
| **Value of knowing X (recommended)** | `R_X = 1 − E_X[A(𝒯 | X)] / A(𝒯)`: the expected fraction of *ambiguity* removed if X were revealed | Actionable; links to K3. Not additive and not a causal share. |

Here `A(𝒯 | X)` is the ambiguity of the subset of twins that agree on X: same `G_j`, same `M_i`, or a θ within the same
cluster.

### 4.3 Algorithm

- G and M are discrete indices, so conditioning on them is exact grouping.
- θ is conditioned through k-means clusters, with the cluster count chosen on dev.
- Three factors give 2³ = 8 subsets, so exact Shapley over factors is cheap.

### 4.4 What is shown

The **value-of-knowing ranking** is shown only if it is stable under all three of:
- bootstrap over twins;
- the 6 orders;
- θ-cluster counts ∈ {4, 8, 16}.

Otherwise the display is "no dominant source". **No percentages are shown.**

### 4.5 Validation and falsification (synthetic, then own capture)

- Actually reveal the factor: rebuild 𝒯 with the true G, or the true M, or a measured mass, and measure the realised
  reduction in ambiguity.
- Compare it with the predicted `R_X`.
- Attribution fails if Kendall τ between predicted and realised rankings has a 95% CI including 0 across scenes.

### 4.6 Cost

- Negligible beyond the twin set itself: grouping and k-means.
- Validation needs one extra twin-set construction per revealed factor.

---

## 5. Active disambiguation: information-isolated retrospective protocol (K3)

### 5.1 Formulation

As in the report §7:

`a* = argmax_a [ A_q(𝒯) − Σ_c P(c|a) A_q(𝒯_c^a) ] − λ C(a)`

- `𝒯_c^a` partitions 𝒯 by **predicted observation** of candidate a, at the observation-noise resolution.
- The query q is fixed for the episode.

### 5.2 What a candidate may reveal before selection: ex-ante descriptors only

A candidate's description must not contain anything produced by the object's response. This is a subtle leak: in
human-driven recordings, the **measured force** depends on the object's response. Before selection, the planner may see
only:

| Candidate type | Visible before selection |
|---|---|
| Interaction | Embodiment type; action class (push/pull/release); contact region annotated on the **first frame before motion**; speed class, if it was annotated from instructions and not from the outcome |
| View | Camera intrinsics and extrinsics; **no frames** |
| Measurement | Its type (e.g. "scale mass"); **no value** |

The planner simulates **nominal** versions of each candidate across the twins.

### 5.3 Protocol per test object (sealed)

1. The broker holds all recordings. The planner process can read only what the broker serves; the broker logs every
   serve.
2. Serve the initial evidence `E_0`: the observed recording and the allowed calibration data.
3. Pick the target query q (a recorded intervention, *never* in the candidate pool). Its outcome is held until final
   scoring.
4. Pool `𝒜 = {ex-ante descriptors}` for the remaining recordings, views and measurements of this object.
5. For steps s = 1…S:
   - the planner commits `(a*_s, hash(state))` to the log;
   - the broker reveals **only** `a*_s`'s recording;
   - 𝒯 is rebuilt or updated with the new evidence;
   - record `A_q`, region size and the current set median.
6. Unseal q's outcome; compute realised error and coverage at each step.
7. Run the baselines on the same pool, with the same broker.
8. **Audit:** reconstruct each decision from the log, and verify that no file under q or under unchosen candidates was
   served. A violation invalidates the run.

### 5.4 Assumptions

- The nominal simulation of a candidate approximates the real executed action.
- Sensitivity: repeat with nominal actions perturbed by ±20% in speed and ±2 cm in contact location; report whether
  the selections change.

### 5.5 Baselines

- Random.
- Fixed order (e.g. dataset order).
- **Parameter A-optimal** (ASID-style trace of the inverse Fisher information over θ).
- **Raw disagreement** `D(𝒴(a))`: the original proposal, kept as an ablation to show the correction matters.
- For views: a FisherRF-style appearance expected-information-gain criterion.

### 5.6 Falsification

- After S = 1 and S = 2 steps, the mean reduction in `A_q` for ours minus random has a paired 95% CI (over test
  objects) including 0, **or**
- the realised error of the set median does not decrease relative to random, **or**
- coverage drops below the K2 level after the update.

### 5.7 Data needs and cost

**Data:**
- Objects need ≥ 3 candidate recordings plus 1 target, recorded **independently**.
- Physics 101: multiple scenarios and views.
- Hoi!: 4 embodiments, if downloadable.
- Own capture: a probe library.

**Cost per step:** `|𝒜| × K` nominal rollouts, plus `K × |views|` renders, plus one twin-set update. That is about
minutes per step on one GPU.

---

## 6. Audit of finite twin sampling

### 6.1 The risk

𝒯 is a finite sample from `ℰ_ε ∩ ℋ`. Missing a mode:
- makes "determined within the represented set" wrong (§3);
- shrinks regions, which then rely on conformal inflation;
- biases attribution.

Conformal calibration (K2) still delivers **marginal coverage** even with a poor set, because the inflation compensates.
That is precisely why K2 exists, but it hides set inadequacy unless it is measured.

### 6.2 Sampler

- **Outer loop:** a stratified enumeration of the discrete hypotheses (G_j, h, M_i).
- **Inner loop:** per stratum, R independent CMA-ES restarts plus local Fisher-guided perturbation.
- Accept twins with ℓ ≤ ℓ* + ε.
- Keep at most K per response-equivalence cluster, with weights by stratum mass.

### 6.3 Adequacy diagnostics

| # | Diagnostic | How |
|---|---|---|
| D1 | Saturation | `A_𝒯` and the number of response clusters as a function of restarts R. Unsaturated if the last doubling of R increased `A_𝒯` by > 10% or added a cluster. |
| D2 | Unseen-cluster estimate | Good–Turing: the fraction of clusters found by exactly one restart estimates the probability mass of unseen clusters ◇. Reported. |
| D3 | **Adversarial ambiguity probe** (per query, for any "determined" label) | Solve `max_T d(Ŷ_q(T), Ŷ_q(T_ref))` subject to `ℓ(T) ≤ ℓ* + ε`, `T ∈ ℋ`, by penalty CMA-ES from 8 seeds. A found twin with `d > τ` is **added to 𝒯** and flips the label. This turns the weak direction of §3.1 into a search-backed (not proof-backed) claim. |
| D4 | Conformal inflation `q̂` | A population-level symptom: `q̂ ≫ 1` means the represented sets systematically miss outcomes (sampling inadequacy or model-form error). Reported with every K2 result. |

### 6.4 Validation (synthetic, where exhaustive ground truth exists)

- Low-dimensional scenes (≤ 3 continuous parameters × ≤ 3 discrete hypotheses) are enumerated on a dense grid to obtain
  the true `ℰ_ε ∩ ℋ` and its response set.
- **Metrics:**
  - response-hull recall: the fraction of the true response set within τ of some sampled twin;
  - Hausdorff distance;
  - "determined" false rate.
- **Sampler fails if** response-hull recall is below 0.9 on the multimodal test scenes (hollow vs solid,
  mirror-symmetric lumps, friction/damping trade-offs), with or without D3.

### 6.5 What happens when the set is inadequate

| Situation | Action |
|---|---|
| D1 or D2 flags | Labels downgrade to "determined within the set (unsaturated)". Regions remain conformally valid at population level. |
| D3 finds a counterexample | The twin is added and the label flips; the event is logged |
| D4 large | Reported as a limitation of the hypothesis class or sampler; investigated by attribution on the failing objects. **No retuning on test data.** |

### 6.6 Cost

- R = 16–32 restarts per stratum. About 10⁸–10⁹ simulation steps per object in total. Minutes to about an hour on one
  RTX 5090 (to be measured in Stage 1).
- D3: about 8 × 30 generations × 64 rollouts per probed query.
- Synthetic grid validation: about 10⁶ rollouts per scene; CPU-feasible for low dimensions.

---

## 7. Summary table

| Issue | Decision | Main falsifier | Cost driver |
|---|---|---|---|
| Calibration population | A declared object-and-intervention population; one draw per object; no averaging; out-of-family label; dev/cal/test by object group | Test coverage CI excludes 1−β | Number of objects (≥ 40 cal + 40 test) |
| Geometry→mechanics | Interior hypotheses plus density priors; a five-status taxonomy; correctness claimed only for measured or identified quantities | Measured m/COM/I coverage, and S4 vs S3 | Own-capture measurements (trifilar pendulum) |
| Labels | "Within the represented set"; ambiguous = sound lower bound; solver-sensitive from a convergence ladder | Analytic synthetic + missing-hypothesis test | 4–6× rollouts for representatives |
| Attribution | Value-of-knowing ranking only when stable; no percentages | Predicted vs realised reduction (Kendall τ) | Re-identification with revealed factors |
| Active selection | Ex-ante descriptors; broker with commit log; target never in the pool | Paired reduction vs random | `|𝒜|·K` rollouts per step |
| Twin sampling | Stratified restarts plus saturation, Good–Turing, adversarial probe, `q̂` | Response-hull recall < 0.9 on synthetic data | Restarts and probes |

**Not changed:** K1–K3 scope; deformables, fluids and glass excluded; nothing implemented; protocols unlocked; GPU
stopped.

**Next:** independent review of this document. In parallel, if you approve it, Stage 0b (reading only): verify the ◇
references, Hoi! availability, the Physics 101 licence, and the IDPP identity.
