# MOSAIC-3D: master research and product blueprint

**Status:**
- Draft for review, 2026-12-11.
- Nothing has been implemented, locked or run for it.
- It does not change RBO-Dyn v1/v2, Gate 0, slice 1, slice 2 or any protocol.

**Literature basis:**
- Web searches on 2026-12-11, plus my own knowledge, which ends around mid-2026.
- Papers marked † were seen **only through search snippets or abstracts**. Their full texts must be read in Stage 0
  before any novelty claim is made.

---

## 0. Executive verdict (read this first)

1. **The current MOSAIC framing is not strong enough for SIGGRAPH.** As of December 2026, each piece of it has close,
   recent prior work:
   - "Mechanism-bound" Gaussians (Gaussians attached to bodies and joints): FreeArtGS (CVPR 2026)†, ArtGS, PhysTwin
     (ICCV 2025).
   - Force-grounded articulated twins: HapTwin (arXiv 2611.41593)†, ForceTwin (2609.21751)†, PhysVLMM (2610.40539)†.
   - Interpretability of physics in video world models: "Interpreting Physics in Video World Models" (2602.07050)†,
     physics steering with concept activation vectors (2605.24322)†. Our own slice 1 probes were also negative.

   Combining these is engineering, not a contribution.
2. **RBO-Dyn v2 has little standalone novelty.** HapTwin and ForceTwin already identify inertia, Coulomb friction and
   damping from measured human-interaction forces. v2 is still worth finishing, as a **validated physical foundation and
   test bed**, not as the paper's headline. Its documents need these papers cited (to fix after the independent review;
   no change now).
3. **Recommended central contribution: calibrated counterfactual twins** (§E).
   - A video-to-simulation system whose output is not one twin but the **set of twins consistent with the video**,
     carrying uncertainty from reconstructed geometry into physics.
   - It answers a changed-action or changed-condition query with a **prediction set whose coverage is calibrated
     against real measured outcomes**.
   - It tells the user which questions the video **cannot** answer, and which extra interaction would answer them.
4. **That contribution is narrower than "the first video-to-sim system".** It must be argued honestly against:
   - arXiv 2612.13403† (December 2026), which already defines *response ambiguity* and proves a minimax error floor;
   - VPTwin (2609.33104)†, which samples randomized parameters to produce several futures;
   - the probabilistic physics twin (2610.19336)† and PhysGS-Bayesian (2511.18570)†.

   Our gap is the **computation of that ambiguity for real reconstructed rigid and articulated twins, real-world
   coverage calibration, and the geometry→physics uncertainty channel**. Stage 0 must confirm that gap before anything
   else.
5. **Venue realism.**
   - The SIGGRAPH 2027 deadline is historically late January, about 7 weeks away (verify the exact date). A credible,
     validated system cannot be ready by then.
   - The realistic graphics target is **SIGGRAPH Asia 2027** (historically May). ICCV 2027, CoRL 2027 and NeurIPS 2027
     are alternatives with a better topic fit.
   - SIGGRAPH fit is **moderate**: the contribution is as much vision/robotics as graphics. An oral is a stretch goal,
     not a planning assumption.

---

## A. Final product and user-facing workflow

**Input:** one of the following, in order of what claims each permits:
- multi-view video, or a single RGB-D video, of an object being interacted with;
- plus calibration (intrinsics; extrinsics if multi-view);
- optionally, measured interaction forces (an F/T-instrumented tool or gripper);
- optionally, motion-capture ground truth (used **for evaluation only**).

**Output: a `.mosaic` twin package** containing:

| Item | Content |
|---|---|
| Appearance | Gaussians (gsplat format), bound to parts |
| Structure | A kinematic graph: parts, joint types, axes, limits, each with uncertainty |
| Physics | A **parameter set**, not a point estimate: samples from the observation-consistent set, with a per-parameter status of *identified*, *partially identified* or *undetermined* |
| Provenance | Data hashes, code hash, protocol hash, and which stages used which data |

**Workflow (CLI plus a web viewer):**

| Step | Command / action | Result |
|---|---|---|
| 1 | `mosaic3d ingest <video dir> [--forces ft.csv]` | Cameras, Gaussians, parts, joints, tracked part trajectories |
| 2 | `mosaic3d identify` | The parameter set, a replay of the observed interaction, and an error report split into visual and physical error |
| 3 | `mosaic3d viewer` | Real and simulated videos side by side from the original camera; scrub through time; ghost overlays of the ensemble |
| 4 | Counterfactual panel | Draw a new push, change mass, friction or gravity, or move the start state. The viewer shows the **prediction set** (trajectory tubes, rendered ghosts) with a status badge: *determined*, *ambiguous* or *engine-limited* |
| 5 | "What would disambiguate?" | Ranks candidate extra interactions by expected reduction in ambiguity for the chosen query |
| 6 | `mosaic3d render` | Export videos: real vs simulated, counterfactual sets, parameter and contact overlays |

**Honest limits of the product:**
- Lighting and shadows are baked into the Gaussians; there is no relighting.
- Base motion moved by a person is an input, not a prediction.
- Deformables, fluids, glass and fracture are not in the validated core (see §H and §N).

## B. Central research problem

Every video-to-simulation system ultimately answers **"what would happen if…?"**

A video records one interaction. Many physical parameter combinations (and many reconstructed geometries) reproduce
that interaction equally well, but they disagree about other interactions. Examples:
- mass against force scale;
- friction against damping;
- density against the uncertain hidden geometry that sets inertia;
- stiffness against friction build-up, as PersistGS† reports.

Current systems return **one twin and one confident future**, often a photorealistic one. Their visual quality then
hides the fact that the observation never determined that future. Two independent results support this:
- "Wind on Trees" (2609.17810)† finds that photometric 4DGS fitting does not recover damping.
- PersistGS† fixes mass because it cannot be estimated.

**Why it matters:**
- A twin is used precisely for unobserved actions: robotics evaluation, VFX "what-if" shots, safety analysis.
- A digital twin that cannot say "I don't know" is a renderer with a physics costume.
- The graphics problem is to build, render and communicate **sets of physically consistent futures**, efficiently and
  faithfully. The science problem is to show those sets are **calibrated on real outcomes**.

## C. Literature review: closest work and the gap

| Area | Closest work | What it does | Limitation relative to our question |
|---|---|---|---|
| Physics + 3DGS, generative | PhysGaussian (CVPR 2024), PhysDreamer (ECCV 2024), VR-GS (2401.16663) | MPM or other dynamics on Gaussians, parameters set by hand or from priors | No identification from real interaction; one future |
| Deformable twins from video | PhysTwin (ICCV 2025), Spring-Gaus, PhysWorld (2510.21447), ReconPhys (2604.07882)†, EgoPhys (2606.16202)†, PhySPRING (2605.07687)† | Identify spring-mass/MPM parameters from video; render with GS | Point estimates; parameter identifiability mostly not analysed |
| Multi-object rigid collisions | GSCollision / physics-grounded 4D (ICLR 2026, 2602.00148)†, real-video particle dynamics (2605.23845, about 500 multi-view collision videos)†, 3DGSim (2503.24009) | Learned or hybrid dynamics from video | Learned dynamics; no calibrated counterfactual sets |
| Differentiable sim + GS, system ID | PersistGS (2606.03479)†, AS-DiffMPM (2511.06846)†, gradSim, DiffSDFSim, one-shot real-to-sim (2412.00259) | Gradients through simulation and rendering | Contact gradients are fragile (our slice 2 confirms: MJX forward-mode gradients go NaN at contact switches); point estimates |
| Articulated reconstruction | FreeArtGS (CVPR 2026)†, ArtGS, VideoArtGS†, sim2art (2512.07698)†, LARM (SIGGRAPH Asia 2025)†, Track2Art (2609.27675)†, URDF synthesis with energy-consistent verification (2606.18861)† | Parts, joints and appearance from video | Kinematics only, or default dynamics |
| Force-grounded articulated dynamics | **HapTwin (2611.41593)†**, **ForceTwin (2609.21751)†**, PhysVLMM (2610.40539)†, VidForce (2611.32967)†, **Hoi! dataset (CVPR 2026, CC BY 4.0)** | Inertia, Coulomb friction and damping by non-negative least squares plus a learned residual, from instrumented human interaction | Close to RBO-Dyn v2. Uncertainty and counterfactual coverage are not the focus (verify) |
| Uncertainty in twins | **2612.13403† (response ambiguity, theory)**, VPTwin (2609.33104)†, probabilistic physics twin (2610.19336)†, PhysGS-Bayesian (2511.18570)†, Phys2Real (2510.11689)†, view-structured conformal prediction for 3DGS (2609.10307)† | Ambiguity floor; sampled futures; per-Gaussian Bayesian properties; conformal prediction for *appearance* | **Not found:** coverage of real counterfactual outcomes; geometry→physics uncertainty propagation; a determinacy status per query |
| Real-to-sim error decomposition | Asset and scene reconstruction effects (2610.00731)†, VISER (2605.06311)†, GaussianBench (2610.10554)† | Isolate the visual and physical contributions to the sim-to-real gap | Policy-evaluation framing; we would adopt it as a reporting tool |
| Interpretability of physics in WMs | 2602.07050†, 2605.24322†, 2606.05328† | Probes and steering in video models | Crowded, and only simple physics. Our slice 1 evidence is negative. |
| Engines | MuJoCo/MJX; **Newton 1.0 GA (March 2026; MuJoCo Warp and Kamino solvers; Linux Foundation)**; Warp; Genesis | | §H |

**The gap, stated precisely (to be confirmed in Stage 0):** no prior work has all three of:
- (i) a set-valued twin, reconstructed from real video, of rigid or articulated objects with contact;
- (ii) prediction sets for counterfactual interactions with **empirical coverage measured against real outcomes**
  (counterfactuals that were actually performed);
- (iii) a treatment of how reconstruction (geometry) uncertainty propagates into physical parameters and outcomes.

## D. Candidate contributions

| # | Contribution | Novelty (Dec 2026) | Main risk | Feasibility | Verdict |
|---|---|---|---|---|---|
| **C1** | **Calibrated counterfactual twins:** a set-valued twin with geometry→physics uncertainty propagation, prediction sets with real-world coverage, query determinacy, and disambiguating-interaction suggestions | Moderate. Theory exists (2612.13403); the real calibrated system does not, as far as found | Reviewers may call it "ensembles + conformal". 2612.13403 may already contain experiments. Exchangeability across objects is questionable | High for rigid and articulated objects with existing data; the GPU need is modest | **Recommended** |
| C2 | Moving-base force-grounded articulated twins (RBO-Dyn v2 lineage) | Low: HapTwin, ForceTwin | Incremental | High; already designed | Keep as **Stage 2 foundation and validation**, not the headline |
| C3 | Physics-structured Gaussian deformation for articulated multi-body scenes, as a test of physical grounding: does photometric fitting recover the mechanism? | Low to moderate: Wind on Trees, GaussianBench | Becomes an evaluation paper | High | Fold its best part (the visual-vs-physical error decomposition) into C1's evaluation |
| C4 | Mechanistic physics atlas: interpret world action models against engine ground truth | Low: 2602.07050, 2605.24322 | Our slice 1 probes found nothing beyond the raw input | Medium | **Drop** as a headline. Possibly an appendix. |
| C5 | Deformable/MPM twins with calibrated sets | Low for the twin (PhysTwin family); the set aspect is the same as C1 | Validating deformable physics is hard; no measured-property real data at hand | Low to medium | Stretch only, after C1 passes on rigid and articulated objects |

## E. Recommended contribution: mathematical formulation

**Variables:**

| Symbol | Meaning |
|---|---|
| φ | Visual parameters: Gaussians and cameras |
| κ | Kinematics: part assignment, joint graph, axes, limits |
| θ | Physical parameters: per-part density or mass scale, friction, restitution, joint damping and friction (Stribeck, as in v2), base inputs |
| g(φ, κ) | Geometry → inertia and contact shape. **This is the visual-to-physical channel.** |

**Dynamics** (rigid/articulated, contact via the engine):

`x_{t+1} = S(x_t, u_t, b_t; κ, θ, g(φ,κ))`

- u: measured forces or actions; b: measured exogenous (base) motion.

**Observation:**

`y_t = R(φ, κ, x_t; c_t) + ε_t`

- R: the Gaussian renderer; c_t: camera.
- Tracks, depth and mocap enter as additional observation channels when present.

**Data fit:** `L(z) = −log p(y_{1:T} | z, u, b)`, with `z = (φ, κ, θ)`.

**Observation-consistent set:**

`E_α(y) = { z : L(z) − L(ẑ) ≤ ½ χ²_{d_eff, 1−α} · ŝ }`

- `ŝ` is a noise scale estimated on static or calibration frames, never fitted to the counterfactual outcomes.

**Counterfactual query:** `q = (x₀', u', b', edits of θ or gravity)`. The response is `r_q(z)`: part-pose trajectories,
or rendered frames.

**Ambiguity** (the concept is from 2612.13403):

`A_q = diam_d { r_q(z) : z ∈ E_α }`

- Locally, `A_q ≈ 2√χ² · ‖J_q F⁺^{½}‖`, where F is the Fisher information of the observation.
- Directions in null(F) that the query is sensitive to make the query **undetermined**: the bound is set by the prior,
  not by the data.

**Prediction set:**

`C_q = { r : d(r, Hull r_q(E_α)) ≤ ĉ_β }`

- `ĉ_β` is a **split-conformal** inflation calibrated on real calibration interactions. Group-conditional (Mondrian)
  conformal is used per object class to limit exchangeability failures.

**Determinacy status:**

| Status | Condition |
|---|---|
| *determined* | `A_q ≤ τ_q` |
| *ambiguous* | otherwise, with the data-driven set shown |
| *engine-limited* | when two engines disagree by more than `A_q` (model-form error exceeds parameter ambiguity) |

**Disambiguation:**

`u* = argmax_u E[ A_q(before) − A_q(after observing u) ]`

This is classical Bayesian experimental design. It is used as a **utility**, not claimed as novel. Our Phase-0
tomography test found adaptive design ≈ classical design.

**Falsifiable claims:**

| Claim | Metric | Falsified if |
|---|---|---|
| H1 Calibration | Coverage of real held-out counterfactual outcomes by `C_q` | Coverage < 1 − β − 0.05, i.e. < 85% at nominal 90%, with the CI excluding the nominal value |
| H2 Informativeness | Median set width at matched coverage vs baselines (§J) | Not smaller than the best baseline (paired CI) |
| H3 Ambiguity predicts error | Spearman ρ(`A_q`, point-prediction error) on held-out data | The CI of ρ includes 0 |
| H4 The geometry channel matters | Coverage and width with φ frozen at its point estimate | No coverage loss on inertia- or contact-sensitive queries |
| H5 Disambiguation helps | Reduction in `A_q` after the suggested vs a random extra interaction (synthetic, plus real where data allow) | No difference |

## F. System architecture (video in → rendered simulation out)

```
S0 Ingest      video(s), intrinsics/extrinsics, optional F/T, optional mocap (eval only) ─ hashes, sync check
S1 Static recon  cameras (given or SfM) → gsplat Gaussians; K reconstructions with different seeds/subsets → φ-ensemble
S2 Motion & parts  2D/3D tracks + video segmentation → per-part rigid trajectories → joint graph κ with axis uncertainty
                   (compare to FreeArtGS / ArtGS; adopt open code where licensed)
S3 Geometry→physics per φ-sample: watertight part meshes / SDF → inertia(density), COM, contact shapes  [g(φ,κ)]
S4 Inputs        measured wrench → world (v2 chain) | measured base motion | (no force: claims restricted, §N)
S5 Set-ID        batched GPU simulation (Newton / MuJoCo Warp) over (θ, φ-sample); score on tracks (cheap),
                 verify finalists with rendering loss; CMA-ES restarts + local Fisher → E_α samples
S6 Query engine  batched rollouts of E_α under q; two-engine cross-check; conformal inflation; determinacy badge
S7 Render        Gaussians posed by simulated states (gsplat) at real cameras; ensemble ghosts, trajectory tubes,
                 contact/force glyphs, parameter-interval panels; real | sim | error | counterfactual set
S8 Report        visual error (render at GT pose vs real) and physical error (GT pose vs predicted pose) separately
```

## G. Representation design

| Element | Design |
|---|---|
| Gaussians | Standard 3DGS (gsplat). Each Gaussian carries a **soft part assignment** (from S2) and moves rigidly with its part's pose from the simulator. No free deformation field in the core, so every motion is a simulator state; this is what makes visual and physical errors separable. |
| Part geometry | Extracted per φ-sample (TSDF from rendered depth, or 2DGS surfaces). The spread across samples gives the geometric uncertainty. |
| Kinematic graph | Joint type, axis and origin, each with a bootstrap distribution. Floating parts get 6-DoF free joints. |
| Physical parameters | Per part: density, or a mass scale on the mesh volume. Per contact pair: friction and restitution. Per joint: Stribeck friction and damping (v2 model), limits. |
| Set | M samples (M ≈ 64–512), with weights from the profile likelihood. Status per parameter: identified / partial / undetermined (v2 ladder, generalised). |
| Learned residual | **Not in the core.** It is allowed only as an ablation, because it would contaminate the set semantics. |

## H. Engines and rendering (choose by phenomenon, not by number of logos)

| Need | Choice | Why | Not chosen, and why |
|---|---|---|---|
| Reference rigid/articulated dynamics | **MuJoCo (CPU)** | Mature, deterministic, our v1/v2 code | — |
| Batched ensembles on GPU | **Newton 1.0 (MuJoCo Warp solver)** | Thousands of parameter samples in parallel; GA since March 2026; open source | MJX: our slice 2 found it differs from CPU MuJoCo by up to 6 cm in contact scenes |
| Engine-discrepancy check | MuJoCo CPU vs Newton (Kamino or MuJoCo Warp) | Gives the *engine-limited* status | — |
| Gradients | Only locally, on contact-free segments; the core is **gradient-free** (CMA-ES plus Fisher) | Our slice 2 gradients go NaN at contact switches | Full differentiable-sim pipelines |
| Deformables (stretch) | Spring-mass (PhysTwin-style) or Warp MPM | Only if C5 is pursued, with its own validation gate | Genesis: no needed capability beyond Newton/MuJoCo, and less established reproducibility for this use |
| Fluids, glass, fracture | **Out of scope** | No measured real data to validate against; including them would be unsupported phenomena | — |
| Differentiable rendering and fitting | **gsplat** | Already installed and working on Blackwell | — |
| Synthetic ground truth and beauty renders | **Blender 4.2 Cycles** (installed) | Controlled scenes with exact ground truth; PBR | Not used to "beautify" real results: Gaussians are the real-to-sim renderer |

## I. Dataset strategy

| Dataset | What it validates | Ground truth | Role |
|---|---|---|---|
| **Physics 101** (audited: 3,038 trials; ramp/fall/multi/spring; 5 views, DSLR) | Rigid identification, and **counterfactual condition change** (same object, ramp 10° → 20°, scenario change) | **Measured mass and volume** for 101 objects | Primary rigid real benchmark: H1–H4 with a real parameter ground truth |
| **IDPP** (52 clips) | Friction identification | **Measured μ** | Supplementary rigid check |
| **RBO, F/T subset** (78 sequences) | Force-driven articulated prediction (v2) | Mocap; measured wrench; no parameter ground truth | Stage 2 foundation; counterfactual = another sequence's force profile. **Visuals are weak** (Xtion 640×480), so it is not the demo dataset. |
| **Hoi!** (3,048 sequences, 381 articulated objects, 4 embodiments, F/T + tactile on the gripper; CC BY 4.0) | Articulated objects at scale, with **cross-embodiment counterfactuals** on the same object | Forces; pose ground truth to verify | Primary articulated scale-up (download subset by subset; per-file sizes up to about 14 GB) |
| Real collision video (2605.23845, about 500 multi-view)† | Multi-object rigid contact | Check availability | Optional |
| **Own capture (recommended)** | Demo-quality visuals plus measured properties | Kitchen-scale mass; inclined-plane friction angle; a phone in 4K multi-view | Cheap, high impact: the only route to SIGGRAPH-grade real visuals with ground truth |
| Synthetic (Newton + Blender) | Exact ground truth for set correctness, H5, and sweeps | Exact | Controlled experiments only, **never a substitute** for real validation |
| HOI4D / BEHAVE | Reconstruction and structure diversity | No forces | Visual robustness only |

## J. Experimental protocol (pre-registered per stage, as in v1/v2)

**Splits:**
- by **object** (unseen objects), and within an object by **interaction** (unseen actions/conditions);
- calibration interactions for conformal inflation are disjoint from the test interactions;
- a single-use test set per dataset; sealed loader, as in v2.

**Baselines:**

| Kind | Baselines |
|---|---|
| Point twins | Best single fit (ours without the set); a HapTwin/ForceTwin-style non-negative least-squares identification; a PhysTwin-style fit where applicable |
| Set baselines | Domain randomization over prior ranges; VPTwin-style VLM-prior sampling; deep ensembles of a learned dynamics model; MC dropout; a Bayesian-ish per-Gaussian posterior (PhysGS-style) where applicable |
| Learned dynamics | GRU/transformer world model; 3DGSim-style if code exists |
| Physics-only | Nominal parameters |

**Metrics:**
- Coverage (H1), at nominal 80/90/95%;
- set width or volume (H2);
- Spearman ρ (H3);
- per-query determinacy precision: on synthetic data, are *determined* queries actually accurate?;
- point error of the set median;
- rendered error split into visual and physical parts (§F, S8);
- parameter-interval coverage of the **measured** mass and μ (Physics 101, IDPP, own capture);
- runtime, GPU memory, cost per twin.

**Ablations:**
- no geometry channel (φ frozen) (H4);
- no conformal inflation;
- a single engine (no engine-limited status);
- a single reconstruction;
- the point twin;
- the learned residual added;
- a camera subset (1 of 5 views);
- occlusion masks;
- frame-rate decimation.

**Statistics:**
- bootstrap by object, then interaction;
- coverage CIs by the Wilson method per group;
- per-object tables are mandatory;
- a failed hypothesis is reported, not dropped.

## K. Visual demonstration plan

| # | Scene | Data | Expected output |
|---|---|---|---|
| 1 | "Same video, different futures": a block on a ramp | Physics 101 (and own capture) | Real ramp-10° video. Five twins that all replay it, which split on the 20° ramp. Our tube contains the real 20° outcome. The point-twin baseline is confidently wrong. |
| 2 | Drawer and door twins | Hoi! / own capture | Real pull vs simulated replay, then a harder pull or a heavier drawer. The badge flips to *ambiguous*. The "what would disambiguate?" panel suggests a fast pull; we show it resolving the set. |
| 3 | Hidden mass | Own capture: two identical-looking boxes, one weighted | The video of a light push cannot tell them apart. The system says so, then identifies mass after a suggested push. |
| 4 | Error decomposition | RBO / Hoi! | Real, rendered-at-mocap and rendered-at-predicted frames side by side, separating visual from physical error |
| 5 | Failure gallery | All | Undercovered cases, engine-limited cases, the bad reconstructions behind them |

**Visual standard:**
- Gaussians rendered at the real camera poses, not re-modelled meshes.
- No AI-generated imagery.
- Any Blender beauty render is labelled as synthetic.

## L. Compute, GPU strategy and cost

**Estimates** (to be re-measured in Stage 1; one RTX 5090 = 1 GPU):

| Item | Count | GPU-hours |
|---|---|---|
| Gaussian reconstruction (about 15–30 min per object, with K = 4 seeds) | Physics 101 subset of 40 objects, Hoi! subset of 60 objects, RBO 14 objects, own capture 10 | about 120–200 |
| Part and motion pipeline | about 300 sequences × about 10–20 min | about 50–100 |
| Set identification (Newton batches, about 10⁸–10⁹ steps per object) | about 120 objects | about 50–150 |
| Counterfactual rollouts, rendering, ablations | — | about 50–100 |
| **Total, including about 1.5× rework** | | **about 400–800 GPU-hours** |

- Cost = GPU-hours × your current vast.ai rate per GPU (please confirm the rate; I won't guess it).
- CPU-only work (v2, synthetic set-ID prototypes, analysis) runs on the laptop or a cheap CPU instance.

**Rules:**
- The GPU box runs only during approved GPU stages.
- Results sync to HF after each job (as done today).
- Jobs are detached; nothing runs on an idle box.

## M. SIGGRAPH-oriented paper plan

**Title (working):** *Which Futures Does a Video Determine? Calibrated Counterfactual Digital Twins from Real Video*

| Section | Content | Evidence needed |
|---|---|---|
| Teaser | The scene-1 split futures plus the real outcome inside the tube | H1 on Physics 101 |
| Method | Set-valued twin; geometry→physics channel; batched set identification; conformal inflation; determinacy and engine-limited statuses; disambiguation | Synthetic correctness (Stage 1) |
| Results 1 | Real coverage and width vs baselines on Physics 101, IDPP, RBO, Hoi!, own capture | H1, H2 per object |
| Results 2 | Ambiguity predicts error; the geometry channel matters | H3, H4 |
| Results 3 | Disambiguating interactions | H5 |
| Analysis | Visual vs physical error decomposition; failure gallery | §F S8 |
| Limitations | Rigid/articulated only; forces needed for force-scale claims; baked lighting | §N |

**Planned figures:**
- teaser;
- pipeline;
- coverage calibration plots per dataset;
- width vs coverage;
- the A_q-error scatter;
- determinacy confusion matrix;
- qualitative grids (real | point twin | ours);
- the disambiguation sequence;
- the failure gallery.

**Likely reviewer rejections, and the answer we need:**

| Objection | Answer we need |
|---|---|
| "Ensembles + conformal prediction is standard" | The technical core must be the geometry→physics channel and an efficient set identification with contact. Real coverage evidence that baselines fail (H2/H4). |
| "2612.13403 already did this" | Read it in Stage 0. If it has real-system experiments, we pivot (§N). |
| "Not graphics" | Rendering and communicating futures (tubes, ghosts, badges) with real-camera Gaussians; SIGGRAPH Asia rather than SIGGRAPH if the fit is weak |
| "Small real data; exchangeability" | Group-conditional conformal; per-object reporting; Hoi! for scale |
| "Visual quality" | Own-capture scenes; never RBO for hero shots |

## N. Failure modes, limitations, fallbacks

| Risk | Signal | Fallback |
|---|---|---|
| Stage 0 finds the gap already filled | A paper with real-world counterfactual coverage for rigid/articulated twins | Pivot to C3-style physical-grounding evaluation, or narrow to the articulated + force niche with cross-embodiment counterfactuals (Hoi!) |
| Sets are well calibrated but uselessly wide | H1 passes, H2 fails | Report honestly; emphasise determinacy and disambiguation; add interactions (H5) |
| Undercoverage on real data | H1 fails | Model-form error dominates. Report the engine-limited statistics. Negative result, as with Gate 0. |
| Video-only motion too noisy (no mocap) | Stage 5 gates fail | Restrict claims to RGB-D or multi-view; keep mocap-assisted results labelled |
| No forces in the data | — | Only scale-free claims (ratios) are permitted; the system marks force-scale parameters as undetermined |
| Own capture not possible | — | The demo relies on Physics 101 DSLR + Hoi!; visual ambition reduced |
| Schedule | — | Target SIGGRAPH Asia 2027 or ICCV/CoRL 2027, not SIGGRAPH 2027 |

**Permanent scientific limits:**
- No parameter ground truth on RBO or Hoi!; validation there is by prediction only.
- Base and hand forces are unmeasured.
- Lighting is not physically simulated.

## O. Staged roadmap with acceptance criteria

Each stage is pre-registered before it runs: thresholds frozen, as with v1/v2. Failures are reported, never rewritten.

| Stage | Content | Effort | GPU | Acceptance criteria |
|---|---|---|---|---|
| **0 Novelty audit** | Read the full texts of 2612.13403, VPTwin, 2610.19336, PhysGS-Bayes, HapTwin, ForceTwin, FreeArtGS, GSCollision, 2605.23845, Phys2Real; check code and data availability (Hoi!, Physics 101, 2605.23845) | 1 week | 0 | A written gap statement survives. No paper reports real counterfactual coverage for reconstructed rigid/articulated twins. **Go/no-go for C1.** |
| — Independent v2 review | (pending; unchanged) | — | 0 | Your approval |
| **1 Synthetic core** | Newton/MuJoCo set identification, conformal machinery, determinacy statuses, two-engine check, on Blender/Newton scenes with exact ground truth | 2–3 weeks | about 30–60 h | Coverage of the true counterfactual within ±3% of nominal; determined-query error ≤ τ in ≥ 95% of cases; *undetermined* flagged for ≥ 90% of null-space queries; engine-discrepancy measurement in place |
| **2 RBO-Dyn v2** | As per its (reviewed) protocol | about 2 weeks | 0 | Its own frozen gates |
| **3 Physics 101 + IDPP** | Rigid real data: twins from one condition, predict the other | 3 weeks | about 100–200 h | H1 holds (coverage ≥ 85% at nominal 90%); mass and μ interval coverage reported; H2 vs ≥ 3 baselines |
| **4 Hoi! articulated** | Cross-embodiment counterfactuals | 3 weeks | about 100–200 h | H1–H3 on unseen objects; per-object tables |
| **5 Video-only pipeline** | Replace mocap and known poses with the video pipeline (S1–S2) | 3 weeks | about 100–200 h | Part pose ≤ 10 mm / 5° vs mocap (RBO); coverage loss vs Stage 3/4 reported, ≤ 10 points to keep the end-to-end claim |
| **6 Own capture + demo app** | Scenes 1–3; viewer; renders | 2 weeks plus capture | about 50 h | Scenes reproduce with the stated outcome. Any failure goes into the gallery. |
| **7 Paper** | | 3 weeks | — | Internal review against the §M objections |

Total: about 5–6 months, so **SIGGRAPH Asia 2027** is the realistic graphics deadline.

**Immediate next steps, nothing executed until you approve:**
1. Wait for the independent RBO-Dyn v2 review.
2. You decide whether C1 is the direction.
3. On approval: run Stage 0 (reading only, no compute).

---

### Sources (from today's searches; † = seen only as a snippet or abstract)

- FreeArtGS: https://arxiv.org/html/2603.22102v1 †
- HapTwin: https://arxiv.org/html/2611.41593v1 †
- ForceTwin: https://arxiv.org/pdf/2609.21751 †
- PhysVLMM: https://arxiv.org/pdf/2610.40539 †
- VidForce: https://arxiv.org/pdf/2611.32967v1 †
- Hoi!: https://arxiv.org/abs/2512.04884 · data DOI 10.60507/FK2/QODWTV
- PhysTwin: https://arxiv.org/pdf/2503.17973 · PhySPRING https://arxiv.org/pdf/2605.07687 † · EgoPhys https://arxiv.org/pdf/2606.16202 †
- PhysWorld: https://arxiv.org/abs/2510.21447 · ReconPhys https://arxiv.org/pdf/2604.07882 †
- PersistGS: https://arxiv.org/pdf/2606.03479 † · AS-DiffMPM https://arxiv.org/pdf/2511.06846 † · MOSIV https://arxiv.org/html/2603.06022 †
- URDF synthesis with energy-consistent verification: https://arxiv.org/pdf/2606.18861 †
- sim2art: https://arxiv.org/pdf/2512.07698 † · LARM https://arxiv.org/pdf/2511.11563 † · Track2Art https://arxiv.org/pdf/2609.27675 †
- Physics-grounded 4D (ICLR 2026): https://arxiv.org/pdf/2602.00148 † · real-video particle dynamics https://arxiv.org/pdf/2605.23845 † · 3DGSim https://arxiv.org/pdf/2503.24009 · GaussianBench https://arxiv.org/pdf/2610.10554 †
- Wind on Trees: https://arxiv.org/pdf/2609.17810 †
- Response ambiguity: https://arxiv.org/abs/2612.13403 † · interventional resimulation https://arxiv.org/pdf/2612.02444 † · CRONOS https://arxiv.org/pdf/2605.23699 †
- VPTwin: https://arxiv.org/html/2609.33104v1 † · probabilistic physics twin https://arxiv.org/html/2610.19336 † · PhysGS-Bayesian https://arxiv.org/abs/2511.18570 † · Phys2Real https://arxiv.org/pdf/2510.11689 † · view-structured conformal prediction for 3DGS https://arxiv.org/pdf/2609.10307 †
- Asset and scene reconstruction effects: https://arxiv.org/abs/2610.00731 † · VISER https://arxiv.org/pdf/2605.06311 †
- Interpreting physics in video world models: https://arxiv.org/html/2602.07050v1 † · CAV steering https://arxiv.org/html/2605.24322 † · Invisible Hand https://arxiv.org/html/2606.05328 †
- Newton 1.0: https://dataconomy.com/2026/03/17/nvidia-launches-newton-1-0-physics-engine-for-industrial-robot-training/ · https://developer.nvidia.com/blog/newton-adds-contact-rich-manipulation-and-locomotion-capabilities-for-industrial-robotics
