# MOSAIC-WAM: research direction, literature review and architecture

**Status:**
- Research design, 2026-12-11. No implementation, no training, no GPU.
- Earlier MOSAIC documents, gates and records are unchanged.
- Everything below is a proposal unless it is explicitly cited as a published result.

**Evidence basis:**
- Seven reader agents read about 70 papers in full text (arXiv HTML or PDF), on top of the 22 read for
  `MOSAIC_SETTWIN_REPORT.md`.
- Numbers quoted from papers come from those readings. A summarising fetch tool was used, so exact figures should be
  re-checked against the source before they appear in a paper.
- **[S]** = partially read. **[U]** = existence confirmed only.

---

## 0. Verdict first

1. **The gap is real and verifiable.** No source we read combines all three stages:
   - (a) real video → **explicit, executable physical state and parameters**;
   - (b) counterfactual rollout of **new actions** in a physics engine;
   - (c) **quantitative evaluation of those rollouts against real outcomes of the new actions**.

   Each pair of stages exists. The triple does not.
   - Video world models predict pixels or latents and are measurably wrong on physics.
   - Physics-aware Gaussian systems are executable, but estimate no physical parameters from real data and run no
     counterfactual test.
   - Deformable "physics Gaussians" use uncalibrated or hand-set moduli.
2. **The strongest candidate contribution is not the technology stack.** It is a **two-way-coupled executable Gaussian
   twin** whose physical parameters are identified from video and which is **scored on real counterfactual
   interventions**, together with **simulator-grounded interpretability**.
   - Because the twin contains an engine, every intervention on a learned component can be checked against a physical
     ground-truth counterfactual.
   - The interpretability literature explicitly lacks this.
3. **Three proposed components are not supported by evidence as headline contributions:**
   - **"World Action Model" as our name.** In the literature, a WAM is a single network that jointly predicts future
     video and robot actions and is used as a policy (DreamZero, NVIDIA, arXiv 2602.15922; NVIDIA glossary). TRI uses
     the term only in job adverts. MOSAIC is an *action-conditioned executable world model*, not a WAM. Keeping the
     name invites a category error from reviewers. **Recommendation:** rename, e.g. MOSAIC-X ("executable"), or define
     the term explicitly against DreamZero.
   - **A GNN as the main predictor.** On real data, GNNs beat system-identified engines only in short-horizon,
     state-available rigid contact (FIGNet, cube-toss, Act-FIGNet). They overfit small real datasets (PhysWorld: Chamfer
     0.053 vs 0.010). A non-graph PointConv model matched a GNN on real rigid video (2605.23845). The defensible role is
     a **residual on top of an engine**, tested against a non-graph residual.
   - **Fluids, thermal, fracture and fatigue from ordinary video.** No paper read recovers these from video with real
     ground truth. They need measured material data. They are the long-term vision, not paper claims.
4. **SIGGRAPH 2027 (January deadline) is not realistic.** SIGGRAPH Asia 2027 is realistic for Stage A (rigid and
   articulated) only, if the capture and evaluation go to plan.

---

## 1. Refined problem statement

> Given real video (optionally with depth, force or a few measurements) of a scene in which objects are manipulated, construct a **visually faithful, physically executable twin**: Gaussian appearance bound to simulator state, with **identified** physical parameters and explicit uncertainty. Use it to predict the outcome of **new actions**, and test those predictions **quantitatively against real recordings of the new actions**. Expose which physical variables and learned components cause each prediction, and verify those explanations by intervention against the engine.

The test that separates this from video generation is **counterfactual accuracy on real performed interventions**, not
visual plausibility. Physics-IQ found **no significant correlation between realism and physical correctness** (Sora:
most realistic, Physics-IQ 10/100; best model 29.5).

---

## 2. Literature and novelty review (verified)

### 2.1 Video world models: plausible, not physical

| Evidence | Finding |
|---|---|
| Physics-IQ (2501.09038), 396 real 4K videos | Best Physics-IQ 29.5 (VideoPoet), Sora 10.0. Realism vs physics r = −0.46, p = 0.25 (not significant). |
| WorldBench (2601.21282) [S], real iPhone + checkerboard | g inferred from generated continuations of real free fall: 0.38 to 4.2 m/s², some ≤ 0 (true 9.81). Honey viscosity > 50 vs 14.1 Pa·s. |
| Morpheus (2504.02918) [S], 130 real Newtonian videos | Real 0.98–0.99 on conservation/equation-of-motion fit vs best generated 0.55. 23–47% of generations discarded (objects vanish). |
| RoboWM-Bench (2604.19092) [S] | Perceptual quality saturated (about 0.78) while executable success ranges 0–100%. Objects lift without a grasp. |
| Kang et al. (2411.02385) | Out-of-distribution velocity error about an order of magnitude above in-distribution, not fixed by scale. "Case-based" generalisation. |
| VideoPhy-2, WorldModelBench | Mass and momentum violated in about 40% (VideoPhy-2). Top model 11–12% penetration or mass violation. |
| Cosmos (2501.03575) [S] | Self-reported: models "struggle with physics adherence"; object IoU about 0.6 even with 9 conditioning frames |
| PhysGen (2409.18964) | Simulator in the loop, but 2D rigid only, GPT-4V parameters, real data scored only by FID |
| PhysCtrl (2509.20358) [S] | Learned physics network; synthetic evaluation; the video model can override the trajectory |
| InterDyn (2412.11785) | Implicit physics in video diffusion; post-interaction dynamics "not always consistent" |

### 2.2 Action-conditioned world models (what "WAM" means)

| Work | Output | Executable state? | Real evaluation |
|---|---|---|---|
| V-JEPA 2-AC (2506.09985) [S] | Latent features; 7-D end-effector actions; CEM planning | No | Zero-shot Franka pick-and-place 65–80% |
| Garrido et al. (2502.11831) | Violation-of-expectation surprise | No; observer only | IntPhys ~98%; weak on solidity and collision |
| Genie 1 / 2 / 3 | Frames from latent or keyboard actions | No | No physics metrics published |
| UniSim (2310.06114) | Pixels | No (engine used for data) | Policy transfer |
| GAIA-1 / GAIA-2 | Driving video/latents | No | FID-type, no closed loop |
| Waymo World Model (blog, Feb 2026) [S] | Camera + lidar, built on Genie 3; counterfactual replays | No; no metrics published | — |
| SceneDiffuser, Waymax | Object-level agent states | **Yes**, but kinematic only (bicycle model), no video-to-state | WOSAC 0.703 |
| TRI LBM (2507.05331) | Diffusion **policy** | — | ~1,800 blind real trials, Drake-based sim evaluation |
| DreamZero (2602.15922) [S] | Joint video + action ("World Action Model") | No | Real AgiBot/DROID progress gains |

**Conclusion:** no verified world model outputs simulator-executable physical state lifted from video and checked on
real counterfactual outcomes.

### 2.3 Physics-aware Gaussians: rigid, articulated and robot twins

| Work | Coupling | Parameters estimated from real data? | Counterfactual on real outcome? |
|---|---|---|---|
| Embodied Gaussians (2406.10788, CoRL'24) | Gaussians bonded to PBD particles; image error → heuristic "visual forces" | **No**; mass fixed, "no system identification" | No (tracking with live correction) |
| Real-is-Sim (2504.03597) | Same, rigid spheres | No; system ID listed as future work | No explicit test |
| 3DGSim (2503.24009) | Fully learned; Gaussians decoded for rendering | Implicit | Synthetic only; **no action input** |
| Mirage2Matter (2602.00096) | Generated mesh as collision proxy; Genesis | No | Policy transfer only |
| SplatSim, RoboGSim | Gaussians re-posed by simulator kinematics | No | Policy transfer |
| DRAWER (CVPR'25) | SDF mesh + bound Gaussians; articulation by VLM | Kinematics only (axis/type) | Qualitative |
| PersistGS (2606.03479) | Differentiable Newton rigid solver | Friction on **synthetic** single spheres (0.7–9.3% error) | No |
| PhysSplat (2411.12789, ICCV'25) | MLLM → ρ, E, ν → MPM | Guessed by GPT-4V; user-study evaluation | No |
| GausSim (2412.17804) | Learned MeshGraphNet, elastic | Implicit | "Unseen" = later frames, not new actions |

**Gaps:**
- **No real rigid or articulated parameter identification with ground truth.** Mass, friction, restitution, joint
  friction and damping are not estimated against measured values anywhere.
- **No counterfactual test on real outcomes.**
- **No uncertainty.**
- **Coupling is one-way**: Gaussians are a rendering skin. The collision proxy's accuracy is never measured.

### 2.4 Deformable and material behaviour

| Work | Parameters | Real ground truth |
|---|---|---|
| PhysGaussian | Hand-set E, ν; normalised units | None |
| PhysDreamer, DreamPhysics, OmniPhysGS, PhysMotion | E fields tuned to generated video; visual-plausibility values | None (user studies, FVD, CLIP) |
| Spring-Gaus, PhysTwin | Spring constants (not convertible to E) | PhysTwin: real held-out interactions, Chamfer 0.013 |
| PAC-NeRF, GIC, PhysFlow, Vid2Sim, MonoPhysics | E, ν, yield, viscosity | Synthetic only. Best log E MAE ≈ 0.45–0.5 (Vid2Sim, MonoPhysics). PAC-NeRF cat E off by about 6×. |
| **PhysReader / "What a Drop Reveals" (2611.34894)** [S] | **E/ρ in physical units**, from monocular drop video | **Instron tensile tests on 8 objects**: drop-fitted E within ±0.4 dex on 5/8. The predictor's advantage over a 2D baseline has a CI including 0. |

**Conclusion:** stiffness from real video has been validated **once**, on 8 objects at about ±0.4 dex. No validation
exists for Poisson's ratio, yield stress, viscosity, damping or heterogeneous fields. **No paper compares its MPM,
spring or reduced solver against a converged FEM reference.**

### 2.5 Structural and modal properties from video

| Work | What is recovered | Ground truth |
|---|---|---|
| Visual Vibrometry (TPAMI'17) | Modal frequencies; E of rods | Rod E error 0.4–22% (known geometry, 2,500 fps, loudspeaker). Beam frequencies matched laser/accelerometer (7.3/58.3/128 Hz); damping about 39% high. |
| Bridge, Shang & Shen (1712.06566) | Modes from 60 fps camcorder at 15 m | Within 0.7–3.9% of accelerometers |
| Visual Vibration Tomography (CVPR'22) | Relative E/ρ fields, known geometry | Synthetic correlation 0.28–0.74; real only qualitative, high-speed camera |
| Image-space modal bases (SIGGRAPH Asia'15); Generative Image Dynamics (CVPR'24) | Image-space modes, up to scale | None physical |

**What is genuinely recoverable from ordinary video:**
- low modal frequencies;
- mode shapes up to scale;
- relative changes (e.g. added mass).

**What is not:** absolute E needs known geometry, boundary conditions and density; damping is biased.

### 2.6 GNN learned simulators

| Evidence | Finding |
|---|---|
| GNS rigid, CoRL'22: real cube toss | Matches tuned MuJoCo with **8 trajectories**; beats Drake and Bullet at 64–256 |
| FIGNet: MIT Pushing (real) | Beats MuJoCo/Bullet (500 BO trials) with 128 real trajectories; needs ground-truth state |
| Act-FIGNet (2509.12151): real peg-in-hole, about 400k steps | Position RMSE 3.18 vs 8.08 mm (tuned MJX); force error 0.92 vs 3.68 N. **But** MPC 70% vs 85% with MJX. |
| GBND, PGND (real deformables) | Beat MPM/FleX with identified parameters. PGND's particle-grid hybrid beats the pure GNN by 1.5–2×. |
| PhysWorld (2510.21447) | GNN trained on real data only overfits (Chamfer 0.053 vs 0.010 when distilled from an MPM twin) |
| 2605.23845 (real rigid video) | Non-graph PointConv ≈ GNN (9.08 vs 9.48 cm) |
| Cranmer et al. 2020 | GNN messages interpretable only under bottleneck/L1 constraints (R² ≈ 0.02 unconstrained) |

**Conclusion:**
- A GNN earns its place as a **residual corrector on an identified engine**, with the engine supplying constraints.
- No real-data paper reports conservation or penetration violations.
- No real-data paper compares against a strong non-graph learned model. Both are open, testable questions.

### 2.7 Mechanistic interpretability of physical variables

| Evidence | Finding |
|---|---|
| Joseph et al. (2602.07050, ICML'26) | V-JEPA 2: a "physics emergence zone" at about ⅓ depth. Steering direction with a 20-probe subspace: target error 82.9° → 11.9°. Verified by **held-out probe only**, not by predicted outcome. |
| Esmati et al. (2606.05328) | Video diffusion: decodability peaks ≠ causally sensitive blocks (**decodability-causality dissociation**) |
| Wang et al. (2609.15980) [S] | The strongest causal work: activation edits rewrite frequency/gravity in **decoded video** (87.8% of writes within R 0.75–1.25). **Synthetic 1D-like systems only.** |
| Alam (2605.24322) | Concept-vector steering, circular (the same probe defines and evaluates) |
| Li 2023, Nanda 2023 (Othello) | Methodology: random-init controls; the basis matters (Mine/Yours vs Black/White) |
| Cranmer 2020 | Symbolic distillation of constrained messages |

**Not done anywhere:**
- interventions on **contact, collision, mass or friction** variables with outcomes checked against a ground-truth
  simulator;
- patching on learned particle or mesh simulators;
- SAEs with causal validation on physics world models.

### 2.8 Generative hypotheses checked by physics

- **DSO** (ICCV'25) uses MuJoCo stability labels to fine-tune TRELLIS: stable rate 85.1% → 99.0%.
- **Atlas3D** and **PhysComp** optimise static standability.
- **PhysComp** shows that different E values give different rest shapes matching the same image: a documented
  ambiguity.
- **Not found:** multi-hypothesis generation **filtered at inference against observed dynamics**.

### 2.9 Novelty matrix

Abbreviations:
- **Exec. state** = explicit executable state from real video.
- **Real param ID** = physical parameters identified from real data, with ground truth.
- **Real CF eval** = counterfactual evaluated on real outcomes.
- **2-way** = two-way image↔physics coupling with parameter updates.
- **Interp. vs sim** = interpretability checked against a simulator.

| Capability | Exec. state | Real param ID | Real CF eval | Uncertainty | 2-way | Interp. vs sim |
|---|---|---|---|---|---|---|
| Video world models | ✘ | ✘ | ✘ (proxy metrics) | ✘ | — | ✘ |
| Action-conditioned world models (V-JEPA 2-AC, Genie, GAIA) | ✘ | ✘ | partial (task success) | ✘ | — | correlational |
| Physics-Gaussian robot twins | ✔ | ✘ | ✘ | ✘ | heuristic forces only | ✘ |
| Deformable physics Gaussians | ✔ (MPM) | ✘ (PhysReader: E on 8) | PhysTwin only (not units) | ✘ | ✘ | ✘ |
| GNN simulators | ✔ (state given) | — | ✔ short horizon | ✘ | ✘ | correlational |
| **Proposed MOSAIC-X** | ✔ | ✔ (planned) | ✔ (planned) | ✔ | ✔ | ✔ |

The last row is a **plan**, not a result.

---

## 3. Unified architecture (with an evidence check per component)

| Stage | Component | Keep? | Evidence / role |
|---|---|---|---|
| 1 | RGB/RGB-D observations (+ optional F/T, accelerometer, scale) | Keep | Absolute quantities need measurements (§2.4, §2.5) |
| 2 | 3DGS/4DGS reconstruction and part decomposition | Keep | gsplat; parts from motion (FreeArtGS-style) and segmentation |
| 3 | **Executable binding**: Gaussians attached to simulator state (rigid bodies, joints, FEM/MPM particles) | **Core** | Existing systems bind one-way; we add identification of θ and two-way coupling |
| 4 | **Interaction graph** (parts, joints, contacts, actuators) | Keep, as a data structure | Needed for the engine and for the residual |
| 5 | Physics engine / solver per regime | **Core** | Rigid/articulated: MuJoCo, Newton. Deformable: FEM (reference) + MPM. Modal: linear FEM eigen-solver. |
| 6 | **GNN residual** r_φ on the interaction graph | Optional; must earn its place | Tested against (i) no residual and (ii) a non-graph residual (§2.6) |
| 7 | Parameter and structure posterior (set-valued twin) | Keep | The earlier K1–K3 work becomes the uncertainty module, not the whole paper |
| 8 | Counterfactual prediction under new actions | **Core** | Evaluated on real performed interventions |
| 9 | **Simulator-grounded interpretability** | **Core research component** | §6; fills a verified gap (§2.7) |
| 10 | Diffusion hypotheses for occluded geometry | Optional | Generate many, **filter by observed dynamics** at inference; not done before (§2.8) |
| 11 | Photoreal 4D rendering and comparison | Keep (graphics deliverable) | Real vs predicted vs uncertainty, rendered from the same Gaussians |

**What is dropped from the pasted architecture:**
- A standalone "World Action Model" network, which would be redundant with stage 5+6 and would be a different
  research topic.
- A single engine for all regimes.

---

## 4. Mathematical formulation

**State and parameters:**
- Scene state `s_t = (X_t, q_t, P_t)`: rigid-body poses X, joint coordinates q, deformable particle/node positions P
  (plus velocities).
- Parameters `θ = (θ_mass, θ_contact, θ_joint, θ_material)`.
- Structure `M` (parts, joint graph, contact pairs).

**Appearance bound to state:** each Gaussian `g_i` has a canonical frame and a binding `b_i`, either to a rigid body or
to deformation-gradient interpolation of nearby nodes. Then

`G(s_t) = { (μ_i(s_t), Σ_i(s_t), c_i, α_i) }`, with `μ_i = T_{b_i}(s_t) μ_i⁰` and `Σ_i = F_{b_i} Σ_i⁰ F_{b_i}ᵀ`.

**Dynamics** (engine e plus an optional residual):

`s_{t+1} = 𝒮_e(s_t, a_t; θ, M) + Δt · r_φ(𝒢(s_t, a_t, θ))`

where 𝒢 is the interaction graph and `r_φ` outputs generalised forces. The residual enters as a force, so the engine's
constraints (non-penetration, joint limits) still hold.

**Identification** (two-way coupling):

`min_{θ, s_0, φ} Σ_t ‖ℛ(G(s_t), cam_t) − I_t‖ + λ_d ‖depth‖ + λ_f ‖F̂ − F_meas‖ + λ_r ‖r_φ‖² + prior(θ)`

The image gradients flow to state **and** parameters. This is the difference from the visual forces of Embodied
Gaussians.

**Gradients:** gradient-free search (CMA-ES) over contact-sensitive parameters, because forward-mode MJX gradients go
NaN at contact switches (our own slice-2 finding). Smooth parameters use differentiable solvers.

**Posterior over (θ, M):** the set-valued twin from `MOSAIC_METHOD_REVIEW_V2.md`. A twin is accepted if
`ℓ ≤ ℓ* + ε`; mechanics are derived from geometry hypotheses.

**Counterfactual:** for a new action a′, `Ŷ(a′) = {r(𝒮(T_k, a′))}_k`, with a calibrated region where the population
assumptions hold.

**Interpretability:** let h be a hidden variable of `r_φ`, or a physical variable of the twin. An intervention
`do(h ← h′)` gives `Ŷ_do`. The reference is the engine counterfactual `Y_sim(θ′)` with the corresponding physical
change applied (e.g. mass × 2). Faithfulness:

`R = (d(Ŷ_base, Y_sim) − d(Ŷ_do, Y_sim)) / d(Ŷ_base, Y_sim)`

---

## 5. Physical representation: what each example needs

Columns:
- **(1)** reconstructable from video;
- **(2)** properties to estimate;
- **(3)** extra measurement needed;
- **(4)** action;
- **(5)** predicted outcome;
- **(6)** solver / validator;
- **(7)** metric.

| Example | (1) From video | (2) Estimate | (3) Extra measurement | (4) Action | (5) Outcome | (6) Solver | (7) Metric |
|---|---|---|---|---|---|---|---|
| Two objects colliding | Geometry, poses, velocities | m ratio, e, μ | Scale mass (absolute) | Changed speed/angle | Post-impact poses/velocities | MuJoCo/Newton | Pose ADE/FDE; momentum residual; penetration |
| Gripper holding objects | Contact geometry, slip onset | μ, mass, grip force | F/T or motor current | −20% grip, +mass | Slip/no slip, slip distance | Engine with friction cones | Slip classification AUROC; slip-distance error |
| Linkage under torque | Links, joint axes | Joint friction, damping, inertia | Torque input | New torque or link length | Joint trajectories | Multibody | Joint RMSE; constraint drift |
| Gear assembly | Gear geometry, ratio | Backlash, friction | Input torque or speed | New load | Output speed/lag | Multibody | Ratio error; backlash error |
| Articulated drawer/door (RBO, Hoi!) | Parts, axis | Stribeck friction, inertia | F/T | New pull profile | q(t) | Multibody | nRMSE at 1 s |
| Beam bending | Deflection field | E (needs geometry + BC) | Calipers, a known load, density | New load | Deflection | FEM (reference) | Deflection error vs dial gauge; E vs tensile test |
| Rubber compression | Shape change | Hyperelastic + viscous | Load cell | New load/rate | Force–displacement and recovery | FEM/MPM | Curve error; hysteresis area |
| Vibration and damping | Modal frequencies, shapes | ω_n, ζ, effective E | Phone accelerometer (cheap ground truth) | Tap at a new location / added mass | Frequency shift, decay | Modal FEM | Frequency error %; ζ error |
| Column buckling | Geometry | E, imperfection | Load cell | Increasing load | Critical load, mode | FEM with imperfection | P_cr error |
| Wheel on uneven terrain | Geometry, terrain mesh | Suspension k, c; tyre μ | IMU | New speed/bump | Body/wheel response | Multibody | Response RMSE |
| Liquid in moving container | Surface motion | Viscosity, fill | Fill volume | New acceleration | Slosh height | SPH/CFD | Surface height error |
| Heated metal | Shape change (tiny) | α, k | **Thermocouple / thermal camera, mandatory** | New temperature | Expansion | Thermo-FEM | Strain error |

The last three are **outside a first paper**:
- the observations needed are not in ordinary video;
- no verified video-based method has real ground truth for them;
- each needs a different solver stack.

---

## 6. GNN and residual design, and the interpretability methodology

### 6.1 Residual GNN

**Graph:**
- **Nodes:** parts (pose, velocity, θ-part), joints, contact patches (normal, penetration, slip velocity), actuator/tool.
- **Edges:** part–joint–part, part–contact–part (rebuilt each step, FIGNet-style face–face candidates), tool–part.

**Training and use:**
- 3–5 message-passing steps with relative encodings (the most important ablation factor across GNN papers).
- Output: generalised residual forces per part and joint.
- Training: real held-in interactions only; **object-level** splits.
- Constraint metrics are logged for every model: penetration depth, joint-limit violation, energy drift in free flight,
  and momentum residual at impact.

**Questions to answer, each with a baseline:**
1. Does the residual reduce counterfactual error versus the identified engine alone?
2. Does a **graph** residual beat a **non-graph** residual (MLP/transformer on the concatenated state) with matched
   parameters?
3. Does the residual increase constraint violations?
4. Does the identified θ keep its physical meaning when a residual is present, or does the residual absorb it?
   This is checked by comparing θ with ground-truth measurements with and without the residual.

### 6.2 Simulator-grounded mechanistic interpretability

This is the component most clearly supported by a gap (§2.7). Protocol:

1. **Ground-truth variables:** log the engine's per-object mass, friction, contact flags, impulses, joint torques and
   energy in every frame. Probe in several bases (world, object-relative, polar), following Nanda 2023 and Joseph 2026.
2. **Selectivity controls:**
   - random-init model;
   - shuffled-label control tasks;
   - decodability from inputs alone;
   - frame-shuffled inputs;
   - grouped cross-validation by object;
   - conditional probes for correlated variables (mass vs Δv).
3. **Interventions** on `r_φ` activations (and on video world-model baselines):
   - probe-direction addition;
   - subspace replacement;
   - donor patching from a matched scene differing in one variable.
4. **Outcome scoring:** the **engine** counterfactual is the reference. For "mass × 2", run the engine with mass × 2,
   then compare the edited model's rollout to it with recovery R, ADE/FDE, and the fitted physical law (e.g. inferred μ
   from the edited rollout).
5. **Controls:**
   - random directions of matched norm;
   - edits of orthogonal variables;
   - off-target leakage (colour, other objects);
   - per-layer and per-step "writability" maps;
   - an independent readout (avoiding Alam's circularity).
6. **Faithfulness:** sufficiency (patching recovers the effect), necessity (ablating removes it), minimality (top-k
   dimensions), and agreement between decodability peaks and causal peaks (testing Esmati's dissociation).
7. **Distillation:** where messages are sparse, symbolic regression (Cranmer) on the residual. Test whether the
   recovered law (e.g. a Stribeck term) matches what physics-only identification found.

**Why this matters here:** the twin supplies an executable ground truth for every intervention. Pure video models
cannot do this. It is the strongest unique angle for a mechanistic-interpretability contribution.

---

## 7. Physics-engine integration strategy

| Regime | Primary | Reference / cross-check | Notes |
|---|---|---|---|
| Rigid + contact | MuJoCo (CPU) | Newton/MuJoCo-Warp (batched); dt-halving | Our known issue: MJX vs CPU differ by up to 6 cm; MJX gradients NaN at contact |
| Articulated | MuJoCo / Drake | Pinocchio for inverse dynamics | Stribeck friction, moving base (RBO-Dyn v2 lessons) |
| Elastic deformable | FEM (e.g. linear/neo-Hookean tet FEM) as **reference** | MPM (Warp) for large deformation | Compare the solvers on the same scene: a literature gap |
| Modal / vibration | Linear FEM eigen-analysis | Analytic beam theory | Low frequencies only from consumer video |
| Fluids / thermal | Not in scope for paper 1 | — | — |

**Interface:**
- A twin is exported as MJCF/URDF (rigid/articulated) or a tet mesh with material (FEM), plus the Gaussian binding
  file.
- Solvers run unchanged, so every prediction is replayable by third parties.

---

## 8. Experiments (progressive)

### Stage A: rigid and articulated (paper 1)

| ID | Experiment | Data | Ground truth | Primary metrics |
|---|---|---|---|---|
| A1 | Collisions at new speeds and angles | Own capture: ≥ 20 objects, multi-view phone + one RGB-D; launcher with known speed | Scale mass; marker or AprilTag tracking | Post-impact pose ADE/FDE; restitution error; momentum residual; penetration |
| A2 | Push / slide counterfactual | Physics 101 (ramp angles; licence pending) + own capture | Mass, friction (incline test) | Trajectory error at new angle; μ error |
| A3 | Articulated objects, new pull profiles | RBO (78 F/T sequences), Hoi! (if downloadable), own drawers | F/T, mocap (RBO) | q(t) nRMSE at 1 s; Stribeck parameter stability across sequences |
| A4 | Grasp slip under reduced grip | Own capture with a parallel gripper or hand + force sensor | Slip onset from markers | Slip AUROC; slip distance |
| A5 | Video world models vs executable twin, same conditioning | Physics-IQ solids subset; WorldBench-style real free fall/slide; own A1/A2 clips | Real continuations | Physics-IQ score; inferred g and μ; discard rate |
| A6 | Simulator-grounded interpretability | Residual GNN trained in A1–A4 | Engine counterfactuals | Recovery R, selectivity, faithfulness (§6.2) |

### Stage B: deformable (paper 2)

| ID | Experiment | Ground truth |
|---|---|---|
| B1 | Foam/rubber/silicone compression and recovery at new loads | Load cell or kitchen-scale indentation; ≥ 10 materials |
| B2 | Cantilever/beam deflection at new loads | Dial gauge; tensile or 3-point-bend E |
| B3 | Solver fidelity: MPM vs converged FEM on the same twins | FEM reference |

### Stage C: structural dynamics (paper 2 or 3)

| ID | Experiment | Ground truth |
|---|---|---|
| C1 | Modal frequencies and damping of beams/plates from 240 fps phone slow motion | Phone accelerometer, which is cheap and was already shown in the literature to work |
| C2 | Counterfactual: added mass or changed boundary condition → frequency shift | Measured |
| C3 | Buckling of thin columns under increasing load | Load cell; critical load |

**Common rules:**
- object-level dev/cal/test splits;
- sealed test;
- the pre-registered metrics above;
- every result reported with CIs;
- synthetic data (Newton/FEM + Blender) for correctness checks only, never as real validation.

---

## 9. Baselines and ablations

**Baselines:**
- **Video world models:** Cosmos-Predict, Wan 2.x I2V, V-JEPA 2-AC (for action-conditioned latent prediction where
  applicable).
- **Gaussian twins:** Embodied Gaussians (one-way, no system ID), PhysTwin (deformables), GIC/Vid2Sim (material).
- **Learned simulators:** FIGNet/GNS (with state), PGND (deformables).
- **System-identified engine only** (no residual).

**Ablations:**
- one-way vs two-way coupling;
- no residual / graph residual / non-graph residual;
- with vs without parameter uncertainty;
- with vs without measured scale;
- engine swap (solver sensitivity);
- diffusion hypotheses on/off for occluded geometry.

---

## 10. Realistic SIGGRAPH contribution statement (conditional on results)

> **MOSAIC-X** turns real video of manipulated objects into executable Gaussian twins whose appearance is bound to simulator state and whose physical parameters are identified through two-way image–physics coupling. On real performed interventions (new impacts, pushes, pulls and grasps), its predictions are physically consistent by construction and quantitatively more accurate than state-of-the-art video world models given the same observations. Because the twin contains an executable engine, we can audit learned components by intervention: we show which internal variables causally control predicted contact, mass and friction effects, verified against engine counterfactuals.

**What makes it graphics:**
- the representation: Gaussians bound to executable state, with two-way coupling;
- rendering counterfactuals and uncertainty from the same representation;
- an interactive "what-if" editor.

**What would sink it:**
- A1/A5 shows no advantage over video models on real counterfactuals;
- identified parameters do not match measurements;
- the residual destroys parameter meaning.

These are stated as falsification conditions in §12.

## 11. Research positioning (scientific overlap only; no adoption claims)

| Organisation | Verified public work | Overlap | Capability that would make the work relevant |
|---|---|---|---|
| Meta FAIR | V-JEPA 2-AC; Garrido 2025; Joseph et al. 2026 (physics interpretability in V-JEPA 2) | Action-conditioned prediction; physics probing | A real counterfactual benchmark where latent models can be compared; simulator-grounded causal tests of physics features |
| Waymo | World Model on Genie 3 (counterfactual replay, no metrics); SceneDiffuser and Waymax (kinematic, executable) | Counterfactual replay | Executable dynamics lifted from sensors with measured counterfactual accuracy. Their blog notes 3DGS breaks down off-route. |
| TRI | LBM (diffusion policy, Drake-based simulator evaluation, rigorous statistics); "WAM" only in job ads | Real-vs-sim evaluation methodology | Twins identified from video that serve as evaluation environments, with measured sim-to-real agreement |
| NVIDIA | DreamZero WAM; Cosmos; Newton/Warp | Physics engines, world foundation models | Benchmarks of WFM physics against executable twins |
| OpenAI | **Not investigated in this review** | — | No claim made |
| Anthropic | Interpretability methodology (causal interventions, feature analysis), from general knowledge; **no physical-world work verified here** | Methods | §6.2 applies causal-interpretability standards to physical world models, with an engine as ground truth |

---

## 12. Staged plan, compute and gates

| Stage | Content | Compute | Gate (must pass to continue) |
|---|---|---|---|
| 0c (reading, now) | Close the open items: OpenAI-relevant work; Hoi! download; Physics 101 licence; re-check quoted numbers in the primary PDFs | None | Novelty matrix §2.9 survives |
| 1 (laptop/CPU) | Twin export format, Gaussian binding, MuJoCo replay of RBO with identified Stribeck friction (v2 review pending) | CPU | Replay of a held-out real sequence beats the dataset URDF baseline |
| 2 (capture) | Own capture A1/A2/A4: ≥ 20 rigid objects, ≥ 6 articulated, measured mass and friction | Your time; no GPU | Data quality gate (sync, tracking error < 3 mm) |
| 3 (GPU) | Reconstruction, two-way identification, counterfactuals A1–A4 | ~200–400 GPU-h | A1/A2 counterfactual error vs measured; parameter error vs scale/incline |
| 4 (GPU) | A5 video-model comparison; residual GNN; A6 interpretability | ~200–300 GPU-h (video-model inference dominates) | Falsification criteria below |
| 5 | Paper 1 (SIGGRAPH Asia 2027 or CoRL/ICCV) | — | — |
| 6+ | Stage B/C deformable and structural | TBD | Separate approval |

**Falsification conditions for paper 1:**
- **(F1)** On real counterfactual tests, the executable twin is not more accurate than the best video world model given
  the same observations (paired CI over objects).
- **(F2)** Identified mass ratio, friction or restitution differ from measurements by more than the pre-registered
  tolerance on most objects.
- **(F3)** The graph residual does not beat both no-residual and a non-graph residual on held-out objects, **or** it
  raises constraint violations beyond tolerance.
- **(F4)** Interventions on internal variables fail to move rollouts toward engine counterfactuals more than random
  directions do.

Any one of these removes the corresponding claim. F1 and F2 together would end the paper.

---

### Main sources read for this document

All are arXiv IDs unless noted.

- **Video world-model physics:** 2501.09038, 2601.21282, 2504.02918, 2604.19092, 2411.02385, 2406.03520, 2503.06800,
  2501.03575, 2502.20694, 2412.11785, 2409.18964, 2509.20358.
- **Action-conditioned and WAM:** 2506.09985, 2502.11831, 2402.15391, 2310.06114, 2309.17080, 2503.20523,
  2412.12129, 2310.08710, 2507.05331, 2301.04104, 2602.15922; Genie 2/3 and Waymo World Model blogs; TRI job posting.
- **Physics Gaussians (rigid):** 2406.10788, 2504.03597, 2503.24009, 2602.00096, 2411.12789, 2412.17804, 2409.10161,
  2411.11839, 2504.15278, 2606.03479.
- **Deformable:** 2311.12198, 2404.13026, 2403.09434, 2501.18982, 2406.14927, 2303.05512, 2506.06440, 2406.01476,
  2411.17189, 2411.14423, 2611.34894, 2503.17973, 2605.30320.
- **Structural and generative:**
  - Visual Vibrometry TPAMI'17;
  - Image-Space Modal Bases, SIGGRAPH Asia'15;
  - 2104.02735, 1712.06566;
  - Sensors 22(23):9287;
  - 2512.16885, 2510.22213, 2309.07906, 2503.22677, 2405.20510, 2405.18515, 2408.13724.
- **GNN:** 2002.09405, 2010.03409, CoRL'22 PMLR v205 (Allen et al.), 2212.03574, 2405.14045, 2506.15680, 2410.18912,
  2509.12151, 2006.11287, 1802.04687, 2605.23845, 2510.21447.
- **Interpretability:** 2210.13382, 2309.00941, 2602.07050, 2606.09646, 2606.05328, 2611.24423, 2609.15980,
  2605.24322, 2611.41299.
