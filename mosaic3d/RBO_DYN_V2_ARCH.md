# RBO-Dyn v2: architecture (post-Gate-0 redesign)

**Status: PROPOSED, not frozen.**
- Written 2026-12-11, after the Gate 0 failure, and before any v2 code, fit or evaluation.
- It is frozen together with `RBO_DYN_V2_PROTOCOL.md` when the user approves both. The sha256 of the two files is
  then recorded in §8 and checked by every v2 evaluation script.
- No training or evaluation runs before the freeze.

## 0. Provenance: four things kept distinct

| | Document | Status |
|---|---|---|
| A. Original pre-registered design | `RBO_DYN_ARCH.md` §1–7 | Frozen 2026-12-11. **Not edited.** It remains the record of what was planned. |
| B. Original Gate 0 failure | `GATE0_RESULTS.md`, `results/gate0_summary*.json` | Final. 2/78 sequences usable, FAIL under the original criteria. **Not reinterpreted.** v2 does not "pass Gate 0". It is a different study. |
| C. Post-Gate-0 architectural changes | This file, §2 | Each change is tied to the Gate 0 evidence that motivated it |
| D. New acceptance criteria and rationale | `RBO_DYN_V2_PROTOCOL.md` | Frozen on approval |

**Disclosure that must appear in any paper.**
- The v2 model families (moving base, velocity-weakening friction, mocap joint calibration) were chosen **after**
  Gate 0 diagnostics had been computed on all 78 F/T sequences. That includes the sequences that will now be held out.
- Those diagnostics fitted a 4-parameter equation per sequence and refitted joint values per frame. No v2 parameter
  values, hyperparameters or predictions have touched any sequence.
- So the held-out test is clean for parameters and predictions, but **not** for the choice of model family. That is a
  stated limitation, not hidden.

## 1. Question

Given only:
- measured contact forces (the F/T wrench);
- the measured base motion;
- an initial state;

does MOSAIC predict **unseen** articulated-part motion better than:
- a no-physics learned model, and
- a conventional physics-engine model?

Evaluation is per object, on sequences never used for calibration, identification, training or model selection.

## 2. Post-Gate-0 changes (C), each with its evidence

| # | v1 assumption | Gate 0 evidence | v2 change |
|---|---|---|---|
| C1 | Fixed base; moving-base sequences excluded from dynamics | 48/76 sequences: the base moves > 10 mm or 3°, up to 236 mm / 91° | **Moving base.** The base pose is a measured, time-varying 6-DoF input (§3.1) |
| C2 | Dataset URDF joint geometry is correct to 5 mm / 3° | 52 URDF mismatches. Refitting q per frame does not reduce them, so the geometry is wrong, not the joint states. Six markers are flipped by 180° | **Joint calibration from mocap**, on a separate calibration split (§3.2). The URDF is used only as an initial guess and for reporting. |
| C3 | Friction: `b·q̇ + f_c·tanh(q̇/ε)`, requiring b ≥ 0 | Prismatic joints: f_c > 0 in 32/32 fits and b < 0 in 25/32, at R² 0.6–0.9. That is velocity weakening. Rejecting b < 0 was right, but the model family was wrong. | **Stribeck friction with sign constraints** (§3.3). Velocity weakening comes from the Stribeck term. Damping stays ≥ 0. |
| C4 | One parameter set, identified for every joint | Small joints have I ≈ 1e-3 kg·m², R² ≈ 0.1, and the sign of I is random | **Per-joint identifiability ladder** (§3.4). Parameters the data cannot support are not estimated. They are reported as unidentifiable, and the model falls back to a simpler family. |
| C5 | v1 B4 residual input included "simulator error history" | (Design review, not data) In open-loop replay no measured state exists after t₀, so that input would leak test data | The residual sees only the model's own state and the inputs (§4) |
| C6 | Inertia as a free `I_eff` per joint | With a moving base, gravity and base-acceleration torques need the child link's mass and COM, not only `I_eff` | **One mass scale per moving link** on the mesh-derived inertia (§3.1). This keeps `I_eff`, gravity and base coupling consistent. |

## 3. Physical model (MOSAIC physics pathway)

### 3.1 Moving-base articulated dynamics

**Why the base is an input, not a predicted state.**
- The base is moved by a person's hand, whose force is **not measured**. The F/T sensor is only on the tool.
- Base motion therefore cannot be predicted from the measured forces. Claiming to predict it would be dishonest.
- So the base pose `T_b(t) ∈ SE(3)` is tracked as a 6-DoF state, but it is **driven kinematically by mocap**. That is
  the same treatment as any measured exogenous input.
- What is predicted is the joint state `q(t), q̇(t)` of the articulated part(s).

**Equations of motion** for the joints q of a kinematic tree on a moving base:

`M(q;θ) q̈ = τ_F + τ_grav(q, R_b; θ) + τ_base(q, q̇, T_b, Ṫ_b, T̈_b; θ) − f(q̇; θ_f) + τ_0`

- `τ_F`: the generalized force of the measured wrench.
  - Revolute: `a·((p_meas − o) × F + M)`; prismatic: `a·F`.
  - The axis **a** and origin **o** come from the calibrated joint (§3.2), mapped to the world through `T_b(t)`.
  - Wrench chain and sign are as in v1. The sign was verified in the Gate 0 pilot.
- `τ_base`: the fictitious forces caused by base acceleration and rotation. MuJoCo computes these exactly when the base
  is a mocap-driven body. Base velocity and acceleration come from mocap with a fixed Savitzky–Golay filter. The window
  is chosen on calibration data only.
- `τ_grav`: gravity in the world frame. It varies with base orientation, so it matters even for vertical-axis joints.
- Child-link inertia:
  - the inertia tensor and COM come from the part mesh at uniform density, placed rigidly on the child marker by the
    dataset's mesh pose;
  - a single **mass scale** `s_k` per moving link is identified (a log-parameter, prior s = 1 at 700 kg/m³);
  - `I_eff`, gravity torque and base coupling all follow from `s_k`.
- `τ_0`: a constant offset, reported as a **nuisance** term, not a physical claim.

**Simulator (MuJoCo).**
- Built from the calibrated kinematics: base = mocap body; each joint = the calibrated axis and origin; links =
  meshes with scaled inertia.
- The wrench enters through `xfrc_applied` at `p_meas` on the contacted link. Friction (§3.3) enters through
  `qfrc_passive` / `qfrc_applied`.
- Timestep 1 ms, implicit integrator; the dt sensitivity is reported.
- There is no table contact and no free-body dynamics.

**Fast twin.**
- A NumPy/Torch reimplementation of the same equations, used for identification sweeps.
- It must match MuJoCo before use: gate **V1** in the protocol.

### 3.2 Joint calibration from mocap

Per object and **per marker-configuration date** (markers were re-mounted between dates):
- On the **calibration split** only, the joint is fitted from the relative motion of child marker against base marker.
  - Revolute: an axis line (direction + point). Prismatic: an axis direction.
  - Fixed per date: the child-marker offset and the joint zero.
  - The fit is a robust least squares over all frames.
- Uncertainty is estimated by bootstrap over calibration frames (blocks of 1 s).
- The output is a fixed **observation operator** `q = h(T_b, T_child)` and a calibrated kinematic model.
  - Applying `h` to held-out mocap is **measurement**, not tuning: it defines the evaluation target. Nothing in `h` is
    fitted on held-out data.
- Chains (folding rule `j_0_1 → j_1_2`) are calibrated jointly.

### 3.3 Friction (per joint)

`f(q̇) = [f_c + (f_s − f_c)·exp(−(q̇/v_s)²)]·tanh(q̇/ε) + b·q̇`

Constraints:
- `f_s ≥ f_c ≥ 0`;
- `b ≥ 0`;
- `v_s ∈ [0.005, 0.5]` (m/s or rad/s);
- `ε = 0.01` (fixed).

This is the standard Stribeck/Armstrong-Hélouvry form. Velocity weakening (static > kinetic friction) is represented
by `f_s > f_c`, never by negative damping, so the model stays dissipative.

Nested families:
- **F0** = {b}
- **F1** = {f_c, b}
- **F2** = {f_c, f_s, v_s, b}

### 3.4 Identification and identifiability (per joint)

**Data:**
- The **identification split** only. Samples are `tool_driven` plus `coasting_consistent`, using the Gate 0 classes
  recomputed with calibrated kinematics.
- `unexplained_acceleration` and `force_without_contact` samples are excluded from fitting, but counted and reported.

**Parameters:** `θ = {log s_k, friction family F*, τ_0}`.

**Fitting, two stages:**
1. Equation error: weighted least squares on smoothed q̇ and q̈. Used for initialization.
2. Output error: minimize multi-window open-loop simulation error, 1 s windows. Optimizer: CMA-ES plus Nelder–Mead
   polish, with ≤ 7 parameters.

**Uncertainty:**
- the Fisher information from the output-error Jacobian gives a CRB (relative std);
- a profile likelihood gives a 95% interval;
- the leave-one-ID-sequence-out spread gives a coefficient of variation.

**Identifiability ladder.**
- Start at F2 with a free `s`.
- A parameter is **identifiable** if all three hold:
  - CRB relative std ≤ 25%;
  - profile interval bounded on both sides;
  - leave-one-out CV ≤ 30%. If there is only one ID sequence, its 1 s blocks are used instead, and this is flagged.
- If the Stribeck triple is not identifiable, drop to F1. If f_c is not, drop to F0.
- If `s` is not identifiable, fix it at the prior s = 1 and label it **"mesh-nominal, unidentified"**.
- The ladder is applied automatically and the decision per parameter is reported. No manual overrides.

**Prior:** there is no ground truth for any parameter. Identification is judged only by consistency and by held-out
prediction.

## 4. Models compared

Every model receives identical inputs:
- the initial state `(q, q̇)(t₀)` from calibrated mocap;
- the measured wrench sequence;
- the measured base pose sequence.

| ID | Model | Physics | Fitted on (ID split only) |
|---|---|---|---|
| B0 | Constant velocity, decaying to rest (τ = 0.3 s) | — | τ chosen on ID |
| B1 | **No-physics learned:** GRU(q, q̇, τ_F, base-frame wrench, base velocity and acceleration features, joint type, object embedding) → q̈ | — | All ID sequences, pooled over objects |
| B2a | **Conventional engine, nominal:** MuJoCo with calibrated kinematics, mesh inertia at 700 kg/m³, fixed base taken at t₀ (the conventional assumption), no friction | Yes | — |
| B2b | **Conventional engine, identified:** as B2a, plus MuJoCo's standard joint `damping` and `frictionloss` (= F1), plus `s` identified with the same machinery as B3 | Yes | ID |
| B3 | **MOSAIC physics:** moving base (§3.1), friction by ladder (§3.3–3.4), mass scale | Yes | ID |
| B4 | **MOSAIC (hybrid):** B3 plus a bounded learned residual acceleration, `\|Δq̈\| ≤ κ·σ_q̈(ID)`, with an L2 penalty | Yes | ID |

**Ablations (reported, not gated):**
- A1 = B3 with the base frozen at t₀: does modelling the moving base help?
- A2 = B3 forced to F1: does Stribeck friction help?
- A3 = B4 with the residual set to zero at test time (equals B3; a sanity check).

**Residual-dominance rule.**
- If the residual's RMS acceleration is more than 50% of B4's total RMS predicted acceleration on the ID split, then B4
  is reported as a **learned** model.
- Any B4 win then counts as evidence for learning, not for physics.

## 5. What is out of scope (stated in the paper)

- Predicting the motion of the base, which is driven by an unmeasured hand.
- Free bodies.
- Contact with the table.
- Deformables.
- Material properties.
- Any parameter labelled unidentifiable.
- RBO objects or dates without a calibration sequence.

Visual layers (Gaussians and video, v1 Gates 1/5) are deferred and unchanged. They are never evidence of physical
accuracy.

## 6. Code layout (all new, in `mosaic/mosaic3d/v2/`)

Existing files stay as they are: `rbo.py` and `gate0.py` are imported read-only, and slice 1, slice 2, scene 3 and the
paper are not touched.

| File | Role |
|---|---|
| `splits.py` | Builds `splits_v2.json` from the D1 integrity flags (protocol §2) with a fixed seed. Writes the protocol hash into it. |
| `sealed.py` | Loader wrapper. Refuses `test` sequences unless `RBO_V2_EVAL=1` and the frozen hash matches. Every access is logged to `logs/test_access.log`. |
| `calib.py` | §3.2 |
| `dyn.py` | MuJoCo builder for a moving base, plus the fast twin (§3.1) |
| `friction.py` | §3.3 |
| `ident.py` | §3.4 |
| `baselines.py` | B0, B1, B2a, B2b |
| `hybrid.py` | B4 residual |
| `evaluate.py` | Protocol §4–5: windows, metrics, bootstrap, gate verdicts |
| `report.py` | Per-object tables and figures |

## 7. Compute and effort estimates

| Step | Work (agent days) | Compute |
|---|---|---|
| D1 integrity + `splits.py` + `sealed.py` | 0.5 | Laptop CPU, minutes |
| `calib.py` + gate G1 | 1–1.5 | Laptop CPU, minutes |
| `dyn.py` + fast twin + gate V1 (twin vs MuJoCo) + V2 (synthetic recovery) | 2 | Laptop CPU, about 1 h |
| `ident.py` + ladder + gate G2 | 2 | CPU, 1–3 h. The laptop works; a CPU box is faster. |
| B0/B2a/B2b, and B1 GRU with nested CV | 1.5 | CPU: about 40 ID sequences × ~1,000 steps is small. No GPU needed. |
| B4 residual with nested CV | 1–1.5 | CPU, hours |
| Single sealed test evaluation + report | 1 | CPU, < 1 h |
| **Total** | **about 9–11 agent-days** across sessions | **No GPU.** The vast.ai box stays stopped until the deferred visual gates. |

Data needed locally: the CSV streams (652 MB) and the object models (154 MB) for the 78 F/T sequences, plus the CSVs
of the same-date non-F/T calibration sequences for ikeasmall and cabinet (to be fetched; CSV only).

## 8. Freeze record

| Date | Event | sha256 (ARCH, PROTOCOL) |
|---|---|---|
| (pending) | User approval → frozen | — |
