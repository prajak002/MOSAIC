# RBO-Dyn: architecture and pre-registered gates (MOSAIC-3D)

Status: written 2026-12-11, **before** any identification, training or held-out evaluation. Gate 0 code exists;
everything below Gate 0 is a design. The thresholds in section 5 are frozen now. Any later change will be logged in
section 8 with its reason, as was done for the Gate 0 sign check.

## 1. Isolation from existing MOSAIC

- All new code lives in `mosaic/mosaic3d/`, and remote outputs in `/workspace/mosaic3d/`.
- Nothing in `slice1/`, `slice2/`, `scene3/`, their checkpoints or `paper/` is imported, modified or re-run.
- From MOSAIC, the module re-uses only the *ideas*:
  - an explicit simulator pathway;
  - a bounded learned residual;
  - soft part assignment of Gaussians;
  - Fisher-based identifiability analysis.

## 2. Data path

| Stage | File | Content |
|---|---|---|
| Loader | `rbo.py` | Header-stamp clocks; mocap SE(3) per marker; URDF joints; wrench; camera intrinsics, camera pose and frame times |
| Gate 0 | `gate0.py` | Integrity checks; wrench → world → generalized force; per-sample classes; per-sequence usability |
| Structure | `structure.py` | Part segmentation and joint type/axis from tracks (Gate 2) |
| Reconstruction | `recon.py` | Gaussians from the RGB-D frames and known camera poses (Gate 1) |
| Identification | `sysid.py` | Per-joint parameters with Fisher/CRB uncertainty and profile likelihood (Gate 3) |
| Simulator | `sim.py` | MuJoCo model compiled from the URDF and meshes; the measured wrench applied explicitly |
| Model | `model3d.py` | MOSAIC-3D (section 4) |
| Evaluation | `eval.py` | Held-out force-replay prediction, metrics, bootstrap CIs, gates (Gate 4) |
| Video | `video.py` | Synchronized real RGB / MuJoCo / MOSAIC-3D renders (Gate 5) |

Frames:
- All quantities live in the mocap world frame (`/map`).
- Applied wrench: `F_obj = −R_world←meas · (F_sensor − bias − R_meas←world · m_tool · g)`.
  - The measurement frame is `ftSensor marker ∘ ft_frame ∘ ft_frame2` (from `ftSensor.urdf`).
  - The torque gets the matching tool centre-of-mass correction.
- Generalized force on joint *j*, with axis **a** and origin **o** in the world frame:
  - revolute: `τ = a · ((p_meas − o) × F + M)`;
  - prismatic: `τ = a · F`.

  This needs no assumption about the exact contact point, because the full wrench passes through the sensor.

## 3. Physical model (what is identified, what is not)

Per actuated joint:

`I_eff · q̈ = τ_applied − b · q̇ − f_c · tanh(q̇/ε) − τ_g(q) + τ_0`

| Term | Meaning | Status |
|---|---|---|
| `I_eff` | Effective inertia (or mass, for prismatic joints) | Identified |
| `b` | Viscous damping | Identified |
| `f_c` | Coulomb friction (`ε = 0.02`, fixed) | Identified |
| `τ_g` | Gravity torque | Only if the joint axis is tilted more than 20° from vertical. Identified as `m·r_c`, never split into mass and lever. |
| `τ_0` | Constant offset | Identified, but **reported as a nuisance term** (spring, latch, residual bias), not as a physical claim |

Not identified, and never claimed:
- link masses separately from inertia;
- material properties;
- contact with the table;
- stiction or detent profiles beyond the constant offset;
- anything about floating-base dynamics.

**Data used for identification:**
- *Included:* `tool_driven` samples, plus `coasting_consistent` samples. For coasting samples the applied force is the
  measured (near-zero) force: they count as data, not as a free assumption that the force was zero.
- *Excluded from fitting, but kept, counted and evaluated separately:*
  - `unexplained_acceleration`: possible unmeasured hand contact;
  - `force_without_contact`: possible registration error.

## 4. Models compared (all receive the same measured force sequence)

| ID | Model | Physics | Learned |
|---|---|---|---|
| B1 | No-physics learned dynamics: GRU(q, q̇, τ history) → q̈ | — | Everything, trained on the same identification sequences |
| B2 | Simulator, nominal parameters | MuJoCo from the URDF. Inertia from the meshes at a stated density (700 kg/m³, a fixed assumption). b = f_c = τ_0 = 0. | — |
| B3 | Simulator, identified parameters | MuJoCo with the identified `I_eff, b, f_c, τ_g, τ_0` | — |
| B4 | **MOSAIC-3D** | B3's simulator step **plus** a learned residual, bounded and penalized, as in MOSAIC | Residual GRU over (state, τ, simulator error history) |

- **Force pathway (B2–B4):** the measured wrench enters MuJoCo through `xfrc_applied` on the child body at `p_meas`
  (equivalently, through `qfrc_applied = τ` for 1-DoF fixed-base joints). It is logged per step. It is **never embedded**
  in a learned action code.
- **Residual and parameters (B4):** the residual sees the force only as an input. Its magnitude is reported per
  sequence. If it does most of the work, B4 counts as a learned model, not as evidence for physics.
- **Visual layer (B4):**
  - Gate 1 Gaussians are attached to parts by soft assignment, then moved by forward kinematics of the predicted
    joint state and the measured base pose. That gives MOSAIC-3D rendered predictions.
  - Visual metrics are reported but **never** used as evidence of physical accuracy.

## 5. Splits and pre-registered gates

**Splits:**
- Per object, leave-one-sequence-out (LOSO) over the sequences that Gate 0 marks `gate3_4_dynamics`.
- The held-out sequence is never used for identification, residual training, hyperparameter choice or normalization.
- Hyperparameters are chosen by nested LOSO on the training sequences only.

**Gates:**
- **Gate 0: data.**
  - *Per sequence:* clock gaps ≤ 50 ms; all markers present; frozen mocap ≤ 0.25 s; URDF–mocap error ≤ 5 mm and
    3° (median); force sign check (I > 0, b ≥ 0); unexplained-motion fraction ≤ 20%. Index-flagged sequences are
    quarantined by flag type.
  - *Overall:* passes if ≥ 3 objects have ≥ 4 sequences usable for dynamics.
- **Gate 1: reconstruction.** Part poses estimated from RGB-D (Gaussians plus tracking), compared against mocap on
  clean sequences: median ≤ 10 mm and ≤ 5° per part. Camera-flagged sequences are excluded.
- **Gate 2: structure.** From the estimated tracks:
  - joint type correct on 100% of fixed-base objects;
  - axis direction error ≤ 5°;
  - axis line distance ≤ 10 mm (revolute) against the URDF;
  - joint-state RMSE ≤ 3° or ≤ 5 mm against mocap.
- **Gate 3: identification.** Per joint, the LOSO fold estimates of `I_eff` and `b` must have a coefficient of
  variation ≤ 30%, and `I_eff` must have a finite CRB with relative standard deviation ≤ 25%. Parameters failing this
  are reported as **unidentifiable** and frozen at nominal values in B3/B4. There is no ground truth for the
  parameters; Gate 3 tests only consistency.
- **Gate 4: held-out prediction (primary).**
  - *Protocol:* windowed open-loop force replay. Initialize from mocap (q, q̇), replay the measured τ for H seconds,
    with H ∈ {0.5, 1, 2} s and windows starting every 0.25 s. Report the joint-state RMSE.
  - *Pass:* at H = 1 s, the per-sequence paired difference RMSE(B1) − RMSE(B4) and RMSE(B2) − RMSE(B4) both have a
    95% bootstrap CI above 0. That is pooled over held-out sequences of all objects, with resampling by sequence.
  - *Also required:* B3 beats B2 in the same way (identification helps).
  - *Reported, not gated:* full-sequence open-loop error; final-state error; part-pose error (mm/°) through forward
    kinematics; error split by sample class.
- **Gate 5: video.** Synchronized real / B3 / B4 renders for every held-out sequence of the gate-4 objects, using
  identical camera intrinsics and mocap camera poses. Image metrics (PSNR/LPIPS on object masks) are reported only.

Only after Gate 4 passes are HOI4D and BEHAVE introduced, for Gates 1–2 (visual diversity and structure discovery).
They are never used for dynamics claims.

## 6. Scope limits

- Joints are only 1-DoF prismatic or revolute, from RBO.
- First pass: fixed-base objects, plus floating-base sequences whose base stays put (≤ 10 mm, ≤ 3°). Floating-base
  sequences that move are used for Gates 1–2 only.
- Not covered:
  - free-body dynamics;
  - contact with the table;
  - deformables, fluids or fracture;
  - material properties.

  The paper will state these limits explicitly.

## 7. Compute

- **CPU (GPU box):** Gate 0 (seconds per sequence); identification (minutes).
- **1 GPU:** B1 and the B4 residual (small GRUs, minutes to hours per fold).
- **1–2 GPUs, about a day:** Gate 1 Gaussians, about 270 frames per sequence.
- **GPU (EGL):** Gate 5 renders.
- **No expensive training before Gate 0 passes.**

## 8. Change log

- **2026-12-11, pilot `microwave01`, before the full Gate 0 run.**
  - *Sign check:* the original test (tool-driven power > 0 in ≥ 70% of samples) was replaced by the physical sign check
    (fitted I > 0, b ≥ 0). Reason: a person legitimately brakes the part, so negative power is not an error.
  - *Sign convention:* the measured wrench is the reaction on the tool, so applied = −measured. Raw sign:
    I = −0.062 kg·m², b = −0.13. Negated: I = +0.062, b = +0.13, f_c = +0.04.
  - *Free-air threshold:* lowered from 10 cm to 5 cm, so that bias and gravity can be fitted when the tool approaches
    quickly.

- **2026-12-11, full Gate 0 runs 1 and 2: Gate 0 FAILS.**
  - Run 2 counts: 2/78 usable, all microwave.
  - Bug fixes only, no criteria changed: incomplete mocap rows are dropped and counted; the tripod archive (gzip
    mislabelled as `.tar`) is now fetched.
  - Diagnostics `diag_lag.py` and `diag_fk.py` show the failures are real:
    - Stribeck-like friction on the prismatic joints;
    - unidentifiable small joints;
    - URDF geometry errors;
    - base motion in 48/76 sequences.
  - See `GATE0_RESULTS.md`. Nothing downstream (Gates 1–5) is started. Any v2 requires a fresh pre-registration.
