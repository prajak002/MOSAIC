# Real2Twin: public-dataset audit (for approval before implementation)

Date: 2026-12-10. Everything marked **[verified]** was checked against the actual files on the GPU box:
- Physics 101: the full 4.6 GB archive was downloaded and its listing and metadata read.
- Physion: one test HDF5 was streamed and its schema walked.
- MOVi: the bucket listing and `dataset_info.json` were read.
- IDPP: the Hugging Face repository listing was read and the real friction split downloaded.

Items marked **[docs]** come from the authors' README or paper and were not checked against files. Nothing here was inferred from a paper abstract alone.

## 1. Dataset audit

### 1.1 Physics 101 (MIT, Wu et al., BMVC 2016): the only multi-view real dataset of the four

| Item | Finding |
|---|---|
| Availability | **[verified]** Official download `phys101.csail.mit.edu/data/phys101_v1.0.tar` (4.6 GB) is live, and a copy is on the GPU box. |
| License | No license file in the archive. A Hugging Face mirror (`bitmind/dataset`) states MIT, but the original release carries no license; ask the authors before redistributing derivatives. |
| Real or synthetic | Real recordings. |
| Size | **[verified]** 3,038 trials × 5 synchronized videos = 15,190 videos:<br>- ramp 1,802 trials (4 settings: 10°/20° × cardbox/styrofoam landing);<br>- spring 206;<br>- fall 666 (5 surfaces);<br>- liquid 141;<br>- multi 223.<br>101 objects in 15 material classes. |
| Sensors | **[verified]** Per trial:<br>- `Camera_1` (front DSLR, 1920×1080, 29.97 fps);<br>- `Camera_2` (side DSLR);<br>- Kinect v2 RGB, depth and registered RGB-D (512×424, 30 fps).<br>The readme calls these "temporally aligned". |
| Clip length | **[verified]** Very short: about 1.0–1.2 s (28–35 frames) in the ramp and fall clips sampled. |
| Calibration | **None.** No intrinsics, extrinsics, timestamps or ramp pose files. Calibration would have to be estimated; see §4. |
| Segmentation, flow, trajectories | **None.** |
| Measured physics | **[verified]** Per-object mass (g) and volume (ml) for all 101 objects (`objects/mass`, `objects/vol`).<br>- **No** measured friction, restitution or spring constant.<br>- Ramp angle (10°/20°) and spring type (loose/tight) are known per setting. |
| Interactions | Sliding on an incline, then impact with a resting object (ramp, multi); free fall and bounce on 5 surfaces; spring extension; float or sink. |
| Splits and leakage | **No official split.** The same object appears across settings and trials, and the 5 views of one trial are the same event. Splits must be by object (held-out objects) and keep all views of a trial together. |
| Gaussian reconstruction | 3DGS of the moving object from 2 DSLR views plus 1 Kinect is under-constrained: the views are sparse and uncalibrated. A per-frame 2.5D Gaussian proxy from Kinect RGB-D is feasible. Object shape priors can come from the 101 object photos. |
| Physics evaluation | Real-world friction and mass-ratio inference can be tested **without fabricating labels**. Fit friction on one ramp angle and predict the trajectory on the other. In `ramp` and `multi`, the struck object's response depends on the mass ratio, and both masses are measured. |

### 1.2 IDPP / PhysVid (Oxford VGG, Zhan et al., CVPR 2026 workshop)

| Item | Finding |
|---|---|
| Availability | **[verified]** Hugging Face `Oliver-Ma/IDPP-Data` (~140 GB in total, mostly synthetic). Code at `github.com/xianzhengma/idpp`. |
| License | Hugging Face card says Apache-2.0; the paper says CC-BY-4.0. They disagree, so cite the card and note the discrepancy. |
| Real or synthetic | Mostly synthetic (Genesis; MPM for elasticity and viscosity). The real splits are small. |
| Real friction split | **[verified]**<br>- 103 files (70 test, 33 train), 1920×1080, 30 fps, 152 frames. About half are RGB videos and half segmentation-overlay videos.<br>- Objects and surfaces are split by identity: train is paper box, pencil box, wooden box; test is disk and LEGO. Surfaces are split the same way.<br>- Ground-truth μ was measured with a spring dynamometer; the paper reports a range of 0.105–0.544.<br>- **Pitfall:** the label file `bounce_analysis_results.json` stores friction under the key `gt_restitution`. |
| Real elasticity | **[docs]** Internet clips of dropped balls; restitution from tabulated or measured bounce heights. No control of camera or scale. |
| Real viscosity | **[docs]** 12 liquids; viscosity "obtained from online sources", not measured. This is a weak label. |
| Calibration and 3D | **None.** Single uncalibrated view, no depth, no 3D trajectories. |
| Gaussian reconstruction | Not supported; monocular with no depth or calibration. |
| Use | Best available **measured-friction real test**, but it is tiny (~50 real friction clips). Use it for evaluation only, never for fitting. |

### 1.3 Physion (Bear et al., NeurIPS 2021 Datasets & Benchmarks)

| Item | Finding |
|---|---|
| Availability | **[verified]** S3 bucket `physics-benchmarking-neurips2021-dataset`. Per-scenario archives (test / dynamics-train):<br>- Dominoes 39/41 GB; Support 73/84; Collide 35/34; Contain 77/78;<br>- Drop 43/41; Roll 44/42; Link 64/88; Drape 33/79.<br>Complete test set 380 GB; MP4-only core 270 MB. |
| License | **[verified]** Repository is MIT. The stimuli are generated with TDW (ThreeDWorld); check TDW asset terms for redistribution. |
| Real or synthetic | Synthetic: TDW, Unity / PhysX. |
| Size | **[docs]** 8 scenarios × 2,000 dynamics-training trials; 150–200 test trials per scenario. |
| Annotations | **[verified]** On a Collide test HDF5 (150 frames, 512×512):<br>- per frame: camera and projection matrices; RGB, depth, `_id` segmentation, optical flow, normals;<br>- per object and frame: positions, quaternions, velocities, angular velocities, and bounding-box points;<br>- per frame: object–object and object–environment collisions with contact points and relative velocity;<br>- static: **triangle meshes per object**, scale, mass, static and dynamic friction, bounciness, push force, push position and time, seed. |
| Caveats | **[verified]**<br>- `mass`, `friction` and `bounciness` have 3 entries while there are 5 objects; the mapping to object IDs must be checked per trial.<br>- A list of glitchy test stimuli is published; exclude it.<br>- Engine mismatch: PhysX ground truth versus our MuJoCo reconstruction, so engine agreement has to be measured. |
| Interactions | Dominoes, support, collide, contain, drop, roll, link (chains), drape (cloth: not rigid, so out of scope for MOSAIC now). |
| Splits and leakage | Official dynamics-train / readout-train / test. Trials are drawn from the same generator families, so add a held-out-object or held-out-scenario evaluation. |
| Gaussian reconstruction | Supported: known per-frame cameras, depth, segmentation and GT meshes allow Gaussian scenes with exact body identity. |
| Use | **Best synthetic ground truth for the full chain:** reconstruction, body identity, parameter inference, physics re-simulation, prediction and contact events. |

### 1.4 Kubric MOVi (Greff et al., CVPR 2022)

| Item | Finding |
|---|---|
| Availability | **[verified]** GCS `kubric-public/tfds/movi_{a..f}/{128x128,256x256}/1.0.0` (MOVi-F also at 512×512). |
| License | Kubric code is Apache-2.0. **No explicit dataset license found** in the bucket or README; treat as research-use and cite. |
| Real or synthetic | Synthetic: PyBullet physics, Blender rendering. |
| Size | **[verified]** 256×256 train/validation/test counts and sizes:<br>- MOVi-A 9,703 / 250 / –, 233 GB;<br>- MOVi-C 9,737 / 250 / 999, 284 GB;<br>- MOVi-E 9,749 / 250 / 999, 308 GB;<br>- MOVi-F 5,737 / 147 / –, 164 GB. |
| Annotations | **[docs]** 24 frames at 12 fps (2 s):<br>- camera intrinsics and per-frame pose;<br>- depth, forward and backward flow, normals, object coordinates, segmentation;<br>- per instance: mass, friction, restitution, 3D positions, quaternions and velocities;<br>- collision events with position, normal and force. |
| Physical variety | **[docs]** Weak. MOVi-A/B use two material presets (metal μ 0.4, e 0.3; rubber μ 0.8, e 0.7). MOVi-C and later use **one** shared value for all objects. Parameter inference beyond a binary material label is not meaningful. |
| Temporal resolution | 12 fps is too coarse to time contact events precisely. |
| Gaussian reconstruction | Supported: known cameras, depth and segmentation. MOVi-E/F add camera motion. |
| Use | Reconstruction and tracking validation (Gaussians, body identity, poses) with exact ground truth. **Not** a physical-parameter benchmark. |

## 2. Dataset-to-capability matrix

Legend:
- ✔ supported by verified annotations;
- ◐ possible, but needs estimation that must be validated;
- ✘ not supported.

| Capability | Physics 101 | IDPP real | Physion | MOVi |
|---|---|---|---|---|
| Real-world data | ✔ | ✔ | ✘ | ✘ |
| Camera calibration | ◐ (estimate) | ✘ | ✔ | ✔ |
| Multi-view | ◐ (3 uncalibrated views) | ✘ | ✘ (1 camera) | ✘ (1 camera) |
| Depth | ◐ (Kinect depth is an 8-bit lossy H.264 video with an unknown mapping: relative only; corrected in P0) | ✘ | ◐ (stored, but the encoding failed numerical verification in P0) | ✔ |
| Segmentation | ◐ (SAM 2) | ✔ (overlay videos) | ✔ | ✔ |
| Optical flow | ◐ (estimate) | ◐ | ✔ | ✔ |
| 3D object trajectories | ◐ (RGB-D tracking) | ✘ | ✔ | ✔ |
| Object geometry | ◐ (photos only) | ✘ | ✔ (meshes) | ✔ (asset IDs) |
| Measured mass | ✔ | ✘ | ✔ | ✔ |
| Measured friction | ✘ (infer and cross-validate) | ✔ | ✔ | ◐ (2 presets or 1 value) |
| Restitution | ✘ | ◐ (elasticity split) | ✔ | ◐ |
| Contact events | ◐ (estimate) | ✘ | ✔ | ✔ |
| Gaussian reconstruction | ◐ (2.5D) | ✘ | ✔ | ✔ |
| Physics-engine re-simulation | ◐ | ◐ (1-D slide model) | ✔ | ✔ |
| Rigid sliding and collision | ✔ | ✔ | ✔ | ✔ (tossing) |
| Articulated | ✘ | ✘ | ◐ (Link) | ✘ |
| Deformable or fluid | ✘ (liquid has no labels) | ◐ (viscosity, weak labels) | ◐ (Drape) | ✘ |
| Fracture | ✘ | ✘ | ✘ | ✘ |

No dataset among the four supports fracture. The glass-fracture milestone cannot be met from these sources.

## 3. Recommended benchmarks

**Primary synthetic: Physion, rigid scenarios** (Collide, Drop, Roll, Dominoes, Support).
- It is the only one with the full chain of ground truth: cameras, depth, segmentation, meshes, 3D state, mass, friction, restitution, pushes and contacts.
- It lets every pipeline stage be scored against exact truth.

**Primary real: Physics 101, ramp and multi** (2,025 trials).
- Real, multi-sensor, with measured mass.
- Physics is validated by **cross-setting prediction**: infer friction and the mass ratio from held-out-angle trials, and never score on the trials used to fit.

**Secondary real: IDPP real friction split.**
- Measured μ; evaluation only, because it is too small to train on.

**Secondary synthetic: MOVi-A, then MOVi-E.**
- For reconstruction and tracking accuracy only, plus the camera-motion stress test.

**Rule:** real-world agreement and synthetic ground-truth accuracy are reported as separate tables and never averaged together.

## 4. Implementation plan (after approval)

Stages run on the GPU box. Each stage has a pass gate before the next one starts.

**P0. Data layer and manifests (1–2 days).**
- Loaders that convert each dataset to one per-trial schema: frames, cameras (or `null`), depth, masks, per-object state, physics labels (or `null`).
- Each loader records a `source` (measured / simulated / estimated) and a provenance field.
- A missing annotation stays `null`; nothing is filled in.
- Gate: round-trip tests against the raw files, and the Physion mass/friction-to-object mapping resolved.

**P1. Calibration for Physics 101 (2–3 days).**
- Intrinsics from the Kinect v2 RGB-D registration and DSLR EXIF if present; otherwise self-calibration from the table plane and the ramp angle (10°/20° are known).
- Extrinsics by registering Kinect depth to the DSLR views.
- Gate: reprojection error under 2 px, and the ramp angle recovered within ±1° of the known value.

**P2. Segmentation and tracking.**
- SAM 2 masks, CoTracker-style point tracks, and object pose from RGB-D. Use FoundationPose only where a mesh exists (Physion meshes; Physics 101 has none).
- Gate on Physion and MOVi: mask IoU and 3D trajectory error against ground truth.

**P3. Gaussian scene and body proxies.**
- gsplat scene; Gaussians bound to tracked bodies; a collision proxy (box, convex hull or GT mesh) linked to its Gaussians by object ID.
- Gate: Chamfer distance of the proxy against the GT mesh on Physion.

**P4. Physics reconstruction and system identification.**
- MuJoCo scene with the measured initial state; fit friction, mass ratio and restitution.
- Report Cramér–Rao bounds and profile likelihoods, as in slice 2, per parameter and per trial.
- Gate on Physion: recovered parameters against ground truth. Engine-agreement study: PhysX ground truth versus MuJoCo re-simulation with true parameters.

**P5. MOSAIC prediction.**
- Train on Physion dynamics-train plus synthetic MuJoCo twins.
- Evaluate on: Physion test (synthetic); Physics 101 held-out objects and held-out angles (real); IDPP real friction (real).

**P6. Evaluation dashboard.**
- Synchronized panels for real or ground truth, physics simulation, and MOSAIC.
- Trajectory and contact overlays, error heatmaps, and parameter tables.

**Baselines:**
- Reconstruction: gsplat 3DGS, 4DGS.
- Tracking: SAM 2 + CoTracker.
- Physical inference: IDPP oracle and readout; a Galileo-style simulate-and-fit using MuJoCo.
- Prediction: the Physion baselines; MOSAIC E1–E8.

## 5. Storage and remote GPU compute

| Item | Storage | Compute (one RTX 5090) |
|---|---|---|
| Physics 101 (full, on box) | 4.6 GB raw, ~60 GB decoded frames | SAM 2 + tracking for ~0.5 M frames: about 5–8 GPU-h |
| IDPP real friction | 0.3 GB (on box) | Negligible |
| Physion, 5 rigid scenarios, test + dynamics-train | ~480 GB | Gaussian fitting at ~2 min per trial × ~1,000 test trials: about 35 GPU-h. MuJoCo re-sim and system ID are CPU-bound, minutes in total. |
| MOVi-A + MOVi-E at 256² (or a 1,000-scene shard subset) | 541 GB (or ~50 GB subset) | Reconstruction validation: about 10 GPU-h on the subset |
| MOSAIC training (as in slice 2) | Small | About 1.5 GPU-h per model and seed; 8 models × 3 seeds is about 36 GPU-h |

**Infrastructure blocker:**
- The current box has a **100 GB disk (78 GB free)**, two RTX 5090s and a CPU quota of about 61 cores.
- Physion's rigid subset alone needs ~480 GB. The plan needs a larger volume, about 1 TB of network or object storage, or streamed per-scenario processing that keeps only derived Gaussians, poses and labels.
- Total compute for P0–P5 is roughly 90–120 GPU-hours, about 2–3 days on the current 2× 5090 box.
