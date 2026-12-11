# Real2Twin audit: RBO, HOI4D and BEHAVE (2026-12-11)

Goal: show MOSAIC working on real objects recorded in real environments, with physical predictions checked against ground
truth, not only visual reconstruction.

Sources:
- **RBO:** the paper (IJRR, arXiv 1806.06465) and the project page. Also the Zenodo record 1036660, from which one
  force/torque sequence (`microwave01`) was downloaded and inspected on the GPU box.
- **HOI4D and BEHAVE:** the project pages, the arXiv papers (read in part) and the GitHub READMEs. No data was downloaded.
  The BEHAVE supplementary PDF was too large to fetch.

## 1. Verdict

| | RBO | HOI4D | BEHAVE |
|---|---|---|---|
| Real recordings | 358 RGB-D sequences, 14 articulated objects | 4,000 egocentric RGB-D sequences, 800 instances, 16 categories | 321 sequences, 20 objects, 8 subjects, 5 rooms |
| Ground truth for motion | **Motion capture**, 100 Hz, sub-mm marker accuracy. Rigid-part poses and joint states. | Manual 9-D boxes every 10th frame, interpolated and refined with SoftRas. No accuracy stated. | Pre-scanned meshes fitted to manual multi-view keypoints. Not every frame. |
| Forces | **Measured interaction wrench** (ATI F/T, 100 Hz) in **78 sequences**, 4–7 per object | none | none. "Contact" = SMPL surface within 2 cm of the object (geometric). |
| Mass / friction / damping / inertia | **not measured**. The only mass given is the F/T tool's (163 g, for gravity compensation). The URDFs have joint type and limits but no dynamics. | not measured | not found |
| Who moves the objects | a human, through the F/T tool in the 78 sequences | the human hand only | the human (lift, carry, push and pull with hands or feet) |
| Camera | Asus Xtion, 640×480, 30 Hz, intrinsics given, camera pose tracked by mocap | Kinect v2 and RealSense D455 on a helmet, 15 fps, poses from SLAM | 4 calibrated Kinects, intrinsics and extrinsics given |
| Metric depth | yes, in metres (paper) | not stated | not stated; cm-level errors imply metric |
| Licence | **CC BY 4.0** | CC BY-NC 4.0; part of the data is held back as a test set | non-commercial; faces must be blurred; no redistribution |
| Size | 122.5 GB total; 66.5 GB csv/png; **24.7 GB for the 78 F/T sequences** | not stated | about 140 GB |

**Recommendation**
- **RBO, F/T subset: the primary physical benchmark.** It is the only one of the three that records what was done to an
  object (wrench) together with how it moved (mocap). Only that combination allows genuine system identification and
  a test on new, held-out actions.
- **HOI4D: diversity benchmark, for reconstruction and structure discovery only.** Its motion is driven entirely by
  the hand, there are no forces, and the poses are interpolated from every 10th frame. It cannot validate dynamics.
- **BEHAVE: third priority.** It has calibrated multi-view geometry and whole-body pushing, but no forces, keypoint-fitted
  poses, and the most restrictive licence.
- **Physics 101 and IDPP:** supplementary, as you said.

**Scientific boundary.** None of the three datasets measures mass, friction or damping. On RBO those can only be
*identified* from measured wrench and motion. They are then validated by predicting held-out sequences, never by
comparison to a ground-truth parameter, because no such ground truth exists.

## 2. Checks on the real data (RBO `microwave01`)

- **Joint states:** 948 samples at 100 Hz over 9.5 s. The door swings through 26.6°, with a peak speed of 0.57 rad/s.
- **Timestamp trap:** the recorder's own timestamps are duplicated (531 gaps under 1 ms), which gives absurd 500 rad/s
  velocities. The message header stamps are a clean 10 ms apart. The loader must use the header stamps.
- **Force:** the wrench is in the sensor frame, at most about 1.6 N for this light door. To get a joint torque it must be
  transformed with the tool pose. `rb_poses_array` tracks 4 rigid bodies, and `tf.csv` holds the camera pose.
  **Still to verify:** that one tracked body is the F/T tool, and where its contact point is.
- **Contact with near-zero force:** 34% of the moving samples have under 0.5 N of measured force. Either the door
  coasts, or the person also touched it by hand. This decides which samples can be used for identification, so P0 must
  settle it, using video and the tool–door distance.
- **Index comments to honour:**
  - camera transform "fixed after recording": 9 sequences;
  - "revolute joint estimation not perfect": ikea22–25;
  - "problems with ft orientation in the first seconds": foldingrule21;
  - "ee got caught in box": treasurebox24.

  These become exclusions or flags, not silent use.

## 3. Capability matrix (✔ supported · ◐ partial · ✘ not supported)

| What we want to show | RBO F/T (78) | RBO other (280) | HOI4D | BEHAVE |
|---|---|---|---|---|
| Gaussian reconstruction from real RGB-D | ✔ (scanned meshes as reference) | ✔ | ✔ (meshes, 15 fps) | ✔ (multi-view) |
| Discovering parts and joints | ✔ (URDF and mocap ground truth) | ✔ | ◐ (part meshes and joint axes, interpolated poses) | ✘ (rigid objects) |
| Identifying physical parameters | ✔ joint friction, damping, effective inertia and gravity torque, from wrench and motion | ✘ (no forces) | ✘ | ✘ |
| Counterfactual: a new action on a held-out recording | ✔ apply a held-out sequence's measured wrench, predict its joint trajectory | ◐ kinematic only | ◐ hand-driven kinematics only | ◐ kinematics only |
| Physical validation against ground truth | ✔ mocap joint state and part poses | ✔ (kinematics) | ◐ (annotated poses) | ◐ (fitted poses) |
| Real vs. sim vs. MOSAIC video | ✔ | ✔ | ✔ | ✔ (with face blurring) |

## 4. Proposed benchmark: RBO-Dyn

**Unit of evaluation:** one object, leave-one-sequence-out over its 4–7 F/T sequences (78 in total). The scenes are
fixed-base objects (microwave, cabinet, ikea, ikeasmall) and floating-base objects (laptop, book, box and the rest).
Fixed-base objects come first because they have a single degree of freedom with no base motion.

| Tier | Input | Predict | Compared against | Baselines |
|---|---|---|---|---|
| T1 Reconstruct | RGB-D frames and camera intrinsics/poses | Gaussian scene | scanned meshes (Chamfer); held-out frames (PSNR/LPIPS) | depth fusion only |
| T2 Structure | Gaussian tracks from the RGB-D sequence | parts, joint type and axis, joint state over time | URDF; mocap (axis angle, joint-state error) | learned slots without physics (E5-style) |
| T3 Identify | wrench and motion from the training sequences | Coulomb and viscous joint friction, effective inertia, gravity torque | **no parameter ground truth**: reported with Cramér–Rao bounds as in the paper, validated only through T4 | — |
| T4 Counterfactual | initial state and the **measured wrench of a held-out sequence** | joint trajectory and part poses | mocap | no-physics dynamics model trained on the same sequences (E8-style); kinematic replay; a simulator with default parameters |
| T5 Visual | T4 prediction | rendered Gaussian video next to the real recording and MuJoCo | real RGB frames | — |

Pre-registered gates, as for slice 2, written before any result:
- **R1:** T4 joint-trajectory error, physics vs. no-physics baseline, CI excludes 0.
- **R2:** identified friction and damping are consistent across training folds.
- **R3:** T2 recovers the joint type on every fixed-base object.
- **R4:** T5 image metrics are reported but never used as evidence of physical accuracy.

## 5. Fit with the current MOSAIC architecture

The current model is planar, with SE(2) slots, a hinge, and MuJoCo built from hand-written XML. RBO needs:
- **SE(3) slots:** parts rotate out of plane.
- **One-DoF joints from the URDF:** MuJoCo can compile URDF.
- **The wrench as the action:** it replaces the scripted tip path.

**This is an architecture extension, not a re-use.** It will be built as a separate module (`mosaic3d/`). Slice 1,
slice 2, the scene-3 experiments, the checkpoints and the gates stay untouched.

Not supported, and not to be claimed:
- deformable, fluid or fracturing materials (glass excluded, as you said);
- contact-rich free-body dynamics, which RBO does not record;
- material properties beyond joint friction, damping and effective inertia.

## 6. Plan, storage, compute

| Phase | Work | Data | Compute |
|---|---|---|---|
| P0 | RBO loader using header stamps; joint/F-T/pose/camera alignment; wrench → joint torque via the tool pose; settle hand contact; apply index flags | 78 F/T sequences, 24.7 GB (fits in the 78 GB free) | CPU |
| P1 | T3 identification per object and fold, with CRB and profile likelihood | — | CPU, minutes |
| P2 | T4 held-out prediction in MuJoCo, and the no-physics baseline | — | 1 GPU, hours |
| P3 | T1/T2: Gaussians from RGB-D, part and joint discovery | add the 280 non-F/T sequences if needed (+41.8 GB, so a bigger disk) | 1–2 GPUs, about a day |
| P4 | `mosaic3d`: SE(3) slots, physics pathway driven by the wrench | — | 2 GPUs, days |
| P5 | T5 video and dashboard | — | GPU rendering |
| later | HOI4D T1/T2 diversity set | size unknown; request needed | — |

**Decision needed before P0:** start with the RBO F/T subset (24.7 GB, the right size for the current box), and
put HOI4D and BEHAVE after RBO-Dyn reaches R1?
