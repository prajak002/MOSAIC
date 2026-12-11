# P0 results: data layer and manifests (2026-12-10)

Code: `r2t/` (schema, physics101, idpp, physion) and `build_manifests.py`. Outputs on the GPU box are in
`/workspace/real2twin/manifests/` (`physics101.jsonl`, `idpp_friction_real.jsonl`, `P0_report.json`; the report is also copied here).
Every run records the environment, code hash and seed.

## Gate outcome: pass, with documented exceptions

| Check | Result |
|---|---|
| Physics 101 trials indexed | 3,038 of 3,038 (ramp 1,802, fall 666, multi 223, spring 206, liquid 141) |
| All 5 views readable | 3,037 trials. One DSLR video is unreadable (`ramp/w_pole_07/20_02/02`, Camera_1) and is dropped from that trial's views. |
| Measured mass and volume | 102 objects appear in the videos, but the mass/volume tables have 101 entries. `p_poll_03` (4 trials) has no entry and keeps `mass=None`. It is not remapped to a similar name. |
| Held-out-object split (seeded, per material class) | train 1,933 / val 530 / test 575 trials |
| Frame counts across the 5 "aligned" views | They differ: median 6 frames, 95th percentile 16, max 60. The readme's alignment claim has to be verified in P1 before any cross-view use. |
| IDPP real friction | 52 clips (train 16, test 36). μ is 0.105–0.333 in the released absolute split, and no object appears in both splits. |
| IDPP split vs paper | **Differs.** Released train has only the paper box; the pencil box is in test; there is no wooden box. The paper says train is paper / pencil / wooden box and test is disk / LEGO. We follow the released files and note the discrepancy. |
| Physion mapping rule (physics labels belong to the first *n* objects; distractors and occluders have none) | Holds in all 7 rigid scenarios. |
| Physion camera convention (OpenGL to OpenCV; positions are bbox centres) | Target and probe reproject within **0.6–5.9 px** in all 7 rigid scenarios. Large errors only for flat zones, ramps and partly occluded distractors, where the visible-mask centroid is not the object centre. |
| Physion schema variants | `probe_id` absent in Drop and Roll; `push_*` absent in Drop; `_depth` absent in Link. All are now optional. |
| Physion Drape | Fails to load (empty collision dataset in a cloth trial). Cloth is out of scope for MOSAIC; Drape is excluded. |

## Corrections to the approved audit

1. **Physics 101 Kinect depth is not metric.** `Kinect_FullDepth_1.mp4` is an 8-bit grayscale H.264 (lossy) video with an unknown value-to-metres mapping. It gives relative depth only; the capability matrix is updated.
2. **Physion depth encoding is unverified.** No channel order or orientation of `_depth` matched the ground-truth camera depth of the objects. Depth stays unexposed; reconstruction uses GT cameras, segmentation, meshes and 3D state, which are all verified.

## Consequence for P1 (Physics 101 calibration)

Metric scale cannot come from the depth video. P1 will take it from known physics and geometry instead:
- **Free fall** in the `fall` scenario, using g = 9.81 m/s² and the frame rate. This gives a pixels-per-metre scale at the object's depth for each camera.
- **Ramp angles** (10° and 20°) for orientation.
- **Measured object volumes** as a consistency check.

Cross-view time offsets will be estimated from motion onset before any multi-view use.
