# RBO motivation clip (not a MOSAIC result)

`out/rbo_motivation_clip.mp4` (56 s): real RBO camera footage (left) vs replay of the dataset's own object model (right)
for cabinet21, ikea25 and clamp25, with the marker-error trace and the Gate 0 threshold.

- Replay = per-date URDF shipped with RBO, driven by the recorded joint states and base-marker pose (same computation as
  Gate 0's URDF-vs-mocap check). No model was trained or fitted.
- Verified: the replay reproduces Gate 0's recorded per-part median errors to within 0.1 mm
  (cabinet21 rb1 3.47 / rb2 7.06 mm; ikea25 rb1 7.14 / rb2 61.6 mm; clamp25 rb1 85.0 mm).
- Interpretation: in clamp25 and ikea25 rb2 the large error is a ~176-179 deg disagreement between the model's marker
  frame and the mocap marker frame; the replayed geometry lines up with the image. cabinet21 rb2 exceeds the 5 mm limit
  by about 2 mm. Damping values come from the existing `results/diag_lag.json`.
- Camera: dataset tf chain to `/camera_rgb_optical_frame`; ikea25 (moving camera) shows a small residual misalignment.
- Data: Martin-Martin, Eppner, Brock, IJRR 2019, CC BY 4.0, Zenodo record 1036660 (3 sequences, md5-verified; not redistributed here).

Reproduce: `python -I extract_rbo_local.py <zenodo_raw> <rbo_root>` then
`RBO_ROOT=<rbo_root> python rbo_motivation_clip.py clip out/rbo_motivation_clip.mp4 cabinet21 ikea25 clamp25`
(needs pycollada for the .dae meshes).
