"""IDPP / PhysVid real friction split (Oxford VGG).  Single uncalibrated view, 1920x1080, 30 fps, 152 frames.

Verified: each clip has an RGB video (`*_rgb.mp4`) and a segmentation-overlay video (`*_red2.mp4`); labels are in
bounce_analysis_results.json, keyed by `{object}_{surface}_{cam}_{trial}`.  The label key is named `gt_restitution` but
holds the dynamometer-measured dynamic friction coefficient (paper range 0.105-0.544); load() checks the range.
Official split: train objects {paper-box, pencil-box, wooden-box}, test objects {disk, lego}; surfaces split likewise."""
import os, re, json, glob
from .schema import Trial, ObjectInfo, Value, validate, SCHEMA_VERSION

LOADER_VERSION = "idpp-0.1"


def load_split(d, split):
    lab = json.load(open(os.path.join(d, "bounce_analysis_results.json"))); out = []
    for k, v in sorted(lab.items()):
        mu = float(v["gt_restitution"]); assert 0.05 < mu < 0.7, (k, mu)
        obj, surf, cam, trial = re.match(r"(.+?)_(.+)_(c\d)_(\d+)$", k).groups()
        rgb = glob.glob(os.path.join(d, k + "_rgb.mp4")); seg = glob.glob(os.path.join(d, k + "_red2.mp4"))
        views = (["rgb"] if rgb else []) + (["seg_overlay"] if seg else [])
        if not views:
            continue
        o = ObjectInfo(oid=0, name=obj, role="slider", dynamic_friction=Value(mu, "measured", f"spring dynamometer, on surface '{surf}'"))
        t = Trial(dataset="idpp_friction_real", trial_id=k, split=split, real=True, fps=30.0, n_frames=152, views=views, objects=[o],
                  settings={"surface": Value(surf, "setting"), "camera": Value(cam, "setting")},
                  files={**({"rgb": rgb[0]} if rgb else {}), **({"seg_overlay": seg[0]} if seg else {})},
                  provenance={"loader": LOADER_VERSION, "schema": SCHEMA_VERSION, "source": "huggingface Oliver-Ma/IDPP-Data (card: apache-2.0; paper: CC-BY-4.0)",
                              "label_key_note": "gt_restitution holds friction", "calibration": "none"})
        validate(t); out.append(t)
    return out
