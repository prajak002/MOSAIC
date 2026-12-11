"""Physics 101 ramp: per-clip kinematics from the side camera, no learned model.
For every clip: track the object (ramp_track), keep the frames where it slides down the ramp, fit s(t) = s0 + v0 t + a t^2/2 along
the ramp direction (pixels), and record the image-space ramp angle as a check against the nominal 10/20 degrees.
Output manifests/ramp_kinematics.jsonl (one row per clip). Scale and friction are derived later (ramp_infer.py)."""
import os, sys, json, glob, numpy as np
from multiprocessing import Pool
from r2t.ramp_track import frames, track

ROOT = "/workspace/real2twin/data/phys101/scenarios/ramp"


def analyse(path):
    try:
        F, fps = frames(path); tr, bg, masks = track(F)
    except Exception as e:
        return dict(clip=path, error=repr(e))
    obj, setting, trial = path.split("/")[-4:-1]; ang = int(setting[:2]); ok = ~np.isnan(tr[:, 0]); r = dict(clip=path, obj=obj, setting=setting, trial=trial, angle_nominal=ang, fps=fps,
                                                                                                         n_frames=len(F), tracked_frac=float(ok.mean()))
    # background signature to test whether the camera moved between sessions: row of the table edge (strongest horizontal gradient, right half)
    g = np.abs(np.diff(bg.mean(-1)[:, bg.shape[1] // 2:], axis=0)).mean(1); r["table_edge_row"] = int(np.argmax(g))
    if ok.sum() < 6:
        r["status"] = "lost"; return r
    x, y = tr[:, 0], tr[:, 1]; v = np.hypot(np.diff(x), np.diff(y)); dang = np.degrees(np.arctan2(np.diff(y), np.diff(x)))
    moving = np.nan_to_num(v) > 1.0; onramp = moving & (dang > ang * 0.5) & (dang < ang * 1.8)
    idx = np.where(onramp)[0]
    if len(idx) < 6:
        r["status"] = "no_slide"; r["max_disp_px"] = float(np.nanmax(np.hypot(x - x[ok][0], y - y[ok][0]))); return r
    # longest contiguous run of ramp frames
    runs = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1); run = max(runs, key=len); f0, f1 = run[0], run[-1] + 1
    P = np.c_[x[f0:f1 + 1], y[f0:f1 + 1]]; d = P[-1] - P[0]; u = d / np.linalg.norm(d); s = (P - P[0]) @ u; t = np.arange(len(s)) / fps
    A = np.c_[np.ones_like(t), t, 0.5 * t ** 2]; coef, res, *_ = np.linalg.lstsq(A, s, rcond=None); pred = A @ coef
    r.update(status="slide", f0=int(f0), f1=int(f1), n_fit=int(len(s)), angle_image_deg=float(np.degrees(np.arctan2(u[1], u[0]))),
             a_px=float(coef[2]), v0_px=float(coef[1]), rms_px=float(np.sqrt(np.mean((pred - s) ** 2))), blob_px_rest=float(np.median(tr[-5:, 2])),
             blob_px_ramp=float(np.median(tr[f0:f1 + 1, 2])), track=tr.tolist())
    return r


if __name__ == "__main__":
    clips = sorted(glob.glob(f"{ROOT}/*/*/*/Camera_1.mp4"))
    if len(sys.argv) > 1:
        clips = [c for c in clips if any(k in c for k in sys.argv[1:])]
    with Pool(40) as p:
        rows = p.map(analyse, clips, chunksize=4)
    os.makedirs("manifests", exist_ok=True)
    with open("manifests/ramp_kinematics.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    from collections import Counter
    print(len(rows), Counter(r.get("status", "err") for r in rows))
