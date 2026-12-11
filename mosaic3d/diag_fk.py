"""Diagnostic (not a gate): is the Gate 0 URDF-vs-mocap error caused by the dataset's joint_states, or by the URDF geometry?
Per frame (every 5th), refit all 1-DoF joint values to the mocap marker poses (least squares, pos in mm + rot in deg) and
report the median residual with the dataset q and with the refit q*, plus the q - q* offset."""
import os, sys, json, numpy as np
from multiprocessing import Pool
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot
from . import rbo

def err(m, Tb, q, marks, Tm):
    T = rbo.fk_marker_pred(m, Tb, q); out = []
    for k, mid in marks:
        P = T[f"rb{k}_marker"]; out += list((P[:3, 3] - Tm[mid][:3, 3]) * 1e3) + list(np.degrees(Rot.from_matrix(P[:3, :3].T @ Tm[mid][:3, :3]).as_rotvec()))
    return np.array(out)

def run(seq):
    try:
        I = rbo.index_rows(); d = rbo.load(f"{rbo.ROOT}/seq/{seq}_o", I[seq]); m = d["model"]
        inv = {v: k for k, v in m["link_ids"].items()}; Tb = d["poses"][inv[0]]; marks = [(k, mid) for k, mid in inv.items() if k != 0]
        names = [j["name"] for j in m["joints"] if j["type"] in ("revolute", "prismatic")]
        e0, e1, off = [], [], []; x = np.array([d["q"][n][0] for n in names])
        for i in range(0, len(d["t"]), 5):
            Tm = {mid: d["poses"][mid][i] for _, mid in marks}; q0 = {n: d["q"][n][i] for n in names}
            r0 = err(m, Tb[i], q0, marks, Tm)
            f = lambda v: err(m, Tb[i], dict(zip(names, v)), marks, Tm)
            best = least_squares(f, np.array([q0[n] for n in names]))
            for s in (np.pi, -np.pi):                                          # also try the flipped branch for revolute joints
                v = np.array([q0[n] for n in names]) + s; b2 = least_squares(f, v)
                if b2.cost < best.cost: best = b2
            r1 = best.fun
            nk = len(marks)
            e0.append([np.linalg.norm(r0[6*a:6*a+3]) for a in range(nk)] + [np.linalg.norm(r0[6*a+3:6*a+6]) for a in range(nk)])
            e1.append([np.linalg.norm(r1[6*a:6*a+3]) for a in range(nk)] + [np.linalg.norm(r1[6*a+3:6*a+6]) for a in range(nk)])
            off.append(best.x - np.array([q0[n] for n in names]))
        e0, e1, off = np.array(e0), np.array(e1), np.array(off); nk = len(marks)
        return dict(seq=seq, dataset_q=dict(pos_mm=np.median(e0[:, :nk], 0).max(), rot_deg=np.median(e0[:, nk:], 0).max()),
                    refit_q=dict(pos_mm=np.median(e1[:, :nk], 0).max(), rot_deg=np.median(e1[:, nk:], 0).max()),
                    offset_median=dict(zip(names, np.median(off, 0).tolist())), offset_iqr=dict(zip(names, (np.percentile(off, 75, 0) - np.percentile(off, 25, 0)).tolist())))
    except Exception as ex:
        return dict(seq=seq, error=repr(ex)[:200])

if __name__ == "__main__":
    I = rbo.index_rows(); seqs = [n for n, r in I.items() if r["force/torque sensor used"] == "1" and os.path.isdir(f"{rbo.ROOT}/seq/{n}_o")]
    with Pool(32) as p: R = p.map(run, seqs)
    json.dump(R, open("/workspace/mosaic3d/diag_fk.json", "w"), indent=1, default=float)
    for r in R:
        if "error" in r: print(r["seq"], "ERR", r["error"]); continue
        print(f'{r["seq"]:14s} dataset q: {r["dataset_q"]["pos_mm"]:6.1f}mm {r["dataset_q"]["rot_deg"]:5.1f}deg | refit q*: {r["refit_q"]["pos_mm"]:6.1f}mm {r["refit_q"]["rot_deg"]:5.1f}deg | offset {({k: round(v,3) for k,v in r["offset_median"].items()})}')
