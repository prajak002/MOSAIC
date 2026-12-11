"""RBO-Dyn Gate 0: data integrity and force validation on the 78 F/T sequences.
Pre-registered criteria (fixed 2026-12-11 before running on the full subset; see GATE0_CRITERIA):
  per sequence: regular header clock, all marker ids present, no frozen/zero mocap, URDF-vs-mocap consistency,
  force-transform sign check, bounded 'unexplained motion' fraction.  Nothing is dropped silently: every sequence and
  every moving sample gets a class and a reason, written to gate0/<seq>.json and gate0/summary.json.
Usage: python -m mosaic3d.gate0 [seq ...]
"""
import os, sys, json, glob, numpy as np, trimesh
from multiprocessing import Pool
from scipy.signal import savgol_filter
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
from . import rbo

OUT = os.environ.get("GATE0_OUT", "/workspace/mosaic3d/gate0")
GATE0_CRITERIA = dict(
    clock_max_gap_s=0.05,                 # header-stamp gaps for joint states, mocap and F/T
    frozen_max_s=0.25,                    # longest run of bit-identical mocap pose (occlusion hold)
    fk_pos_mm=5.0, fk_rot_deg=3.0,        # median URDF forward kinematics vs mocap marker pose of each moving link
    contact_m=0.015,                      # tool surface within 1.5 cm of the moving part = contact
    force_n=0.5,                          # |F| above 0.5 N after bias + gravity compensation = force applied
    # CHANGED after the microwave01 pilot, before the full run: the original 'power_pos_frac >= 0.70' test was wrong in
    # principle (a person also brakes the part, so negative power is legitimate). Replaced by the physical sign check below;
    # power_pos_frac is still reported. Sign convention: the sensor reports the reaction on the tool; applied = -measured
    # (pilot: raw sign gives I<0, b<0, fc<0; negated gives I=+0.062 kg m^2, b=+0.13, fc=+0.04).
    sign_check="fit tau = I*qdd + b*qd + fc*tanh(qd/0.02) + c on tool-driven samples: require I > 0 and b >= 0",
    min_tool_driven=20,
    unexplained_frac=0.20,                # moving samples accelerating with no measured force (and gravity ruled out)
    base_static_mm=10.0, base_static_deg=3.0,   # base link must stay put for single-joint dynamics; floating-base sequences that move are kept for Gates 1-2
    min_clean_seq_per_object=4,           # leave-one-out needs >= 3 identification + 1 held-out
    min_objects=3)
MOVE = {"revolute": 0.05, "prismatic": 0.01}        # rad/s, m/s
FLAG_RULES = {"camera TF was fixed after recording": "camera_only",            # mocap/F-T unaffected; quarantined for Gate 1/5 only
              "revolute joint estimation not perfect": "joint_model",          # quarantined for Gates 2-4
              "maybe some problems with ft orientation in the first seconds": "ft_orientation",
              "funny (ee got caught in box)": "abnormal_contact",
              "top of clamp not seen by camera": "camera_only",
              "placement of estimated joint not perfect but orientation correct": "joint_model",
              "laptop close to camera": "camera_only",
              "long recording (can be separated into one part without camera movement and one including it)": "camera_only",
              "the tale of the falling duck + camera TF was fixed after recording": "abnormal_contact"}
_MESH = {}


def mesh_pts(path, n=6000):
    if path not in _MESH:
        m = trimesh.load(path, force="mesh"); _MESH[path] = np.asarray(m.sample(n, seed=0) if hasattr(m, "sample") else m.vertices)
    return _MESH[path]


def link_visuals(model):
    """(link name in URDF, visual origin, mesh path) for every link with a mesh."""
    import xml.etree.ElementTree as ET
    root = ET.parse(glob.glob(f"{model['config_dir']}/*.urdf")[0]).getroot(); out = []
    for L in root.findall("link"):
        v = L.find("visual")
        if v is None or v.find("geometry/mesh") is None:
            continue
        fn = v.find("geometry/mesh").get("filename").split("/objects/")[-1]
        out.append((L.get("name"), rbo.parse_origin(v.find("origin")), f"{rbo.ROOT}/objects/{fn}"))
    return out


def link_of_marker(model, mid):
    k = model["link_ids"][mid]; return "rb0" if k == 0 else f"rb{k}_marker"


def frozen_run(P, Q, dt):
    same = np.all(np.diff(np.c_[P, Q], axis=0) == 0, axis=1); best = cur = 0
    for s in same:
        cur = cur + 1 if s else 0; best = max(best, cur)
    return best * dt


def run(seq):
    I = rbo.index_rows(); row = I[seq]; d = rbo.load(f"{rbo.ROOT}/seq/{seq}_o", row); m = d["model"]; C = GATE0_CRITERIA
    rep = dict(seq=seq, obj=d["obj"], date=d["date"], comment=row["comment"], flag=FLAG_RULES.get(row["comment"], "none" if not row["comment"] else "unmapped"),
               camera_motion=int(row["Camera Motion"]), mocap_rows_dropped=d["mocap_rows_dropped"], duration_s=float(d["t"][-1]), n=len(d["t"]), raw_time_duplicates=d["raw_time_dups"], header_dt=d["header_dt"],
               config_dir=os.path.basename(m["config_dir"]), checks={}, fail=[])
    # ---- clocks
    gaps = {k: float(np.diff(ts).max()) for k, ts in (("joint", d["t_abs"]), ("ft", d["ft_t"]))}
    rep["checks"]["clock_max_gap_s"] = gaps
    if max(gaps.values()) > C["clock_max_gap_s"]:
        rep["fail"].append("clock_gap")
    # ---- markers
    need = set(m["link_ids"]) | {5}; missing = sorted(need - set(d["marker_ids"])); rep["checks"]["missing_markers"] = missing
    if missing:
        rep["fail"].append("missing_marker"); return rep
    tp, raw = rbo.rb_poses(f"{rbo.ROOT}/seq/{seq}_o")
    fr = {int(k): frozen_run(P, Q, d["rb_dt"]) for k, (P, Q) in raw.items()}; zero = {int(k): int((np.linalg.norm(P, axis=1) < 1e-6).sum()) for k, (P, Q) in raw.items()}
    rep["checks"]["frozen_s"] = fr; rep["checks"]["zero_pose_samples"] = zero
    if max(fr[k] for k in need) > C["frozen_max_s"] or any(zero[k] for k in need):
        rep["fail"].append("mocap_dropout")
    # ---- URDF vs mocap
    inv = {v: k for k, v in m["link_ids"].items()}; Tb = d["poses"][inv[0]]; fk = {}
    for k, mid in inv.items():
        if k == 0:
            continue
        e, a = [], []
        for i in range(0, len(d["t"]), 5):
            T = rbo.fk_marker_pred(m, Tb[i], {n: v[i] for n, v in d["q"].items()})[f"rb{k}_marker"]; Tm = d["poses"][mid][i]
            e.append(np.linalg.norm(T[:3, 3] - Tm[:3, 3]) * 1e3); a.append(np.degrees(Rot.from_matrix(T[:3, :3].T @ Tm[:3, :3]).magnitude()))
        fk[f"rb{k}"] = dict(pos_mm_med=float(np.median(e)), pos_mm_p95=float(np.percentile(e, 95)), rot_deg_med=float(np.median(a)), rot_deg_p95=float(np.percentile(a, 95)))
    rep["checks"]["fk"] = fk
    bp = np.linalg.norm(Tb[:, :3, 3] - Tb[0, :3, 3], axis=1) * 1e3; br = np.degrees([Rot.from_matrix(Tb[0, :3, :3].T @ R_).magnitude() for R_ in Tb[:, :3, :3]])
    rep["checks"]["base_motion"] = dict(pos_mm_max=float(bp.max()), rot_deg_max=float(br.max()))
    rep["base_static"] = bool(bp.max() < C["base_static_mm"] and br.max() < C["base_static_deg"])   # needed for single-joint dynamics (Gates 3-4 v1)
    if any(v["pos_mm_med"] > C["fk_pos_mm"] or v["rot_deg_med"] > C["fk_rot_deg"] for v in fk.values()):
        rep["fail"].append("urdf_mismatch")
    # ---- wrench in world: T_world_meas = T_world_toolmarker @ T_marker_meas ; bias + gravity from the tool's 163 g
    ft = rbo.ft_model(); Ttool = d["poses"][5]; Tm = Ttool @ ft["T_marker_meas"]; Rm = Tm[:, :3, :3]; pm = Tm[:, :3, 3]
    Fi = np.stack([np.interp(d["t_abs"], d["ft_t"], d["ft_F"][:, c]) for c in range(3)], 1); Mi = np.stack([np.interp(d["t_abs"], d["ft_t"], d["ft_M"][:, c]) for c in range(3)], 1)
    vis = link_visuals(m); tool_pts = mesh_pts(f"{rbo.ROOT}/objects/ftSensor/meshes/ftSensor.dae", 3000); Tvis_tool = ft["T_marker_mesh"]
    part_pts = {}
    for ln, To, fn in vis:
        part_pts[ln] = (To, mesh_pts(fn))
    marker_link = {mid: link_of_marker(m, mid) for mid in m["link_ids"]}
    dist = {ln: np.full(len(d["t"]), np.nan) for ln in part_pts}
    for i in range(len(d["t"])):
        tw = (Ttool[i] @ Tvis_tool)[:3]; tp_ = tool_pts @ tw[:, :3].T + tw[:, 3]
        for mid, ln in marker_link.items():
            if ln not in part_pts:
                continue
            To, pp = part_pts[ln]; Tw = d["poses"][mid][i] @ To
            loc = (tp_ - Tw[:3, 3]) @ Tw[:3, :3]                                       # tool points in the part's mesh frame
            if i == 0 or ln not in _KD:
                _KD[ln] = cKDTree(pp)
            dist[ln][i] = _KD[ln].query(loc, k=1)[0].min()
    moving_links = [marker_link[inv[k]] for k in inv if k != 0]
    dmov = np.nanmin(np.stack([dist[l] for l in moving_links if l in dist]), 0) if any(l in dist for l in moving_links) else np.full(len(d["t"]), np.nan)
    dbase = dist.get("rb0", np.full(len(d["t"]), np.nan))
    far = (np.minimum(dmov, dbase) > 0.05) & (np.arange(len(d["t"])) > 0)              # tool > 10 cm from everything: free air
    gz = None; best = None
    for g in (np.array([0, 0, -rbo.G]), np.array([0, 0, rbo.G]), np.array([0, -rbo.G, 0]), np.array([0, rbo.G, 0]), np.array([-rbo.G, 0, 0]), np.array([rbo.G, 0, 0])):
        Fg = np.einsum("tji,j->ti", Rm, rbo.FT_MASS * g)                                     # tool weight in measurement frame
        if far.sum() < 20:
            break
        b = (Fi[far] - Fg[far]).mean(0); r = np.linalg.norm(Fi[far] - Fg[far] - b, axis=1).mean()
        if best is None or r < best:
            best, gz, bias = r, g, b
    if gz is None:                                                                          # tool never in free air: use first 0.3 s as bias, z-up assumed (reported)
        gz = np.array([0, 0, -rbo.G]); Fg = np.einsum("tji,j->ti", Rm, rbo.FT_MASS * gz); n0 = max(5, int(0.3 / 0.01)); bias = (Fi[:n0] - Fg[:n0]).mean(0); rep["gravity_from"] = "assumed_z_up_bias_first_0.3s"
    else:
        rep["gravity_from"] = f"free_air_fit({int(far.sum())} samples, residual {best:.3f} N)"
    Fg = np.einsum("tji,j->ti", Rm, rbo.FT_MASS * gz); Fc = Fi - Fg - bias
    Mb = (Mi[far] - np.cross(rbo.FT_COM, Fg[far])).mean(0) if far.sum() >= 20 else Mi[:30].mean(0)
    Mc = Mi - np.cross(rbo.FT_COM, Fg) - Mb
    Fw = -np.einsum("tij,tj->ti", Rm, Fc); Mw = -np.einsum("tij,tj->ti", Rm, Mc)          # applied to the object = minus the sensor reading
    rep["checks"]["gravity_world"] = gz.tolist(); rep["checks"]["ft_bias_N"] = bias.tolist()
    rep["checks"]["free_air_residual_N"] = float(np.linalg.norm(Fc[far], axis=1).mean()) if far.sum() else None
    # ---- per joint: generalized force, smoothed state, classes
    dt = d["header_dt"]["median"]; rep["joints"] = {}; allcls = []
    for j in m["joints"]:
        if j["type"] not in MOVE:
            continue
        q = d["q"][j["name"]]; w = min(31, (len(q) // 2) * 2 - 1); qs = savgol_filter(q, w, 3); qd = savgol_filter(q, w, 3, deriv=1, delta=dt); qdd = savgol_filter(q, w, 3, deriv=2, delta=dt)
        Tp = rbo.fk_marker_pred(m, np.eye(4), {})                                                 # joint frame relative to base at q=0
        Tj = np.einsum("tij,jk->tik", Tb, Tp[j["parent"]] @ j["T"]); a = np.einsum("tij,j->ti", Tj[:, :3, :3], j["axis"] / np.linalg.norm(j["axis"])); o = Tj[:, :3, 3]
        if j["type"] == "revolute":
            tau = np.einsum("ti,ti->t", a, np.cross(pm - o, Fw) + Mw)
        else:
            tau = np.einsum("ti,ti->t", a, Fw)
        up = -gz / np.linalg.norm(gz); tilt = float(np.degrees(np.arccos(np.clip(abs(np.median(a, 0) @ up), 0, 1))))
        grav_capable = (j["type"] == "revolute" and tilt > 20) or (j["type"] == "prismatic" and tilt < 70)
        child_link = f"{j['child']}_marker" if f"{j['child']}_marker" in dist else j["child"]
        dj = dist.get(child_link, dmov); contact = dj < C["contact_m"]; Fn = np.linalg.norm(Fw, axis=1); forced = Fn > C["force_n"]
        mov = np.abs(qd) > MOVE[j["type"]]; acc = qd * qdd > 0                                     # speeding up
        accel_thr = np.percentile(np.abs(qdd[mov]), 50) if mov.any() else 0; acc_sig = acc & (np.abs(qdd) > accel_thr)
        cls = np.full(len(q), "rest", dtype=object)
        cls[mov & contact & forced] = "tool_driven"
        cls[mov & ~(contact & forced) & ~acc_sig] = "coasting_consistent"                         # slowing down / steady: compatible with no force
        cls[mov & ~(contact & forced) & acc_sig] = "gravity_possible" if grav_capable else "unexplained_acceleration"
        cls[mov & forced & ~contact] = np.where(acc_sig[mov & forced & ~contact], "force_without_contact", cls[mov & forced & ~contact])
        td = cls == "tool_driven"; pw = tau[td] * qd[td]; fit = None
        if td.sum() >= C["min_tool_driven"]:
            X = np.c_[qdd[td], qd[td], np.tanh(qd[td] / 0.02), np.ones(td.sum())]; cf = np.linalg.lstsq(X, tau[td], rcond=None)[0]
            fit = dict(I=float(cf[0]), b=float(cf[1]), fc=float(cf[2]), offset=float(cf[3]), r2=float(1 - ((tau[td] - X @ cf) ** 2).sum() / ((tau[td] - tau[td].mean()) ** 2).sum()))
        nm = int(mov.sum()); cnt = {c: int((cls == c).sum()) for c in ("tool_driven", "coasting_consistent", "gravity_possible", "unexplained_acceleration", "force_without_contact")}
        low = mov & (Fn < C["force_n"])
        rep["joints"][j["name"]] = dict(type=j["type"], q_range=float(q.max() - q.min()), max_abs_qd=float(np.abs(qd).max()), moving_samples=nm,
                                        low_force_moving_frac=float(low.sum() / max(1, nm)), classes=cnt, class_frac={k: v / max(1, nm) for k, v in cnt.items()},
                                        axis_tilt_from_vertical_deg=tilt, gravity_capable=bool(grav_capable),
                                        power_pos_frac=float((pw > 0).mean()) if td.sum() else None, sign_fit=fit, tau_qdd_corr=float(np.corrcoef(tau[td], qdd[td])[0, 1]) if td.sum() > 10 else None,
                                        tau_abs_p95=float(np.percentile(np.abs(tau[mov]), 95)) if nm else None, contact_frac_moving=float(contact[mov].mean()) if nm else None)
        allcls.append(cls)
        np.savez_compressed(f"{OUT}/{seq}_{j['name']}.npz", t=d["t"], q=q, qs=qs, qd=qd, qdd=qdd, tau=tau, Fw=Fw, Mw=Mw, dist=dj, cls=cls.astype(str), axis=a, origin=o, tool_p=pm)
    J = rep["joints"]
    if not J:
        rep["fail"].append("no_actuated_joint")
    else:
        pp = [v["sign_fit"] for v in J.values() if v["sign_fit"] is not None]
        if pp and any(f["I"] <= 0 or f["b"] < 0 for f in pp):
            rep["fail"].append("force_sign_check")
        if not pp:
            rep["fail"].append("no_tool_driven_motion")
        if max(v["class_frac"]["unexplained_acceleration"] + v["class_frac"]["force_without_contact"] for v in J.values()) > C["unexplained_frac"]:
            rep["fail"].append("unexplained_motion")
    rep["status"] = "fail" if rep["fail"] else ("quarantine" if rep["flag"] != "none" else "clean")
    rep["usable_for"] = dict(gate1_5_video=rep["status"] == "clean" or (not rep["fail"] and rep["flag"] not in ("camera_only", "abnormal_contact")),
                             gate2_structure=not rep["fail"] and rep["flag"] in ("none", "camera_only"),
                             gate3_4_dynamics=not rep["fail"] and rep["flag"] in ("none", "camera_only") and rep.get("base_static", False))
    return rep


_KD = {}


def one(seq):
    try:
        r = run(seq)
    except Exception as e:
        import traceback; r = dict(seq=seq, status="error", fail=["exception"], error=traceback.format_exc()[-800:])
    json.dump(r, open(f"{OUT}/{seq}.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)); return r


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    I = rbo.index_rows(); seqs = sys.argv[1:] or [n for n, r in I.items() if r["force/torque sensor used"] == "1" and os.path.isdir(f"{rbo.ROOT}/seq/{n}_o")]
    with Pool(min(16, len(seqs))) as p:
        R = p.map(one, seqs)
    json.dump(dict(criteria=GATE0_CRITERIA, results=R), open(f"{OUT}/summary.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    for r in R:
        print(r["seq"], r.get("status"), r.get("fail"), {k: (v["classes"], round(v["power_pos_frac"] or -1, 2)) for k, v in r.get("joints", {}).items()} if "joints" in r else r.get("error", "")[-300:])
