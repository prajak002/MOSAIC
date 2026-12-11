"""Motivation clip: real RBO footage vs. replay of the dataset's EXISTING object model (URDF forward kinematics).
NOT a MOSAIC result. No model is trained or fitted here:
  * replay   = dataset URDF (per-date configuration shipped with RBO) driven by the dataset's recorded joint states and
               the recorded base-marker pose: the same computation as Gate 0's URDF-vs-mocap check (gate0.py, unchanged);
  * observed = motion-capture pose of each moving part's marker (meshes are attached to the marker links in the URDF);
  * camera   = dataset tf chain /map -> AsusXtionCameraFrame -> /camera_link -> /camera_rgb_frame -> /camera_rgb_optical_frame;
  * fitted damping values shown on screen are read from the existing results/diag_lag.json (Gate 0 diagnostics).
Usage (laptop CPU):
  RBO_ROOT=<rbo_root> python viz/rbo_motivation_clip.py check <seq>      # reproduces Gate 0 FK numbers + writes overlay check frames
  RBO_ROOT=<rbo_root> python viz/rbo_motivation_clip.py clip <out.mp4> seq1 seq2 seq3
"""
import os, sys, csv, json, numpy as np, cv2
from scipy.spatial.transform import Rotation as Rot
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from mosaic3d import rbo, gate0  # noqa: E402  (RBO_ROOT read from env; gate0 helpers only, nothing runs on import)

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
GREEN, RED, WHITE, GREY, YEL, BLUE = (90, 220, 90), (70, 70, 240), (245, 245, 245), (165, 165, 165), (60, 210, 240), (230, 170, 80)
FPS = 15


def slerp_T(ts, P, Q, t):
    Qc = Q.copy()
    for i in range(1, len(Qc)):
        if Qc[i] @ Qc[i - 1] < 0:
            Qc[i] = -Qc[i]
    p = np.array([np.interp(t, ts, P[:, k]) for k in range(3)]); q = np.array([np.interp(t, ts, Qc[:, k]) for k in range(4)])
    return rbo.T_from(p, q / np.linalg.norm(q))


def camera_chain(seq_dir):
    """Time series of /map->AsusXtionCameraFrame plus the static chain to the RGB optical frame, all from the dataset's tf.csv."""
    R = list(csv.reader(open(f"{seq_dir}/tf.csv"))); h = R[0]; ix = {k: i for i, k in enumerate(h)}; R = R[1:]
    g = lambda r, a: float(r[ix[a]])
    rowT = lambda r: rbo.T_from([g(r, f"field.transforms0.transform.translation.{c}") for c in "xyz"],
                                [g(r, f"field.transforms0.transform.rotation.{c}") for c in "xyzw"])
    par, chi = ix["field.transforms0.header.frame_id"], ix["field.transforms0.child_frame_id"]
    cam = [r for r in R if r[par] == "/map" and r[chi] == "AsusXtionCameraFrame"]
    t = np.array([g(r, "field.transforms0.header.stamp") for r in cam]) / 1e9
    P = np.array([[g(r, f"field.transforms0.transform.translation.{c}") for c in "xyz"] for r in cam])
    Q = np.array([[g(r, f"field.transforms0.transform.rotation.{c}") for c in "xyzw"] for r in cam])
    static = {}
    for r in R:
        static.setdefault((r[par].lstrip("/"), r[chi].lstrip("/")), rowT(r))
    S = static[("AsusXtionCameraFrame", "camera_link")] @ static[("camera_link", "camera_rgb_frame")] @ static[("camera_rgb_frame", "camera_rgb_optical_frame")]
    return t, P, Q, S


def prepare(seq):
    row = rbo.index_rows()[seq]; d = rbo.load(f"{rbo.ROOT}/seq/{seq}_o", row); m = d["model"]
    inv = {v: k for k, v in m["link_ids"].items()}; Tb = d["poses"][inv[0]]
    vis = {name: (Tv, path) for name, Tv, path in gate0.link_visuals(m)}
    parts = []
    for k in sorted(k for k in inv if k != 0):
        Tm = d["poses"][inv[k]]; pred, e, a = [], [], []
        for i in range(len(d["t"])):
            T = rbo.fk_marker_pred(m, Tb[i], {n: v[i] for n, v in d["q"].items()})[f"rb{k}_marker"]; pred.append(T)
            e.append(np.linalg.norm(T[:3, 3] - Tm[i][:3, 3]) * 1e3); a.append(np.degrees(Rot.from_matrix(T[:3, :3].T @ Tm[i][:3, :3]).magnitude()))
        parts.append(dict(k=k, meas=Tm, pred=np.array(pred), err_mm=np.array(e), err_deg=np.array(a), mesh=vis.get(f"rb{k}_marker")))
    ct, cP, cQ, S = camera_chain(f"{rbo.ROOT}/seq/{seq}_o")
    return dict(seq=seq, row=row, d=d, Tb=Tb, parts=parts, base_mesh=vis.get("rb0"), cam=d["cam"], ct=ct, cP=cP, cQ=cQ, S=S)


def T_world_opt(P, t):
    return slerp_T(P["ct"], P["cP"], P["cQ"], t) @ P["S"]


def project(P, Two, X):
    Tow = np.linalg.inv(Two); Xc = (Tow[:3, :3] @ X.T).T + Tow[:3, 3]; ok = Xc[:, 2] > 0.05
    uv = (P["cam"]["K"] @ Xc[ok].T).T; return uv[:, :2] / uv[:, 2:3]


_PTS = {}


def mesh_pts(path, n):
    """Surface samples of a dataset mesh (local helper; gate0.mesh_pts needs a newer trimesh than the laptop has)."""
    if (path, n) not in _PTS:
        import trimesh
        np.random.seed(0); m = trimesh.load(path, force="mesh"); _PTS[(path, n)] = np.asarray(trimesh.sample.sample_surface(m, n)[0])
    return _PTS[(path, n)]


def mesh_world(mesh, T, n=2500):
    Tv, path = mesh; X = mesh_pts(path, n); M = T @ Tv; return (M[:3, :3] @ X.T).T + M[:3, 3]


def draw_pts(img, uv, col, r=1):
    H, W = img.shape[:2]
    for u, v in uv.astype(int):
        if 0 <= u < W and 0 <= v < H:
            cv2.circle(img, (int(u), int(v)), r, col, -1, cv2.LINE_AA)


def overlay(P, img, i, t_img):
    Two = T_world_opt(P, t_img); out = (img * 0.5).astype(np.uint8)
    if P["base_mesh"] is not None:
        draw_pts(out, project(P, Two, mesh_world(P["base_mesh"], P["Tb"][i], 1500)), BLUE)
    for p in P["parts"]:
        if p["mesh"] is not None:
            draw_pts(out, project(P, Two, mesh_world(p["mesh"], p["meas"][i])), GREEN)
            draw_pts(out, project(P, Two, mesh_world(p["mesh"], p["pred"][i])), RED)
        a = project(P, Two, p["meas"][i][None, :3, 3]); b = project(P, Two, p["pred"][i][None, :3, 3])
        if len(a) and len(b):
            A, B = tuple(int(x) for x in a[0]), tuple(int(x) for x in b[0])
            cv2.line(out, A, B, YEL, 2, cv2.LINE_AA); cv2.circle(out, A, 6, GREEN, 2, cv2.LINE_AA); cv2.circle(out, B, 6, RED, 2, cv2.LINE_AA)
    return out


def frame_index(P, t_abs):
    return int(np.clip(np.searchsorted(P["d"]["t_abs"], t_abs), 0, len(P["d"]["t_abs"]) - 1))


def worst(P):
    return max(P["parts"], key=lambda p: np.median(p["err_mm"]))


def check(seq):
    P = prepare(seq); c = P["cam"]
    g = {r["seq"]: r for r in json.load(open(f"{RES}/gate0_summary.json"))["results"]}[seq]["checks"]["fk"]
    for p in P["parts"]:
        rec = g[f"rb{p['k']}"]
        print(f"{seq} rb{p['k']}: replay median {np.median(p['err_mm']):.2f} mm / {np.median(p['err_deg']):.1f} deg"
              f"   | Gate 0 recorded {rec['pos_mm_med']:.2f} mm / {rec['rot_deg_med']:.1f} deg (every 5th sample)")
    os.makedirs("check", exist_ok=True)
    for j in np.linspace(0, len(c["rgb"]) - 1, 3).astype(int):
        img = cv2.imread(c["rgb"][j]); i = frame_index(P, c["rgb_t"][j])
        cv2.imwrite(f"check/{seq}_{j}.png", np.hstack([img, overlay(P, img, i, c["rgb_t"][j])]))


def put(img, s, xy, scale=0.55, col=WHITE, th=1):
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th + 3, cv2.LINE_AA); cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)


def strip(P, i, W=1280, H=150, thr=5.0):
    S = np.full((H, W, 3), 22, np.uint8); t = P["d"]["t"]; p = worst(P); e = p["err_mm"]; ymax = max(10.0, float(np.percentile(e, 99)) * 1.15)
    X = lambda tt: int(60 + (tt - t[0]) / (t[-1] - t[0]) * (W - 90)); Y = lambda v: int(H - 25 - min(v, ymax) / ymax * (H - 50))
    cv2.line(S, (60, Y(thr)), (W - 20, Y(thr)), GREY, 1, cv2.LINE_AA); put(S, "Gate 0 threshold 5 mm", (W - 250, Y(thr) - 6), 0.45, GREY)
    pts = np.array([[X(a), Y(b)] for a, b in zip(t[::3], e[::3])], np.int32); cv2.polylines(S, [pts], False, YEL, 2, cv2.LINE_AA)
    cv2.line(S, (X(t[i]), 22), (X(t[i]), H - 25), WHITE, 1); put(S, "%.1f mm" % e[i], (X(t[i]) + 6, 40), 0.5, WHITE)
    put(S, f"marker position error of part rb{p['k']}: URDF replay vs motion capture (mm), full sequence", (60, 16), 0.45, GREY)
    put(S, "0", (40, Y(0) + 4), 0.4, GREY); put(S, "%d" % ymax, (14, Y(ymax) + 4), 0.4, GREY)
    return S


def card(lines, n, W=1280, H=720):
    img = np.full((H, W, 3), 18, np.uint8); y = H // 2 - 26 * len(lines)
    for s, sc, col in lines:
        (w, _), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, sc, 1); put(img, s, ((W - w) // 2, y), sc, col); y += int(40 * sc + 22)
    return [img] * n


def segment(P, notes, max_s=11.0):
    c = P["cam"]; d = P["d"]; frames = []
    idx = np.where((c["rgb_t"] >= d["t_abs"][0]) & (c["rgb_t"] <= d["t_abs"][-1]))[0]
    qd = sum(np.abs(np.gradient(v, d["t"])) for v in d["q"].values()); tm = d["t_abs"][int(np.argmax(np.convolve(qd, np.ones(50), "same")))]
    t0 = max(c["rgb_t"][idx[0]], min(tm - max_s / 2, c["rgb_t"][idx[-1]] - max_s)); t1 = min(c["rgb_t"][idx[-1]], t0 + max_s)
    for tt in np.arange(t0, t1, 1.0 / FPS):
        j = idx[np.argmin(np.abs(c["rgb_t"][idx] - tt))]; img = cv2.imread(c["rgb"][j]); i = frame_index(P, c["rgb_t"][j])
        R = overlay(P, img, i, c["rgb_t"][j]); L = img.copy()
        put(L, f"REAL: RBO camera, {P['seq']}", (10, 24), 0.6); put(L, "t = %.1f s" % d["t"][i], (10, 470), 0.5, GREY)
        put(R, "REPLAY: dataset URDF + recorded joint states", (10, 24), 0.55)
        put(R, "green = part placed from mocap marker   red = part placed by model", (10, 448), 0.46, WHITE); put(R, "blue = base   yellow = gap", (10, 470), 0.48, GREY)
        top = np.full((90, 1280, 3), 18, np.uint8); put(top, notes[0], (16, 32), 0.6, WHITE); put(top, notes[1], (16, 62), 0.48, GREY)
        frames.append(np.vstack([top, np.hstack([L, R]), strip(P, i)]))
    return frames


def clip(out, seqs):
    lag = json.load(open(f"{RES}/diag_lag.json")); g = {r["seq"]: r for r in json.load(open(f"{RES}/gate0_summary.json"))["results"]}
    F = card([("Motivation visualisation of the earlier RBO Gate 0 evaluation", 0.85, WHITE),
              ("NOT a MOSAIC result. No new model was trained or fitted.", 0.7, YEL),
              ("Left: real RBO camera footage.", 0.6, GREY),
              ("Right: replay of the dataset's own object model (per-date URDF)", 0.6, GREY),
              ("driven by the recorded joint states and base-marker pose.", 0.6, GREY),
              ("Data: Martin-Martin, Eppner, Brock, IJRR 2019, CC BY 4.0 (Zenodo 1036660)", 0.5, GREY)], FPS * 5)
    stats = []
    for s in seqs:
        P = prepare(s); p = worst(P); com = P["row"]["comment"].strip()
        b = [v["b_0"] for k, v in lag.items() if k.startswith(s + "_") and isinstance(v, dict) and "b_0" in v]
        n1 = f"{s}: Gate 0 FAIL ({', '.join(g[s]['fail'])})"
        n2 = f"part rb{p['k']}: median error {np.median(p['err_mm']):.1f} mm / {np.median(p['err_deg']):.0f} deg (limit 5 mm / 3 deg)"
        n2 += f"; fitted damping b = {', '.join('%.1f' % x for x in b)}" if b else ""
        if np.median(p["err_deg"]) > 90:
            why = [(f"The model's marker frame and the measured marker frame differ by about {np.median(p['err_deg']):.0f} deg.", 0.55, WHITE),
                   ("The replayed geometry (red) lines up with the camera; the part placed from mocap (green) does not:", 0.55, GREY),
                   ("a frame-definition / calibration inconsistency inside the object model, not wrong joint motion.", 0.55, GREY)]
        else:
            why = [(f"The model replay deviates from the measured part by {np.median(p['err_mm']):.1f} mm (limit 5 mm).", 0.55, WHITE)]
        F += card([(f"Sequence {s}", 0.9, WHITE), (n1.split(': ', 1)[1], 0.6, YEL),
                   (f"Dataset annotation: \"{com}\"" if com else "Dataset annotation: (none)", 0.55, GREY)] + why, FPS * 4)
        F += segment(P, (n1, n2))
        stats.append(dict(seq=s, parts={f"rb{q['k']}": dict(mm=float(np.median(q["err_mm"])), deg=float(np.median(q["err_deg"]))) for q in P["parts"]},
                          b_0=b, fail=g[s]["fail"], dataset_comment=com))
    F += card([("What this shows", 0.85, WHITE),
               ("The dataset's single object model is inconsistent with its own measurements:", 0.55, GREY),
               ("marker frames that disagree by about 180 deg, millimetre-to-centimetre offsets,", 0.55, GREY),
               ("and friction fits with negative (non-physical) damping. These are model inconsistencies, not sensor noise.", 0.55, GREY),
               ("Gate 0 passed only 2 of 78 sequences; its criteria were not changed.", 0.55, YEL),
               ("This motivates explicit model uncertainty. It does not evaluate MOSAIC.", 0.6, WHITE)], FPS * 6)
    H, W = F[0].shape[:2]; tmp = out + ".raw.avi"; vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
    for f in F:
        vw.write(f if f.shape[:2] == (H, W) else cv2.resize(f, (W, H)))
    vw.release(); json.dump(stats, open(out + ".json", "w"), indent=1)
    print("frames", len(F), "seconds %.1f" % (len(F) / FPS)); return tmp


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check(sys.argv[2])
    else:
        print(clip(sys.argv[2], sys.argv[3:]))
