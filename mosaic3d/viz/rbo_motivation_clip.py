"""Motivation clip: real RBO footage vs. replay of the dataset's EXISTING object model (URDF forward kinematics).
NOT a MOSAIC result. No model is trained or fitted here:
  * replay = dataset URDF (per-date configuration shipped with RBO) driven by the dataset's recorded joint states and the
    recorded base-marker pose, exactly the computation of Gate 0's URDF-vs-mocap check (gate0.py, unchanged);
  * observed = motion-capture pose of the moving part's marker;
  * the fitted damping values quoted on screen are read from the existing results/diag_lag.json (Gate 0 diagnostics).
Usage (laptop CPU):
  RBO_ROOT=<rbo_root> python viz/rbo_motivation_clip.py check <seq>      # writes overlay check frames, prints alignment stats
  RBO_ROOT=<rbo_root> python viz/rbo_motivation_clip.py clip <out.mp4> seq1 seq2 seq3
"""
import os, sys, json, glob, numpy as np, cv2
from scipy.spatial.transform import Rotation as Rot
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import rbo  # noqa: E402  (RBO_ROOT read from env)
import gate0  # noqa: E402  (helpers only; nothing runs on import)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(HERE, "results")
OPT = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]], float)  # ROS camera_link -> optical (z fwd)
GREEN, RED, WHITE, GREY, YEL = (90, 220, 90), (70, 70, 240), (245, 245, 245), (160, 160, 160), (60, 210, 240)


def interp_T(ts, P, Q, t):
    Qc = Q.copy()
    for i in range(1, len(Qc)):
        if Qc[i] @ Qc[i - 1] < 0:
            Qc[i] = -Qc[i]
    p = np.array([np.interp(t, ts, P[:, k]) for k in range(3)]); q = np.array([np.interp(t, ts, Qc[:, k]) for k in range(4)])
    return rbo.T_from(p, q / np.linalg.norm(q))


def prepare(seq):
    row = rbo.index_rows()[seq]; d = rbo.load(f"{rbo.ROOT}/seq/{seq}_o", row); m = d["model"]
    inv = {v: k for k, v in m["link_ids"].items()}; mid_base = inv[0]
    k_mov = [k for k in inv if k != 0][0]; mid_mov = inv[k_mov]
    Tb, Tm = d["poses"][mid_base], d["poses"][mid_mov]
    # fixed transform link -> marker, from the model at q = 0
    T0 = rbo.fk_marker_pred(m, np.eye(4), {}); T_link_marker = np.linalg.inv(T0[f"rb{k_mov}"]) @ T0[f"rb{k_mov}_marker"]
    pred_marker, pred_link, meas_link, err_mm, err_deg = [], [], [], [], []
    for i in range(len(d["t"])):
        F = rbo.fk_marker_pred(m, Tb[i], {n: v[i] for n, v in d["q"].items()})
        pm = F[f"rb{k_mov}_marker"]; pred_marker.append(pm); pred_link.append(F[f"rb{k_mov}"])
        meas_link.append(Tm[i] @ np.linalg.inv(T_link_marker))
        err_mm.append(np.linalg.norm(pm[:3, 3] - Tm[i][:3, 3]) * 1e3)
        err_deg.append(np.degrees(Rot.from_matrix(pm[:3, :3].T @ Tm[i][:3, :3]).magnitude()))
    vis = {name: (Tv, path) for name, Tv, path in gate0.link_visuals(m)}
    mov_mesh = vis.get(f"rb{k_mov}"); base_mesh = vis.get("rb0")
    cam = d["cam"]
    return dict(seq=seq, d=d, k=k_mov, Tb=Tb, Tm=Tm, pred_marker=np.array(pred_marker), pred_link=np.array(pred_link),
                meas_link=np.array(meas_link), err_mm=np.array(err_mm), err_deg=np.array(err_deg), mov_mesh=mov_mesh, base_mesh=base_mesh,
                cam=cam, q=d["q"])


def cam_T(P, i_t):
    c = P["cam"]; return interp_T(c["tf_t"], c["tf_P"], c["tf_Q"], i_t)


def project(P, Twc, X, opt=True):
    Tcw = np.linalg.inv(Twc @ (OPT if opt else np.eye(4))); Xc = (Tcw[:3, :3] @ X.T).T + Tcw[:3, 3]
    ok = Xc[:, 2] > 0.05; uv = (P["cam"]["K"] @ Xc[ok].T).T; uv = uv[:, :2] / uv[:, 2:3]; return uv, ok


def mesh_world(P, which, T_link):
    if which is None:
        return None
    Tv, path = which; X = gate0.mesh_pts(path, 2500); T = T_link @ Tv; return (T[:3, :3] @ X.T).T + T[:3, 3]


def frame_index(P, t_abs):
    return int(np.clip(np.searchsorted(P["d"]["t_abs"], t_abs), 0, len(P["d"]["t_abs"]) - 1))


def draw_pts(img, uv, col, r=1):
    H, W = img.shape[:2]
    for u, v in uv.astype(int):
        if 0 <= u < W and 0 <= v < H:
            cv2.circle(img, (u, v), r, col, -1, cv2.LINE_AA)


def overlay(P, img, i, t_img, opt=True):
    Twc = cam_T(P, t_img); out = (img * 0.55).astype(np.uint8)
    Xb = None
    Xm = mesh_world(P, P["mov_mesh"], P["meas_link"][i]); Xp = mesh_world(P, P["mov_mesh"], P["pred_link"][i])
    if Xm is not None:
        uv, _ = project(P, Twc, Xm, opt); draw_pts(out, uv, GREEN)
    if Xp is not None:
        uv, _ = project(P, Twc, Xp, opt); draw_pts(out, uv, RED)
    a, _ = project(P, Twc, P["Tm"][i][None, :3, 3], opt); b, _ = project(P, Twc, P["pred_marker"][i][None, :3, 3], opt)
    if len(a) and len(b):
        cv2.line(out, tuple(a[0].astype(int)), tuple(b[0].astype(int)), YEL, 2, cv2.LINE_AA)
        cv2.circle(out, tuple(a[0].astype(int)), 6, GREEN, 2, cv2.LINE_AA); cv2.circle(out, tuple(b[0].astype(int)), 6, RED, 2, cv2.LINE_AA)
    return out, Xb


def check(seq):
    P = prepare(seq); c = P["cam"]; d = P["d"]
    print(seq, "frames", len(c["rgb"]), "rgb_t", c["rgb_t"][[0, -1]], "joint_t", d["t_abs"][[0, -1]], "cam child", c["tf_child"])
    print("FK err mm median %.1f p95 %.1f | deg median %.1f" % (np.median(P["err_mm"]), np.percentile(P["err_mm"], 95), np.median(P["err_deg"])))
    os.makedirs("check", exist_ok=True)
    for j in np.linspace(0, len(c["rgb"]) - 1, 3).astype(int):
        img = cv2.imread(c["rgb"][j]); i = frame_index(P, c["rgb_t"][j])
        for opt in (True, False):
            o, _ = overlay(P, img, i, c["rgb_t"][j], opt); cv2.imwrite(f"check/{seq}_{j}_{'opt' if opt else 'link'}.png", np.hstack([img, o]))


def put(img, s, xy, scale=0.55, col=WHITE, th=1):
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th + 3, cv2.LINE_AA); cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)


def strip(P, i, W=1280, H=150, thr=5.0):
    S = np.full((H, W, 3), 22, np.uint8); t = P["d"]["t"]; e = P["err_mm"]; ymax = max(10.0, np.percentile(e, 99) * 1.15)
    X = lambda tt: int(60 + (tt - t[0]) / (t[-1] - t[0]) * (W - 80)); Y = lambda v: int(H - 25 - min(v, ymax) / ymax * (H - 50))
    cv2.line(S, (60, Y(thr)), (W - 20, Y(thr)), GREY, 1, cv2.LINE_AA); put(S, "Gate 0 threshold 5 mm", (W - 230, Y(thr) - 6), 0.45, GREY)
    pts = np.array([[X(a), Y(b)] for a, b in zip(t[::3], e[::3])], np.int32); cv2.polylines(S, [pts], False, YEL, 2, cv2.LINE_AA)
    cv2.line(S, (X(t[i]), 20), (X(t[i]), H - 25), WHITE, 1); put(S, "%.1f mm" % e[i], (X(t[i]) + 6, 38), 0.5, WHITE)
    put(S, "marker position error: URDF replay vs motion capture (mm)", (60, 16), 0.45, GREY); put(S, "0", (40, Y(0) + 4), 0.4, GREY); put(S, "%d" % ymax, (18, Y(ymax) + 4), 0.4, GREY)
    return S


def card(lines, frames, W=1280, H=720):
    out = []
    for _ in range(frames):
        img = np.full((H, W, 3), 18, np.uint8); y = H // 2 - 30 * len(lines) // 2
        for s, sc, col in lines:
            (w, _), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, sc, 1); put(img, s, ((W - w) // 2, y), sc, col); y += int(44 * sc + 18)
        out.append(img)
    return out


def segment(P, notes, fps=15, max_s=13.0):
    c = P["cam"]; d = P["d"]; frames = []
    keep = (c["rgb_t"] >= d["t_abs"][0]) & (c["rgb_t"] <= d["t_abs"][-1]); idx = np.where(keep)[0]
    qv = np.abs(np.gradient(next(iter(d["q"].values())), d["t"])); tm = d["t_abs"][np.argmax(qv)]           # centre on motion
    t0 = max(c["rgb_t"][idx[0]], tm - max_s / 2); t1 = min(c["rgb_t"][idx[-1]], t0 + max_s)
    for tt in np.arange(t0, t1, 1.0 / fps):
        j = idx[np.argmin(np.abs(c["rgb_t"][idx] - tt))]; img = cv2.imread(c["rgb"][j]); i = frame_index(P, c["rgb_t"][j])
        o, _ = overlay(P, img, i, c["rgb_t"][j]); L = img.copy()
        put(L, "REAL: RBO camera (%s)" % P["seq"], (10, 24), 0.6); put(o, "REPLAY: dataset URDF + recorded joint states", (10, 24), 0.55)
        put(o, "green = measured part pose (mocap)", (10, 448), 0.48, GREEN); put(o, "red = existing-model replay", (10, 470), 0.48, RED)
        top = np.full((90, 1280, 3), 18, np.uint8); put(top, notes[0], (16, 32), 0.62, WHITE); put(top, notes[1], (16, 62), 0.5, GREY)
        frames.append(np.vstack([top, np.hstack([L, o]), strip(P, i)]))
    return frames


def clip(out, seqs):
    lag = json.load(open(f"{RES}/diag_lag.json")); g = {r["seq"]: r for r in json.load(open(f"{RES}/gate0_summary.json"))["results"]}
    F = card([("Motivation visualisation - earlier RBO Gate 0 evaluation", 0.9, WHITE), ("NOT a MOSAIC result. No new model fitted.", 0.7, YEL),
              ("Left: real RBO footage. Right: replay of the dataset's existing object model", 0.6, GREY),
              ("(per-date URDF driven by recorded joint states and base-marker pose).", 0.6, GREY),
              ("Martin-Martin et al., IJRR 2019, CC BY 4.0, Zenodo 1036660", 0.5, GREY)], 15 * 5)
    stats = []
    for s in seqs:
        P = prepare(s); b = [v["b_0"] for k, v in lag.items() if k.startswith(s + "_") and isinstance(v, dict) and "b_0" in v]
        med, dg = np.median(P["err_mm"]), np.median(P["err_deg"]); fails = ", ".join(g[s]["fail"])
        n1 = "%s - Gate 0: FAIL (%s)" % (s, fails)
        n2 = "median marker error %.1f mm / %.1f deg (threshold 5 mm / 3 deg)" % (med, dg) + ("; fitted damping b = %s (negative = invalid)" % ", ".join("%.1f" % x for x in b) if b else "")
        F += segment(P, (n1, n2)); stats.append(dict(seq=s, fk_mm_median=float(med), fk_deg_median=float(dg), b_0=b, fail=g[s]["fail"]))
    F += card([("What this shows", 0.9, WHITE),
               ("The existing single object model does not reproduce the measured part motion:", 0.6, GREY),
               ("geometry/marker offsets and invalid friction fits, not sensor noise.", 0.6, GREY),
               ("Gate 0 failed on 76 of 78 sequences; criteria unchanged.", 0.6, YEL),
               ("This motivates set-valued twins. It does not evaluate MOSAIC.", 0.6, WHITE)], 15 * 6)
    tmp = out + ".raw.avi"; H, W = F[0].shape[:2]; vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"MJPG"), 15, (W, H))
    for f in F:
        vw.write(cv2.resize(f, (W, H)))
    vw.release(); json.dump(stats, open(out + ".json", "w"), indent=1); print("frames", len(F), "seconds", len(F) / 15, stats)
    return tmp


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check(sys.argv[2])
    else:
        print(clip(sys.argv[2], sys.argv[3:]))
