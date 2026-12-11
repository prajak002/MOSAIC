"""Slice-2 gates (GATES_slice2.md) from results/eval_*.npz and results/atlas.json -> results/report2.json + printed tables.
Primary metric: per-Gaussian error (mm).  CIs: paired bootstrap over scenes of seed-averaged per-scene errors."""
import glob, json, os, numpy as np
rng = np.random.default_rng(0); HELD = ("test_mu_lo", "test_heavy", "test_g"); SPL = ("test_id",) + HELD
LEARN = ("E1", "E2", "E3", "E4", "E5", "E7", "E8")


def per_scene(kind, sp, key="gauss_mm"):
    fs = sorted(glob.glob(f"results/eval_{kind}_s*.npz"))
    return np.mean([np.load(f)[f"{sp}/{key}"] for f in fs], 0) if fs else None


def gain(a, b, n=5000):
    idx = rng.integers(0, len(a), (n, len(a))); g = 1 - a[idx].mean(1) / b[idx].mean(1)
    return dict(gain=float(1 - a.mean() / b.mean()), lo=float(np.percentile(g, 2.5)), hi=float(np.percentile(g, 97.5)))


def held(kind, key="gauss_mm"):
    return np.concatenate([per_scene(kind, s, key) for s in HELD])


R = {"table": {}}
for k in LEARN:
    if per_scene(k, "test_id") is not None:
        n = len(glob.glob(f"results/eval_{k}_s*.npz"))
        R["table"][k] = {sp: {m: float(per_scene(k, sp, m).mean()) for m in ("gauss_mm", "traj_mm", "chamfer_mm", "coll_ok", "psnr", "ssim", "lpips")} for sp in SPL}
        R["table"][k]["seeds"] = n; sd = [float(np.load(f)["test_id/gauss_mm"].mean()) for f in sorted(glob.glob(f"results/eval_{k}_s*.npz"))]; R["table"][k]["seed_std_id"] = float(np.std(sd))
for t in ("amort", "refined"):
    f = f"results/eval_E6{t}.npz"
    if os.path.exists(f):
        Z = np.load(f); R["table"][f"E6{t}"] = {sp: {m: float(Z[f"{sp}/{m}"].mean()) for m in ("gauss_mm", "traj_mm", "chamfer_mm", "coll_ok", "psnr", "ssim", "lpips")} for sp in SPL if f"{sp}/gauss_mm" in Z}
G = {}
try:
    ari = per_scene("E5", "test_id", "ari"); G["S1_structure"] = dict(ari=float(ari.mean()), passed=bool(ari.mean() >= 0.8))
except Exception as ex:
    G.setdefault("missing", []).append("block0: " + repr(ex))
try:
    g2 = gain(held("E5"), held("E4")); G["S2_structure_transfer"] = dict(**g2, passed=bool(g2["gain"] >= 0.15 and g2["lo"] > 0))
except Exception as ex:
    G.setdefault("missing", []).append("block1: " + repr(ex))
try:
    best_vis = min(("E2", "E3"), key=lambda k: per_scene(k, "test_id", "traj_mm").mean())
    g3 = gain(per_scene(best_vis, "test_id", "traj_mm"), per_scene("E1", "test_id", "traj_mm")); G["S3_visual"] = dict(model=best_vis, **g3, passed=bool(g3["gain"] >= 0.10 and g3["lo"] > 0))
except Exception as ex:
    G.setdefault("missing", []).append("block2: " + repr(ex))
try:
    if os.path.exists("results/eval_E6refined.npz"):
        Z = np.load("results/eval_E6refined.npz"); A = np.load("results/eval_E6amort.npz"); idx = Z["test_id/idx"]
        mu_ref, mu_am = Z["test_id/phy_abs_log_err"][:, 0], A["test_id/phy_abs_log_err"][idx, 0]
        best15 = min(("E1", "E2", "E3", "E4", "E5"), key=lambda k: per_scene(k, "test_id").mean())
        g4 = gain(Z["test_id/gauss_mm"], per_scene(best15, "test_id")[idx])
        G["S4_inference"] = dict(mu_err_amort=float(mu_am.mean()), mu_err_refined=float(mu_ref.mean()), mu_gain=float(1 - mu_ref.mean() / mu_am.mean()),
                                 vs=best15, **g4, n=int(len(idx)), passed=bool(1 - mu_ref.mean() / mu_am.mean() >= 0.20 and g4["gain"] >= 0.20))
        G["S4_inference"]["all_param_err"] = dict(amort=A["test_id/phy_abs_log_err"][idx].mean(0).tolist(), refined=Z["test_id/phy_abs_log_err"].mean(0).tolist())
except Exception as ex:
    G.setdefault("missing", []).append("block3: " + repr(ex))
try:
    g5 = gain(held("E7"), held("E8")); best15h = min(("E1", "E2", "E3", "E4", "E5"), key=lambda k: held(k).mean()); g5b = gain(held("E7"), held(best15h))
    G["S5_transfer"] = dict(vs_E8=g5, vs_best=best15h, vs_best_gain=g5b, passed=bool(g5["gain"] >= 0.20 and g5["lo"] > 0 and g5b["gain"] > 0))
except Exception as ex:
    G.setdefault("missing", []).append("block4: " + repr(ex))
try:
    if os.path.exists("results/atlas.json"):
        At = json.load(open("results/atlas.json")); runs = {k: v for k, v in At.items() if k.startswith("runs/")}
        e7 = [v for k, v in runs.items() if "E7" in k]
        if e7:
            cut = float(np.mean([v["physics_intervention_mu_mm"]["cut"] for v in e7])); cutm = float(np.mean([v["physics_intervention_mA1_mm"]["cut"] for v in e7]))
            G["S6_intervention"] = dict(mu_cut=cut, mA1_cut=cutm, passed=bool(cut >= 0.30))
        best = None
        for k, v in runs.items():
            ok = v["probe_r2"]["log_mu"] >= At["raw_probe_r2"]["log_mu"] + 0.05 and v["rank1_cut"] >= 0.30
            best = (k, v["probe_r2"]["log_mu"], v["rank1_cut"], ok) if best is None or ok else best
        G["S7_atlas"] = dict(raw_r2=At["raw_probe_r2"]["log_mu"], per_run={k: dict(r2=v["probe_r2"]["log_mu"], rank1_cut=v["rank1_cut"], patch_cut=v["patch_cut"]) for k, v in runs.items()},
                             passed=bool(any(v["probe_r2"]["log_mu"] >= At["raw_probe_r2"]["log_mu"] + 0.05 and v["rank1_cut"] >= 0.30 for v in runs.values())))
except Exception as ex:
    G.setdefault("missing", []).append("block5: " + repr(ex))
R["gates"] = G; json.dump(R, open("results/report2.json", "w"), indent=1)
print(f"{'model':10s}" + "".join(f"{s:>13s}" for s in SPL) + "   traj_id  chamf_id  coll_id  psnr  ssim  lpips")
for k, v in R["table"].items():
    print(f"{k:10s}" + "".join(f"{v[s]['gauss_mm']:13.2f}" if s in v else f"{'-':>13s}" for s in SPL) + f"  {v['test_id']['traj_mm']:7.2f}  {v['test_id']['chamfer_mm']:7.2f}  {v['test_id']['coll_ok']:6.3f}  {v['test_id']['psnr']:5.2f} {v['test_id']['ssim']:5.3f} {v['test_id']['lpips']:5.3f}")
print(json.dumps(G, indent=1))
