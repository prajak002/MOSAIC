"""Collect every model on every split, evaluate the pre-registered gates (GATES.md), write results/mosaic_slice1.json."""
import glob, json, numpy as np, torch
from train import load, truth, gauss_world, metrics

SPL = ("test_id", "test_lo", "test_hi"); LEARN = ("M0", "N1", "N2", "N3", "N4", "H1"); NEURAL = ("N1", "N2", "N3", "N4")
R = {}
for k in LEARN:
    runs = [json.load(open(f)) for f in sorted(glob.glob(f"runs/{k}_s*.json"))]
    if runs:
        R[k] = {s: {m: (float(np.mean([r[s][m] for r in runs])), float(np.std([r[s][m] for r in runs]))) for m in runs[0][s]} for s in SPL}
        R[k]["n_seeds"] = len(runs)
for name, key in (("P1", "p1"), ("P2", "p2"), ("static", None)):
    R[name] = {}
    for s in SPL:
        D, b = load(s); G = truth(D, b)
        if key is None:
            P = torch.tensor(D["box_c"][:, :1]).expand(-1, 75, -1)
        else:
            try:
                P = torch.tensor(np.load(f"data/{s}_{key}.npz")["box_c"])
            except FileNotFoundError:
                continue
        m = metrics(gauss_world(P, b["loc"]), G); m.pop("per_scene"); R[name][s] = {k: (v, 0.0) for k, v in m.items()}
g = lambda k, s="test_id", m="gauss_mm": R[k][s][m][0]
best_neural = min(NEURAL, key=lambda k: g(k)); best_learn = min([k for k in LEARN if k != "M0"], key=lambda k: g(k))
gates = {
    "G1_binding": dict(N3=g("N3"), N2=g("N2"), gain=1 - g("N3") / g("N2"), N2_rigid_mm=g("N2", m="rigid_mm"),
                       passed=bool(1 - g("N3") / g("N2") >= 0.20 and g("N2", m="rigid_mm") > 2)),
    "G2_context": dict(best=best_learn, best_mm=g(best_learn), M0=g("M0"), gain=1 - g(best_learn) / g("M0"), passed=bool(1 - g(best_learn) / g("M0") >= 0.25)),
    "G3_mechanism": dict(H1=g("H1"), best_neural=best_neural, best_neural_mm=g(best_neural), gain=1 - g("H1") / g(best_neural),
                         passed=bool(1 - g("H1") / g(best_neural) >= 0.20)),
}
gr = {k: {s: g(k, s) / g(k) for s in ("test_lo", "test_hi")} for k in ("H1", best_neural)}
gates["G4_ood"] = dict(growth=gr, passed=bool(max(gr["H1"].values()) <= 2 and min(gr[best_neural].values()) > 2))
try:
    I = json.load(open("runs/interp_N1.json")); rs = [v for k, v in I.items() if k.startswith("runs/")]; raw = I["raw_probe_r2"]["log_mu"]
    zr = float(np.mean([r["z_probe_r2"]["log_mu"] for r in rs])); cut = float(np.mean([r["full_patch_cut"] for r in rs]))
    gates["G5_interp"] = dict(z_probe_r2=zr, raw_probe_r2=raw, full_patch_cut=cut, rank1_cut=float(np.mean([r["rank1_cut"] for r in rs])),
                              passed=bool(zr >= raw + 0.10 and cut >= 0.30))
except FileNotFoundError:
    pass
json.dump(dict(results=R, gates=gates), open("results_slice1.json", "w"), indent=1)
print("model   " + "  ".join(f"{s:>22}" for s in SPL))
for k in R:
    if "test_id" in R[k]:
        print(f"{k:7} " + "  ".join(f"{R[k][s]['gauss_mm'][0]:7.2f}±{R[k][s]['gauss_mm'][1]:4.2f} rig {R[k][s]['rigid_mm'][0]:5.2f}" for s in SPL if s in R[k]))
print(json.dumps(gates, indent=1))
