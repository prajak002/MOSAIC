"""Slice-1 audit (read-only on frozen results): per-scene errors, bootstrap 95% CIs on gate differences, and why G3 failed."""
import json, glob, numpy as np, torch
from train import Net, load, truth, metrics, batched, gauss_world
dev = "cuda:0"; rng = np.random.default_rng(0); out = {}
def per_scene(kind, split):
    D, b = load(split); G = truth(D, b); E = []
    for f in sorted(glob.glob(f"runs/{kind}_s*.pt")):
        m = Net(kind).to(dev); m.load_state_dict(torch.load(f)); m.eval(); E.append(metrics(batched(m, b, dev), G)["per_scene"])
    return np.mean(E, 0)
def boot(a, b, n=5000):  # relative gain 1 - mean(a)/mean(b), paired bootstrap over scenes
    idx = rng.integers(0, len(a), (n, len(a))); g = 1 - a[idx].mean(1) / b[idx].mean(1); return [float(np.percentile(g, 2.5)), float(1 - a.mean() / b.mean()), float(np.percentile(g, 97.5))]
E = {k: per_scene(k, "test_id") for k in ("M0", "N1", "N2", "N3", "N4", "H1")}
D, b = load("test_id"); G = truth(D, b)
for nm in ("p1", "p2"):
    E[nm.upper()] = metrics(gauss_world(torch.tensor(np.load(f"data/test_id_{nm}.npz")["box_c"]), b["loc"]), G)["per_scene"]
out["ci_gain"] = {"G1 N3 vs N2": boot(E["N3"], E["N2"]), "G2 N4 vs M0": boot(E["N4"], E["M0"]), "G3 H1 vs N4": boot(E["H1"], E["N4"]), "P2 vs N4": boot(E["P2"], E["N4"])}
# why G3 failed: does H1 beat N4 where P1 (its base) is good?
q = np.quantile(E["P1"], [0, 1/3, 2/3, 1]); out["H1_vs_N4_by_P1_tercile"] = []
for i in range(3):
    s = (E["P1"] >= q[i]) & (E["P1"] <= q[i + 1]); out["H1_vs_N4_by_P1_tercile"].append(dict(P1_mm=float(E["P1"][s].mean()), H1=float(E["H1"][s].mean()), N4=float(E["N4"][s].mean())))
out["corr_H1_P1"] = float(np.corrcoef(E["H1"], E["P1"])[0, 1]); out["corr_N4_P1"] = float(np.corrcoef(E["N4"], E["P1"])[0, 1])
an = np.load("data/test_id_p1.npz")["a"]; out["P1_a_at_grid_max_frac"] = float((an >= 29.9).mean())
# residual variant with exact-engine base (diagnostic only, not a gate): how good is P2 when the factual push barely depends on mu?
out["P2_mu_rel_err_median"] = float(np.median(np.abs(np.log(np.load("data/test_id_p2.npz")["mu"]) - np.log(D["par"][:, 7]))))
json.dump(out, open("results_diag_slice1.json", "w"), indent=1); print(json.dumps(out, indent=1))
