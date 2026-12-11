"""G5: probes on the learned latent z, and causal interventions on z checked against MuJoCo re-simulation.
python interp.py MODEL GPU   (MODEL = N1 or N3; uses every seed found in runs/)"""
import sys, glob, json, numpy as np, torch
from train import Net, load, features, anal_cached, truth, metrics, batched


def ridge_fit(X, y, Xv, yv):
    mu, sd = X.mean(0), X.std(0) + 1e-6; Xs, Xvs = (X - mu) / sd, (Xv - mu) / sd; best = None
    for a in 10.0 ** np.arange(-3, 5):
        w = np.linalg.solve(Xs.T @ Xs + a * len(X) * np.eye(X.shape[1]) / 1000, Xs.T @ (y - y.mean()))
        r2 = 1 - np.mean((Xvs @ w + y.mean() - yv) ** 2) / np.var(yv)
        if best is None or r2 > best[0]:
            best = (r2, w, a)
    w = best[1]; return lambda Z: ((Z - mu) / sd) @ w + y.mean(), w / sd       # predictor, weights in raw z units


def r2(p, y): return float(1 - np.mean((p - y) ** 2) / np.var(y))


def zs(model, b, dev):
    out = []
    for i in range(0, len(b["o"]), 2000):
        with torch.no_grad():
            out.append(model.encode({k: v[i:i + 2000].to(dev) for k, v in b.items()}).cpu())
    return torch.cat(out)


if __name__ == "__main__":
    kind, dev = sys.argv[1], f"cuda:{sys.argv[2]}"
    Dtr, btr = load("train"); Dv, bv = load("val"); Dt, bt = load("test_id")
    raw = lambda D, b: torch.cat([b["fact"].flatten(1), b["stat"]], 1).numpy()
    y = {n: (np.log(D["par"][:, 7]), np.log(D["par"][:, 6])) for n, D in (("tr", Dtr), ("v", Dv), ("t", Dt))}
    out = {}
    pr_mu, _ = ridge_fit(raw(Dtr, btr), y["tr"][0], raw(Dv, bv), y["v"][0]); pr_m, _ = ridge_fit(raw(Dtr, btr), y["tr"][1], raw(Dv, bv), y["v"][1])
    out["raw_probe_r2"] = dict(log_mu=r2(pr_mu(raw(Dt, bt)), y["t"][0]), log_m=r2(pr_m(raw(Dt, bt)), y["t"][1]))
    b2 = features(Dt, anal_cached("test_id", Dt), box_f=Dt["box_f2"], ee_f=Dt["ee_f2"])          # same scenes, factual at mu2
    G1, G2 = truth(Dt, bt, "box_c"), truth(Dt, bt, "box_c2")
    for f in sorted(glob.glob(f"runs/{kind}_s*.pt")):
        model = Net(kind).to(dev); model.load_state_dict(torch.load(f)); model.eval()
        Ztr, Zv, Zt, Z2 = (zs(model, b, dev).numpy() for b in (btr, bv, bt, b2))
        p_mu, w_mu = ridge_fit(Ztr, y["tr"][0], Zv, y["v"][0]); p_m, _ = ridge_fit(Ztr, y["tr"][1], Zv, y["v"][1])
        r = dict(z_probe_r2=dict(log_mu=r2(p_mu(Zt), y["t"][0]), log_m=r2(p_m(Zt), y["t"][1])))
        P0 = batched(model, bt, dev, z=torch.tensor(Zt)); Pp = batched(model, bt, dev, z=torch.tensor(Z2))
        dlog = np.log(Dt["mu2"]) - p_mu(Zt); Zs = Zt + dlog[:, None] * w_mu[None] / (w_mu @ w_mu)                 # rank-1 steer along probe direction
        Ps = batched(model, bt, dev, z=torch.tensor(Zs, dtype=torch.float32))
        e = lambda P, G: metrics(P, G)["gauss_mm"]
        r["vs_mu2_truth_mm"] = dict(no_patch=e(P0, G2), full_z_patch=e(Pp, G2), rank1_steer=e(Ps, G2))
        r["full_patch_cut"] = 1 - r["vs_mu2_truth_mm"]["full_z_patch"] / r["vs_mu2_truth_mm"]["no_patch"]
        r["rank1_cut"] = 1 - r["vs_mu2_truth_mm"]["rank1_steer"] / r["vs_mu2_truth_mm"]["no_patch"]
        r["truth_shift_mm"] = e(G1, G2)                                                  # how much mu -> mu2 changes the true outcome
        d_true = (G2[:, -1] - G1[:, -1]).mean(1).norm(dim=-1).numpy(); d_pred = (Pp[:, -1] - P0[:, -1]).mean(1).norm(dim=-1).numpy()
        d_st = (Ps[:, -1] - P0[:, -1]).mean(1).norm(dim=-1).numpy()
        r["final_shift_corr"] = dict(full_patch=float(np.corrcoef(d_true, d_pred)[0, 1]), rank1=float(np.corrcoef(d_true, d_st)[0, 1]))
        out[f] = r; print(f, json.dumps(r, indent=1), flush=True)
    json.dump(out, open(f"runs/interp_{kind}.json", "w"), indent=1)
