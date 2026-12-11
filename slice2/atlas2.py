"""Physics Atlas (S6, S7) on test_id, for E5 and E7 (all seeds).  python atlas2.py GPU -> results/atlas.json
- Linear probes of the shared latent for log mu, mA1, mA2, mB, dh and contact, against a probe on the raw factual tracks.
- Rank-1 steering of the latent along the mu probe direction; full activation patching from the same scene at the new mu.
- E7 physics-pathway interventions: change only the inferred mu (or mA1) and the simulator input made with it.
- Ablations: physics embedding, simulator input, slot interaction (attention across bodies).
Every intervention is scored against MuJoCo's re-simulation of the scene with the changed parameter."""
import sys, glob, os, json, numpy as np, torch
from model2 import Data, make, predict, CFG, TI, S, phy_norm, PHY_MEAN, PHY_STD
from gs2 import local_gaussians, world, NB, NG

dev = f"cuda:{sys.argv[1]}"; BID = np.repeat(np.arange(NB), NG); NAMES = ("log_mu", "log_mA1", "log_mA2", "log_mB", "log_dh", "contact")


def ridge(X, y, Xv, yv, Xt):
    m, sd = X.mean(0), X.std(0) + 1e-6; Z, Zv, Zt = (X - m) / sd, (Xv - m) / sd, (Xt - m) / sd; best = None
    for a in 10.0 ** np.arange(-2, 5):
        w = np.linalg.solve(Z.T @ Z + a * np.eye(Z.shape[1]), Z.T @ (y - y.mean())); r = 1 - np.mean((Zv @ w + y.mean() - yv) ** 2) / np.var(yv)
        if best is None or r > best[0]:
            best = (r, w)
    w = best[1]; return Zt @ w + y.mean(), w / sd, m


def r2(p, y): return float(1 - np.mean((p - y) ** 2) / np.var(y))


def targets(D): return np.concatenate([np.log(D["phy"][:, :5]), D["hit_c"][:, None].astype(np.float32)], 1)


def raw(D): return np.concatenate([(D["pose_f"][:, TI] - D["pose_f"][:, :1]).reshape(len(D["geo"]), -1), D["tip_f"][:, TI].reshape(len(D["geo"]), -1), D["geo"]], 1)


def gerr(P, data, poses):
    mu, half, zb = local_gaussians(data.geo); T = world(mu, zb, torch.tensor(poses[:, TI], device=dev))[0][..., :2].cpu().numpy()
    return float(np.linalg.norm(P - T, axis=-1).mean() * 1000)


def with_factual(data, pose_f):
    d = Data.__new__(Data); d.__dict__.update(data.__dict__); d.pf = torch.tensor(pose_f[:, TI], device=dev); return d


if __name__ == "__main__":
    tr, va, te = Data("data/train.npz", dev), Data("data/val.npz", dev), None; Dt = np.load("data/test_id.npz")
    ntr = min(8000, tr.n); itr = torch.arange(ntr, device=dev); iva = torch.arange(va.n, device=dev)
    Ytr, Yva, Yte = targets(tr.raw)[:ntr], targets(va.raw), targets(Dt)
    out = {"raw_probe_r2": {}}
    for j, n in enumerate(NAMES):
        out["raw_probe_r2"][n] = r2(ridge(raw(tr.raw)[:ntr], Ytr[:, j], raw(va.raw), Yva[:, j], raw(Dt))[0], Yte[:, j])
    print("raw", out["raw_probe_r2"], flush=True)
    for f in sorted(glob.glob("runs/E5_s*.pt") + glob.glob("runs/E7_s*.pt")):
        kind = os.path.basename(f).split("_")[0]; m = make(kind).to(dev); m.load_state_dict(torch.load(f, map_location=dev)); phys = CFG[kind][2]
        sim = (lambda s: f"data/{s}_sim_amort.npz") if phys else (lambda s: None)
        tr.sim = Data("data/train.npz", dev, sim("train")).sim if phys else None; va.sim = Data("data/val.npz", dev, sim("val")).sim if phys else None
        te = Data("data/test_id.npz", dev, sim("test_id")); ite = torch.arange(te.n, device=dev)
        Ztr, Zva = predict(m, tr, itr)["glob"], predict(m, va, iva)["glob"]; base = predict(m, te, ite); Zte = base["glob"]
        r = {"probe_r2": {}}
        for j, n in enumerate(NAMES):
            r["probe_r2"][n] = r2(ridge(Ztr, Ytr[:, j], Zva, Yva[:, j], Zte)[0], Yte[:, j])
        # interventions on mu (and mA1 for the physics pathway)
        truth_new = {k: Dt[f"pose_c_{k}"] for k in ("mu", "mA1")}
        mu_, half_, zb_ = local_gaussians(te.geo); T_old = world(mu_, zb_, te.pc)[0][..., :2].cpu().numpy()
        r["truth_shift_mm"] = {k: gerr(T_old, te, truth_new[k]) for k in truth_new}             # how much the change moves the real outcome
        e_no = {k: gerr(base["g"], te, truth_new[k]) for k in truth_new}; e_old = gerr(base["g"], te, Dt["pose_c"])
        pmu, w, _ = ridge(Ztr, Ytr[:, 0], Zva, Yva[:, 0], Zte); dl = np.log(Dt["new_mu"]) - pmu
        steer = torch.tensor(dl[:, None] * w[None] / (w @ w), dtype=torch.float32, device=dev)
        e_steer = gerr(predict(m, te, ite, steer=steer)["g"], te, truth_new["mu"])
        Zp = predict(m, with_factual(te, Dt["pose_f_mu"]), ite)["glob"]                    # activation patch: latent from the scene at new mu
        e_patch = gerr(predict(m, te, ite, steer=torch.tensor(Zp - Zte, device=dev))["g"], te, truth_new["mu"])
        r["mu_intervention_mm"] = dict(pred_vs_old_truth=e_old, no_change=e_no["mu"], rank1_steer=e_steer, full_patch=e_patch)
        r["rank1_cut"] = 1 - e_steer / e_no["mu"]; r["patch_cut"] = 1 - e_patch / e_no["mu"]
        if phys:
            Si = np.load("data/test_id_sim_amort.npz"); A = np.load("data/test_id_amort.npz")["phy"]
            for k, col in (("mu", 0), ("mA1", 1)):
                ph = phy_norm(np.concatenate([A, np.ones((len(A), 1))], 1)); ph[:, col] = (np.log(Dt[f"new_{k}"]) - PHY_MEAN[col]) / PHY_STD[col]
                ph_t = torch.tensor(ph, dtype=torch.float32, device=dev)
                te_new = Data("data/test_id.npz", dev); te_new.sim = torch.tensor(Si[f"pose_c_{k}"][:, TI], device=dev)
                e_both = gerr(predict(m, te_new, ite, phy_override=ph_t)["g"], te, truth_new[k])
                e_par = gerr(predict(m, te, ite, phy_override=ph_t)["g"], te, truth_new[k])
                e_sim = gerr(predict(m, te_new, ite)["g"], te, truth_new[k])
                r[f"physics_intervention_{k}_mm"] = dict(no_change=e_no[k], params_only=e_par, sim_only=e_sim, params_and_sim=e_both, cut=1 - e_both / e_no[k])
            # ablations of individual pathways (scored on the factual-action truth)
            te0 = Data("data/test_id.npz", dev); te0.sim = te.pf[:, :1].expand(-1, len(TI), -1, -1).contiguous()      # simulator input removed (bodies at rest)
            zero = torch.zeros(te.n, 5, device=dev)
            r["ablation_mm"] = dict(full=e_old, no_sim_input=gerr(predict(m, te0, ite)["g"], te, Dt["pose_c"]),
                                    no_param_embedding=gerr(predict(m, te, ite, phy_override=zero)["g"], te, Dt["pose_c"]))
        inter = m.inter.forward; m.inter.forward = lambda *a, **k: (torch.zeros_like(a[0]), None)          # cut body-body interaction
        P_ni = predict(m, te, ite)["g"]; m.inter.forward = inter
        hit = Dt["hit_c"].astype(bool); mu_, half, zb = local_gaussians(te.geo); T = world(mu_, zb, te.pc)[0][..., :2].cpu().numpy()
        e = lambda P, s: float(np.linalg.norm(P[s] - T[s], axis=-1).mean() * 1000)
        r["interaction_ablation_mm"] = dict(full_hit=e(base["g"], hit), cut_hit=e(P_ni, hit), full_nohit=e(base["g"], ~hit), cut_nohit=e(P_ni, ~hit))
        r = {k: v for k, v in r.items() if v not in ({}, None)}; out[f] = r; print(f, json.dumps(r, indent=1), flush=True)
    json.dump(out, open("results/atlas.json", "w"), indent=1)
