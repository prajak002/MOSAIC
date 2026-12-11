"""Experiments B, C, E (after the main evaluation).  python extra_bce.py GPU -> results/extra_bce.json
B  E7's physics pathway: simulator input from the true parameters (oracle), from the amortized estimate (default), from another
   scene's estimate (shuffled), or removed; parameter embedding removed.  Every test split, 3 seeds.
C  Learned binding (E5, E7): ARI, per-body purity, articulation separation (A1 vs A2 in different slots), slots used,
   on every split including the held-out geometry split; Gaussian error of all models on test_geo.
E  Causal Atlas extensions: steering along the contact probe direction vs a random direction of the same norm; friction
   steering dose-response (predicted vs true change in A1's final displacement); friction probe transfer across geometry."""
import sys, os, glob, json, numpy as np, torch
from sklearn.metrics import adjusted_rand_score
from model2 import Data, make, predict, CFG, TI
from gs2 import local_gaussians, world, NB, NG
from atlas2 import ridge, r2, targets
dev = f"cuda:{sys.argv[1]}"; BID = np.repeat(np.arange(NB), NG); SPL = ("test_id", "test_mu_lo", "test_heavy", "test_g", "test_geo")
THR = json.load(open("results/summary.json"))["coll_thr"]


def truth_g(data, poses=None):
    mu, half, zb = local_gaussians(data.geo); P = data.pc if poses is None else torch.tensor(poses[:, TI], device=dev)
    return world(mu, zb, P)[0][..., :2].cpu().numpy()


def gerr(P, T): return float(np.linalg.norm(P - T, axis=-1).mean() * 1000)


def load(f):
    kind = os.path.basename(f).split("_")[0]; m = make(kind).to(dev); m.load_state_dict(torch.load(f, map_location=dev)); return kind, m


def coll_rate(P):
    A, B = torch.tensor(P[:, :, BID < 2]), torch.tensor(P[:, :, BID == 2])
    md = torch.stack([torch.cdist(A[:, t], B[:, t]).amin((1, 2)) for t in range(P.shape[1])], 1).amin(1); return (md < THR).float().numpy()


if __name__ == "__main__":
    out = {"B": {}, "C": {}, "E": {}}
    # ---------------- B
    for f in sorted(glob.glob("runs/E7_s*.pt")):
        kind, m = load(f); r = {}
        for sp in SPL:
            if not os.path.exists(f"data/{sp}_sim_true.npz"):
                continue
            d = Data(f"data/{sp}.npz", dev); idx = torch.arange(d.n, device=dev); T = truth_g(d); rr = {}
            for tag in ("amort", "true", "shuf"):
                d.sim = torch.tensor(np.load(f"data/{sp}_sim_{tag}.npz")["pose_c"][:, TI], device=dev); rr[f"sim_{tag}"] = gerr(predict(m, d, idx)["g"], T)
            d.sim = torch.tensor(np.load(f"data/{sp}_sim_amort.npz")["pose_c"][:, TI], device=dev)
            rr["no_param_embedding"] = gerr(predict(m, d, idx, phy_override=torch.zeros(d.n, 5, device=dev))["g"], T)
            d.sim = d.pf[:, :1].expand(-1, len(TI), -1, -1).contiguous(); rr["no_sim_input"] = gerr(predict(m, d, idx)["g"], T)
            mu, half, zb = local_gaussians(d.geo)
            rr["simulator_alone_amort"] = gerr(world(mu, zb, torch.tensor(np.load(f"data/{sp}_sim_amort.npz")["pose_c"][:, TI], device=dev))[0][..., :2].cpu().numpy(), T)
            rr["simulator_alone_true_params"] = gerr(world(mu, zb, torch.tensor(np.load(f"data/{sp}_sim_true.npz")["pose_c"][:, TI], device=dev))[0][..., :2].cpu().numpy(), T)
            r[sp] = rr
        out["B"][f] = r; print("B", f, json.dumps(r), flush=True)
    # ---------------- C
    for f in sorted(glob.glob("runs/E[1-578]_s*.pt")):
        kind, m = load(f); rc = {}
        for sp in SPL:
            sim = f"data/{sp}_sim_amort.npz" if CFG[kind][2] else None
            if sp == "test_geo" and not os.path.exists("data/test_geo.npz"):
                continue
            d = Data(f"data/{sp}.npz", dev, sim if (sim is None or os.path.exists(sim)) else None)
            if CFG[kind][2] and d.sim is None:
                continue
            P = predict(m, d, torch.arange(d.n, device=dev)); rr = {"gauss_mm": gerr(P["g"], truth_g(d))}
            if CFG[kind][1] == "slots":
                lab = P["A"].argmax(-1); rr["ari"] = float(np.mean([adjusted_rand_score(BID, l) for l in lab]))
                pur = [[np.bincount(l[BID == b], minlength=P["A"].shape[-1]).max() / NG for b in range(NB)] for l in lab]; rr["purity_per_body"] = np.mean(pur, 0).tolist()
                maj = np.stack([[np.bincount(l[BID == b], minlength=P["A"].shape[-1]).argmax() for b in range(NB)] for l in lab])
                rr["A1_A2_separated"] = float((maj[:, 0] != maj[:, 1]).mean()); rr["A_B_separated"] = float(((maj[:, 2] != maj[:, 0]) & (maj[:, 2] != maj[:, 1])).mean())
                rr["slots_used"] = float(np.mean([len(np.unique(l)) for l in lab])); rr["assign_entropy"] = float((-(P["A"] * np.log(P["A"] + 1e-9)).sum(-1)).mean())
            rc[sp] = rr
        out["C"][f] = rc; print("C", f, json.dumps(rc), flush=True)
    # ---------------- E
    tr, va = Data("data/train.npz", dev), Data("data/val.npz", dev); Dt = np.load("data/test_id.npz"); ntr = 8000
    Ytr, Yva, Yte = targets(tr.raw)[:ntr], targets(va.raw), targets(Dt)
    for f in sorted(glob.glob("runs/E5_s*.pt") + glob.glob("runs/E7_s*.pt")):
        kind, m = load(f); phys = CFG[kind][2]; re = {}
        for d_, sp in ((tr, "train"), (va, "val")):
            d_.sim = Data(f"data/{sp}.npz", dev, f"data/{sp}_sim_amort.npz").sim if phys else None
        te = Data("data/test_id.npz", dev, "data/test_id_sim_amort.npz" if phys else None); ite = torch.arange(te.n, device=dev)
        Ztr = predict(m, tr, torch.arange(ntr, device=dev))["glob"]; Zva = predict(m, va, torch.arange(va.n, device=dev))["glob"]; base = predict(m, te, ite); Zte = base["glob"]
        # contact steering vs random direction
        _, wc, _ = ridge(Ztr, Ytr[:, 5], Zva, Yva[:, 5], Zte); u = wc / np.linalg.norm(wc); rnd = np.random.default_rng(0).normal(size=u.shape); rnd /= np.linalg.norm(rnd)
        c0 = coll_rate(base["g"]).mean(); res = {"base": float(c0)}
        for nm, v in (("contact_dir", u), ("random_dir", rnd)):
            for a in (-3, 3):                                                                     # +-3 SD of the latent along the direction
                st = torch.tensor(np.tile(v * a * float((Ztr @ v).std()), (te.n, 1)), dtype=torch.float32, device=dev)
                res[f"{nm}_{a:+d}"] = float(coll_rate(predict(m, te, ite, steer=st)["g"]).mean())
        re["collision_rate_under_steering"] = res
        # friction dose-response: predicted vs true change of A1's final displacement under rank-1 steering to the new mu
        pmu, w, _ = ridge(Ztr, Ytr[:, 0], Zva, Yva[:, 0], Zte); dl = np.log(Dt["new_mu"]) - pmu
        Ps = predict(m, te, ite, steer=torch.tensor(dl[:, None] * w[None] / (w @ w), dtype=torch.float32, device=dev))["g"]
        T0, T1 = truth_g(te), truth_g(te, Dt["pose_c_mu"])
        a1 = lambda X: X[:, -1, BID == 0].mean(1)
        dp = np.linalg.norm(a1(Ps) - a1(base["g"]), axis=-1) * np.sign(-dl); dt_ = np.linalg.norm(a1(T1) - a1(T0), axis=-1) * np.sign(-dl)
        re["friction_dose_response_corr"] = float(np.corrcoef(dp, dt_)[0, 1]); re["friction_pred_vs_true_shift_mm"] = [float(np.abs(dp).mean() * 1000), float(np.abs(dt_).mean() * 1000)]
        # probe transfer across geometry: fit on small-A1 training scenes, test on large-A1 test scenes (and the reverse)
        big_tr = tr.raw["geo"][:ntr, 3] * tr.raw["geo"][:ntr, 4]; big_te = Dt["geo"][:, 3] * Dt["geo"][:, 4]; th_ = np.median(big_tr)
        s_tr, l_te = big_tr < th_, big_te >= th_
        p_tr = ridge(Ztr[s_tr], Ytr[s_tr, 0], Zva, Yva[:, 0], Zte[l_te])[0]; re["mu_probe_small_to_large_r2"] = r2(p_tr, Yte[l_te, 0])
        p_in = ridge(Ztr[~s_tr], Ytr[~s_tr, 0], Zva, Yva[:, 0], Zte[l_te])[0]; re["mu_probe_large_to_large_r2"] = r2(p_in, Yte[l_te, 0])
        out["E"][f] = re; print("E", f, json.dumps(re), flush=True)
    json.dump(out, open("results/extra_bce.json", "w"), indent=1)
