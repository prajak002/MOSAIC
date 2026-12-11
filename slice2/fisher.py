"""Experiment A: which hidden parameters can the factual observation identify?
For each test scene: central finite differences (CPU MuJoCo) of the observed body xy tracks w.r.t. log parameters, Fisher information
under i.i.d. Gaussian observation noise (sigma = 2 mm), and the Bayesian Cramer-Rao bound with the training prior.
The bound is a property of the observation, not of any model: an estimator cannot beat it on average.
Also: bound vs observation length, vs contact (did A hit B), and the posterior correlation between parameters.
python fisher.py SCENE N   (SCENE 2 or 3) -> results/fisher_scene{SCENE}.json"""
import sys, json, os, numpy as np, multiprocessing as mp
SC, N = sys.argv[1], int(sys.argv[2])
if SC == "2":
    from scene2 import build, plan, rollout; from gen2 import GEO, PHY; NAMES = ("mu", "mA1", "mA2", "mB", "dh"); D = dict(np.load("data/test_id.npz"))
    PRIOR_SD = np.array([0.45, 0.66, 0.72, 0.66, 1.13])
else:
    sys.path.insert(0, "../scene3"); from scene3 import build, plan, rollout; from gen3 import GEO, PHY; NAMES = ("mu", "mA", "mB", "mC", "dh")
    D = dict(np.load("../scene3/data/test_id.npz")); PRIOR_SD = np.array([0.45, 0.66, 0.66, 0.66, 1.13])
SIG, H = 0.002, 0.05
DUR = (1.0, 1.5, 2.0, 3.0)


def job(i):
    p = {k: float(v) for k, v in zip(GEO, D["geo"][i])}; p.update({k: float(v) for k, v in zip(PHY, D["phy"][i])}); a = D["act_f"][i]
    p.update(th=float(a[0]), v=float(a[1]), off=float(a[2]), L=0.12); Q = plan(p, *build(p))[0]
    base = rollout(p, Q)[0][..., :2]; J = []
    for k in NAMES:
        up, dn = dict(p), dict(p); up[k] = p[k] * np.exp(H); dn[k] = p[k] * np.exp(-H)
        J.append((rollout(up, Q)[0][..., :2] - rollout(dn, Q)[0][..., :2]) / (2 * H))
    return np.stack(J, -1).astype(np.float32)                                              # (75, NB, 2, 5)


def crb(J):
    J2 = J.reshape(-1, J.shape[-1]).astype(np.float64); F = J2.T @ J2 / SIG ** 2 + np.diag(1 / PRIOR_SD ** 2)
    C = np.linalg.inv(F); sd = np.sqrt(np.diag(C)); return sd, C / np.outer(sd, sd)


if __name__ == "__main__":
    idx = np.arange(min(N, len(D["geo"])))
    cache = f"results/fisher_J_scene{SC}.npy"
    if os.path.exists(cache):
        Js = list(np.load(cache))
    else:
        with mp.Pool(56) as pool:
            Js = pool.map(job, idx, chunksize=2)
        os.makedirs("results", exist_ok=True); np.save(cache, np.stack(Js))
    out = {"names": NAMES, "sigma_m": SIG, "n": int(len(idx)), "prior_sd": PRIOR_SD.tolist()}
    res = {d: np.stack([crb(J[: int(d * 25)])[0] for J in Js]) for d in DUR}
    out["crb_median_by_duration"] = {str(d): np.median(v, 0).tolist() for d, v in res.items()}
    out["frac_identifiable_3s"] = (res[3.0] < 0.5 * PRIOR_SD).mean(0).tolist()          # bound at least halves the prior uncertainty
    hit = D["hit_f"][idx].astype(bool); full = res[3.0]
    out["crb_median_hit"] = np.median(full[hit], 0).tolist(); out["crb_median_nohit"] = np.median(full[~hit], 0).tolist()
    out["posterior_corr_median"] = np.median(np.stack([crb(J)[1] for J in Js]), 0).tolist()
    sens = np.stack([np.sqrt((J ** 2).sum((0, 1, 2)) / J[..., 0].size) for J in Js]) * 1000 * 0.1   # rms track shift (mm) for a 10% change
    out["rms_shift_mm_per_10pct"] = np.median(sens, 0).tolist()
    v = D["act_f"][idx, 1]; q = np.quantile(v, [0, 1 / 3, 2 / 3, 1]); out["crb_median_by_speed_tercile"] = [np.median(full[(v >= q[j]) & (v <= q[j + 1])], 0).tolist() for j in range(3)]
    for f, tag in ((f"data/test_id_amort.npz", "amortized"), (f"data/test_id_refined.npz", "refined")):
        if SC == "2" and os.path.exists(f):
            Z = np.load(f); key = "phy" if tag == "amortized" else "refined"; ii = Z["idx"] if "idx" in Z else idx
            sel = np.intersect1d(ii, idx); P = Z[key][np.searchsorted(ii, sel)]
            out[f"{tag}_median_abs_log_err"] = np.median(np.abs(np.log(P) - np.log(D["phy"][sel, :5])), 0).tolist()
    os.makedirs("results", exist_ok=True); json.dump(out, open(f"results/fisher_scene{SC}.json", "w"), indent=1); print(json.dumps(out, indent=1))
