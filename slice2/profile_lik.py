"""Experiment A, global part: profile-likelihood scans.  For each test scene and each parameter, sweep that parameter over
+-2 prior SDs (others at their true values) and record the factual-track misfit.  Local sensitivity (Fisher) can be high while
the misfit landscape is rugged (contact makes it non-smooth); the profile shows whether the true value is the unique minimum.
python profile_lik.py SCENE N -> results/profile_scene{SCENE}.json"""
import sys, json, os, numpy as np, multiprocessing as mp
SC, N = sys.argv[1], int(sys.argv[2])
if SC == "2":
    from scene2 import build, plan, rollout; from gen2 import GEO, PHY; NAMES = ("mu", "mA1", "mA2", "mB", "dh"); D = dict(np.load("data/test_id.npz"))
    SD = np.array([0.45, 0.66, 0.72, 0.66, 1.13])
else:
    sys.path.insert(0, "../scene3"); from scene3 import build, plan, rollout; from gen3 import GEO, PHY; NAMES = ("mu", "mA", "mB", "mC", "dh")
    D = dict(np.load("../scene3/data/test_id.npz")); SD = np.array([0.45, 0.66, 0.66, 0.66, 1.13])
SIG = 0.002; GRID = np.linspace(-2, 2, 25)


def job(i):
    p = {k: float(v) for k, v in zip(GEO, D["geo"][i])}; p.update({k: float(v) for k, v in zip(PHY, D["phy"][i])}); a = D["act_f"][i]
    p.update(th=float(a[0]), v=float(a[1]), off=float(a[2]), L=0.12); Q = plan(p, *build(p))[0]; obs = D["pose_f"][i][..., :2]; out = []
    for j, k in enumerate(NAMES):
        chi = [float(((rollout(dict(p, **{k: p[k] * np.exp(s * SD[j])}), Q)[0][..., :2] - obs) ** 2).sum() / SIG ** 2) for s in GRID]
        out.append(chi)
    return np.array(out)                                                                     # (5, 25) chi^2 profile


def summarize(C):
    """C (n,5,25).  argmin offset (log units), 1-sigma profile interval width (delta chi2 <= 1 around the min, in log units),
    and ruggedness: number of strict local minima with chi2 within 10 of the global minimum."""
    step = (GRID[1] - GRID[0]); res = {}
    off = np.abs(GRID[C.argmin(-1)]) * SD; res["argmin_abs_log_err_median"] = np.median(off, 0).tolist()
    res["argmin_within_grid_step"] = (np.abs(GRID[C.argmin(-1)]) <= step / 2 + 1e-9).mean(0).tolist()
    width = ((C - C.min(-1, keepdims=True)) <= 1).sum(-1) * step * SD; res["profile_1sigma_width_median"] = np.median(width, 0).tolist()
    lm = ((C[..., 1:-1] < C[..., :-2]) & (C[..., 1:-1] < C[..., 2:]) & (C[..., 1:-1] - C.min(-1, keepdims=True) <= 10)).sum(-1)
    res["frac_multiple_near_minima"] = (lm >= 2).mean(0).tolist()
    res["flat_frac"] = ((C.max(-1) - C.min(-1)) < 4).mean(0).tolist()                        # whole +-2SD sweep changes chi2 by < 4
    return res


if __name__ == "__main__":
    idx = np.arange(min(N, len(D["geo"])))
    with mp.Pool(56) as pool:
        C = np.stack(pool.map(job, idx, chunksize=1))
    out = dict(names=NAMES, sigma_m=SIG, n=int(len(idx)), **summarize(C))
    hit = D["hit_f"][idx].astype(bool); out["hit"] = summarize(C[hit]); out["nohit"] = summarize(C[~hit])
    os.makedirs("results", exist_ok=True); np.save(f"results/profile_C_scene{SC}.npy", C)
    json.dump(out, open(f"results/profile_scene{SC}.json", "w"), indent=1); print(json.dumps(out, indent=1))
