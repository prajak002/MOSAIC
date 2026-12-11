"""Experiment D (CPU part): derivative-free baseline for E6.  From the same amortized start, random search in log-parameter space
(Gaussian proposals around the incumbent, sigma shrinking), scored by the CPU MuJoCo fit to the factual -- the same objective
and acceptance rule the MJX refinement uses.  Budgets: 11 CPU evaluations (= refinement's 10 steps + start) and 44.
python dfo.py SPLIT N -> data/{SPLIT}_dfo11.npz, data/{SPLIT}_dfo44.npz (key 'refined', like mjx_refine output)"""
import sys, numpy as np, multiprocessing as mp
from scene2 import build, plan, rollout
from gen2 import GEO, PHY
SPLIT, N = sys.argv[1], int(sys.argv[2]); D = dict(np.load(f"data/{SPLIT}.npz")); A = np.load(f"data/{SPLIT}_amort.npz")["phy"]
LO, HI = np.log([0.03, 0.03, 0.02, 0.03, 5e-4]), np.log([1.5, 4.0, 2.0, 4.0, 0.5])


def fit(i, th, Q):
    p = {k: float(v) for k, v in zip(GEO, D["geo"][i])}; p.update({k: float(v) for k, v in zip(PHY, D["phy"][i])}); a = D["act_f"][i]
    p.update(th=float(a[0]), v=float(a[1]), off=float(a[2]), L=0.12, g=9.81); p.update(zip(("mu", "mA1", "mA2", "mB", "dh"), map(float, np.exp(th))))
    return float(np.mean((rollout(p, Q)[0][..., :2] - D["pose_f"][i][..., :2]) ** 2) * 1e4)


def job(i):
    rng = np.random.default_rng(i); p = {k: float(v) for k, v in zip(GEO, D["geo"][i])}; a = D["act_f"][i]
    p.update(th=float(a[0]), v=float(a[1]), off=float(a[2]), L=0.12, g=9.81, mu=0.4, mA1=0.3, mA2=0.2, mB=0.3, dh=0.01); Q = plan(p, *build(p))[0]
    best_th = np.log(A[i]); best = fit(i, best_th, Q); out = {}; sig = 0.3
    for n in range(1, 44):
        cand = np.clip(best_th + rng.normal(0, sig, 5), LO, HI); f = fit(i, cand, Q)
        if f < best:
            best, best_th = f, cand
        sig *= 0.97
        if n == 10:
            out[11] = (np.exp(best_th), best)
    out[44] = (np.exp(best_th), best); return out


if __name__ == "__main__":
    idx = np.arange(min(N, len(D["geo"])))
    with mp.Pool(48) as pool:
        R = pool.map(job, idx, chunksize=2)
    for b in (11, 44):
        np.savez(f"data/{SPLIT}_dfo{b}.npz", idx=idx, amort=A[idx], refined=np.stack([r[b][0] for r in R]), cpu_fit=np.array([r[b][1] for r in R]))
        err = np.abs(np.log(np.stack([r[b][0] for r in R])) - np.log(D["phy"][idx, :5])).mean(0)
        print(SPLIT, "dfo", b, "CPU fit", np.mean([r[b][1] for r in R]).round(3), "|log err|", err.round(3), flush=True)
