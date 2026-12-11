import numpy as np, multiprocessing as mp, time
from scene3 import sample, build, plan, rollout
def job(s):
    rng = np.random.default_rng(s); p = sample(rng); Q, e = plan(p, *build(p)); P, tip, hit = rollout(p, Q)
    out = dict(ik=e, hit=hit, dispA=float(np.linalg.norm(P[-1, 0, :2] - P[0, 0, :2])), dispB=float(np.linalg.norm(P[-1, 3, :2] - P[0, 3, :2])),
               dispC=float(np.linalg.norm(P[-1, 4, :2] - P[0, 4, :2])), hinge1=float(np.ptp(P[:, 1, 2] - P[:, 0, 2])), hinge2=float(np.ptp(P[:, 2, 2] - P[:, 1, 2])))
    for k, nv in (("mu", rng.uniform(0.15, 0.8)), ("mA", float(np.exp(rng.uniform(np.log(0.1), np.log(1.0))))), ("mB", float(np.exp(rng.uniform(np.log(0.1), np.log(1.0))))),
                  ("mC", float(np.exp(rng.uniform(np.log(0.1), np.log(1.0))))), ("dh", float(np.exp(rng.uniform(np.log(2e-3), np.log(1e-1))))), ("g", 4.9)):
        P2, _, _ = rollout(dict(p, **{k: nv}), Q); out["shift_" + k] = float(np.linalg.norm(P2[-1, :, :2] - P[-1, :, :2], axis=-1).max() * 1000)
    return out
if __name__ == "__main__":
    t = time.time()
    with mp.Pool(48) as pool: R = pool.map(job, range(300))
    print("sec", round(time.time() - t, 1))
    for k in R[0]: v = np.array([r[k] for r in R], float); print(f"{k:10s} p10 {np.percentile(v,10):8.3f} med {np.median(v):8.3f} p90 {np.percentile(v,90):8.3f} mean {v.mean():.3f}")
