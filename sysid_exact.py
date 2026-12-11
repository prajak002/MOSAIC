"""P2: exact-engine system ID. Grid over (mu, m) assuming g = 9.81, pick the pair whose factual rollout best matches
the observed factual box track, then re-simulate the counterfactual action.  python sysid_exact.py data/test_id.npz"""
import sys, numpy as np, multiprocessing as mp
from scene import build, plan, rollout
from gen import yaw_of, HZ_KEEP

MUS = np.exp(np.linspace(np.log(0.05), np.log(2.0), 16)); MS = (0.3, 1.5)
KEYS = ("bx", "by", "yaw", "sx", "sy", "sz", "m", "mu", "g")


def params(par, act):
    p = {k: float(v) for k, v in zip(KEYS, par)}; p.update(th=float(act[0]), v=float(act[1]), off=float(act[2]), L=0.10, g=9.81); return p


def sim(p, Q):
    o, _, _ = rollout(p, Q); return np.concatenate([o["bp"][:, :2], yaw_of(o["bq"])[:, None]], 1)[::HZ_KEEP]


def job(a):
    par, af, ac, box_f = a; pf, pc = params(par, af), params(par, ac)
    Qf = plan(pf, *build(pf))[0]; Qc = plan(pc, *build(pc))[0]; best = (1e9, None)
    for mu in MUS:
        for m in MS:
            b = sim(dict(pf, mu=mu, m=m), Qf); e = float(np.mean((b[:, :2] - box_f[:, :2]) ** 2) + 0.01 * np.mean((b[:, 2] - box_f[:, 2]) ** 2))
            if e < best[0]:
                best = (e, (mu, m))
    mu, m = best[1]
    return sim(dict(pc, mu=mu, m=m), Qc).astype(np.float32), mu, m


if __name__ == "__main__":
    D = np.load(sys.argv[1]); n = len(D["par"])
    with mp.Pool(62) as pool:
        r = pool.map(job, [(D["par"][i], D["act_f"][i], D["act_c"][i], D["box_f"][i]) for i in range(n)], chunksize=1)
    out = sys.argv[1].replace(".npz", "_p2.npz")
    np.savez_compressed(out, box_c=np.stack([x[0] for x in r]), mu=np.array([x[1] for x in r]), m=np.array([x[2] for x in r]))
    print("saved", out)
