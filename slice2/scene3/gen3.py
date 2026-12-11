"""Scene-3 data (5 bodies).  python gen3.py OUT.npz N SEED SPLIT   SPLIT in train | id | mu_lo | heavy | g_lo"""
import sys, numpy as np, multiprocessing as mp
from scene3 import sample, action, build, plan, rollout

GEO = ("ax", "ay", "ayaw", "l1x", "l1y", "l2x", "l2y", "l3x", "l3y", "h", "b", "hb", "bx", "by", "byaw", "c", "hc", "cx", "cy", "cyaw")
PHY = ("mu", "mA", "mB", "mC", "dh", "g")


def run(p):
    Q, e = plan(p, *build(p)); P, tip, hit = rollout(p, Q); return P, tip, hit, Q, e


def job(a):
    seed, split = a; rng = np.random.default_rng(seed); p = sample(rng)
    if split == "mu_lo":
        p["mu"] = rng.uniform(0.06, 0.15)
    elif split == "heavy":
        p["mA"], p["mB"], p["mC"] = rng.uniform(1.0, 2.5), rng.uniform(1.0, 2.5), rng.uniform(1.0, 2.5)
    elif split == "g_lo":
        p["g"] = 4.9
    pc = dict(p); pc.update(action(rng, np.arctan2(p["ay"], p["ax"])))
    o = dict(geo=np.array([p[k] for k in GEO], np.float32), phy=np.array([p[k] for k in PHY], np.float32),
             act_f=np.array([p["th"], p["v"], p["off"]], np.float32), act_c=np.array([pc["th"], pc["v"], pc["off"]], np.float32))
    o["pose_f"], o["tip_f"], o["hit_f"], Qf, e1 = run(p); o["pose_c"], o["tip_c"], o["hit_c"], _, e2 = run(pc); o["ik"] = np.float32(max(e1, e2))
    if split == "id":
        new = dict(mu=rng.uniform(0.15, 0.8), mA=float(np.exp(rng.uniform(np.log(0.1), np.log(1.0)))), dh=float(np.exp(rng.uniform(np.log(2e-3), np.log(1e-1)))))
        for k, v in new.items():
            o[f"new_{k}"] = np.float32(v); o[f"pose_f_{k}"] = run(dict(p, **{k: v}))[0]; o[f"pose_c_{k}"] = run(dict(pc, **{k: v}))[0]
    return o


if __name__ == "__main__":
    path, n, seed0, split = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    with mp.Pool(56) as pool:
        res = pool.map(job, [(seed0 + i, split) for i in range(n)], chunksize=8)
    np.savez_compressed(path, **{k: np.stack([r[k] for r in res]) for k in res[0]})
    print("saved", path, n, "max ik", max(r["ik"] for r in res), "hit rate", np.mean([r["hit_c"] for r in res]))
