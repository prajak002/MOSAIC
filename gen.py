"""Generate factual / counterfactual rollout pairs for the MOSAIC slice-1 protocol (see GATES.md).

python gen.py OUT.npz N SEED [g] [interp]
  g       gravity for this split (default 9.81)
  interp  also simulate both actions at a second friction mu2 (for the patching test)
"""
import sys, numpy as np, multiprocessing as mp
from scene import sample, build, plan, rollout

HZ_KEEP = 2          # 50 Hz log -> keep every 2nd frame = 25 Hz, 75 frames


def yaw_of(q):
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def tip_cmd(p, T=3.0, hz=50):
    dirv = np.array([np.cos(p["th"]), np.sin(p["th"])]); nrm = np.array([-dirv[1], dirv[0]]); c = np.array([p["bx"], p["by"]])
    start = c - dirv * (max(p["sx"], p["sy"]) * 1.5 + 0.06) + nrm * p["off"]
    t = np.arange(int(T * hz)) / hz; s = np.clip((t - 0.6) * p["v"], 0, p["L"])
    return (start[None] + dirv[None] * s[:, None]).astype(np.float32)


def one(p):
    m, d = build(p); Q, E, _, _ = plan(p, m, d)
    o, _, _ = rollout(p, Q)
    box = np.concatenate([o["bp"][:, :2], yaw_of(o["bq"])[:, None]], 1)[::HZ_KEEP]
    return box.astype(np.float32), o["ee"][::HZ_KEEP], tip_cmd(p)[::HZ_KEEP], float(E.max())


def job(args):
    seed, g, interp = args; rng = np.random.default_rng(seed)
    p = sample(rng); p["g"] = g
    pc = dict(p); a = np.arctan2(p["by"], p["bx"])
    pc.update(th=a + rng.uniform(-0.5, 0.5), v=rng.uniform(0.3, 1.0), off=rng.uniform(-0.03, 0.03))
    out = dict(par=np.array([p[k] for k in ("bx", "by", "yaw", "sx", "sy", "sz", "m", "mu", "g")], np.float32),
               act_f=np.array([p["th"], p["v"], p["off"]], np.float32), act_c=np.array([pc["th"], pc["v"], pc["off"]], np.float32))
    out["box_f"], out["ee_f"], out["tip_f"], ef = one(p)
    out["box_c"], out["ee_c"], out["tip_c"], ec = one(pc)
    out["ik_err"] = np.float32(max(ef, ec))
    if interp:
        mu2 = float(rng.uniform(0.1, 1.0)); p2, pc2 = dict(p, mu=mu2), dict(pc, mu=mu2)
        out["mu2"] = np.float32(mu2); out["box_f2"], out["ee_f2"], _, _ = one(p2); out["box_c2"] = one(pc2)[0]
    return out


if __name__ == "__main__":
    path, n, seed0 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    g = float(sys.argv[4]) if len(sys.argv) > 4 else 9.81; interp = len(sys.argv) > 5 and sys.argv[5] == "interp"
    with mp.Pool(62) as pool:
        res = pool.map(job, [(seed0 + i, g, interp) for i in range(n)], chunksize=4)
    np.savez_compressed(path, **{k: np.stack([r[k] for r in res]) for k in res[0]})
    print("saved", path, n, "max ik err", max(r["ik_err"] for r in res))
