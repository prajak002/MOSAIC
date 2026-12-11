"""MuJoCo re-simulation of the counterfactual (and optionally factual) with inferred parameters (g assumed 9.81).
python sim2.py SPLIT PARAMS.npz KEY OUT.npz [interv]   PARAMS[KEY] is (N,5) real values (mu mA1 mA2 mB dh); optional 'idx'.
interv: also re-simulate the counterfactual with mu or mA1 replaced by the intervention values (for S6)."""
import sys, numpy as np, multiprocessing as mp
from scene2 import build, plan, rollout
from gen2 import GEO, PHY


def job(a):
    geo, ph, act, extra = a
    p = {k: float(v) for k, v in zip(GEO, geo)}; p.update(mu=ph[0], mA1=ph[1], mA2=ph[2], mB=ph[3], dh=ph[4], g=9.81, th=float(act[0]), v=float(act[1]), off=float(act[2]), L=0.12)
    p = {k: float(v) for k, v in p.items()}; Q = plan(p, *build(p))[0]; out = [rollout(p, Q)[0]]
    for k, v in extra:
        out.append(rollout(dict(p, **{k: float(v)}), Q)[0])
    return out


if __name__ == "__main__":
    split, pf, key, outp = sys.argv[1:5]; interv = len(sys.argv) > 5
    D = np.load(f"data/{split}.npz"); P = np.load(pf); ph = P[key]; idx = P["idx"] if "idx" in P else np.arange(len(ph))
    ex = [[("mu", D["new_mu"][i]), ("mA1", D["new_mA1"][i])] if interv else [] for i in idx]
    with mp.Pool(60) as pool:
        R = pool.map(job, [(D["geo"][i], ph[j], D["act_c"][i], ex[j]) for j, i in enumerate(idx)], chunksize=8)
    o = dict(idx=idx, pose_c=np.stack([r[0] for r in R]))
    if interv:
        o["pose_c_mu"] = np.stack([r[1] for r in R]); o["pose_c_mA1"] = np.stack([r[2] for r in R])
    np.savez_compressed(outp, **o); print("saved", outp, len(idx))
