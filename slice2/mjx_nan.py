import os; os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", ".3")
import numpy as np, jax, jax.numpy as jnp, mujoco, sys
from mujoco import mjx
from scene2 import build, plan, BODIES
from gen2 import GEO, PHY
D = np.load("data/test_id.npz")
def params(i):
    p = {k: float(v) for k, v in zip(GEO, D["geo"][i])}; p.update({k: float(v) for k, v in zip(PHY, D["phy"][i])}); a = D["act_f"][i]
    p.update(th=float(a[0]), v=float(a[1]), off=float(a[2]), L=0.12, g=9.81); return p
for i in (0, 1):
    for dt in (0.002, 0.004):
        p = params(i); m, d = build(p); Q = jnp.array(plan(p, m, d)[0]); m.opt.timestep = dt; mx = mjx.put_model(m)
        bid = jnp.array([m.body(b).id for b in BODIES]); gid = jnp.array([m.geom(g).id for g in ("table", "A1", "A2", "B")]); sub = int(round(0.12 / dt))
        def sim(th, nsteps_frames=25):
            mu = jnp.exp(th[0]); model = mx.replace(geom_friction=mx.geom_friction.at[gid, 0].set(mu))
            dd = mjx.make_data(model); dd = mjx.forward(model, dd.replace(qpos=dd.qpos.at[:3].set(Q[0]), ctrl=Q[0]))
            def step(dd, k): return mjx.step(model, dd.replace(ctrl=Q[jnp.minimum((k * int(dt * 1000)) // 10, Q.shape[0] - 1)])), None
            def frame(dd, f):
                dd, _ = jax.lax.scan(step, dd, f * sub + jnp.arange(sub)); return dd, dd.xpos[bid][:, :2]
            return jax.lax.scan(frame, dd, jnp.arange(nsteps_frames))[1]
        th = jnp.log(jnp.array([p["mu"]]))
        J = jax.jit(jax.jacfwd(lambda t: sim(t)))(th)
        bad = np.isnan(np.array(J)).any(axis=(1, 2, 3))
        print(f"scene {i} dt {dt}: NaN in d(pos)/d(log mu) from frame", int(np.argmax(bad)) if bad.any() else None, "| first-frame max |J|", float(np.abs(np.array(J)[0]).max()), flush=True)
