import os; os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", ".3")
import numpy as np, jax, jax.numpy as jnp, mujoco
from mujoco import mjx
from scene2 import build, plan, BODIES
from gen2 import GEO, PHY
D = np.load("data/test_id.npz")
for i in (0, 1, 2):
    p = {k: float(v) for k, v in zip(GEO, D["geo"][i])}; p.update({k: float(v) for k, v in zip(PHY, D["phy"][i])}); a = D["act_f"][i]
    p.update(th=float(a[0]), v=float(a[1]), off=float(a[2]), L=0.12); m, d = build(p); Q = jnp.array(plan(p, m, d)[0])
    for dt in (0.002, 0.004):
        m.opt.timestep = dt; mx = mjx.put_model(m); bid = jnp.array([m.body(b).id for b in BODIES]); spf = int(round(0.04 / dt)); ms = int(dt * 1000)
        dd = mjx.make_data(mx); dd = mjx.forward(mx, dd.replace(qpos=dd.qpos.at[:3].set(Q[0]), ctrl=Q[0]))
        def step(dd, k): return mjx.step(mx, dd.replace(ctrl=Q[jnp.minimum(k * ms // 10, Q.shape[0] - 1)])), None
        def frame(dd, f):
            dd, _ = jax.lax.scan(step, dd, f * spf + jnp.arange(spf)); return dd, dd.xpos[bid][:, :2]
        xs = np.array(jax.jit(lambda dd: jax.lax.scan(frame, dd, jnp.arange(75))[1])(dd))        # all 75 frames at 25 Hz
        tgt = D["pose_f"][i][..., :2]
        err = [np.sqrt(((np.roll(xs, s, 0)[3:] - tgt[3:]) ** 2).mean()) * 1000 for s in (-1, 0, 1)]
        print(f"scene {i} dt {dt}: rms vs CPU data (mm) shift -1/0/+1 frames: {np.round(err, 2)}  max {np.abs(xs - tgt).max() * 1000:.1f} mm  | g in data {D['phy'][i][5]}", flush=True)
