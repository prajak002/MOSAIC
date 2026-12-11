import time, numpy as np, jax, jax.numpy as jnp, mujoco
from mujoco import mjx
from scene2 import sample, build, plan, rollout, BODIES
jax.config.update("jax_default_matmul_precision", "highest")
rng = np.random.default_rng(3); p = sample(rng); m, d = build(p); Q, _ = plan(p, m, d)
P_cpu, _, _ = rollout(p, Q)
mx = mjx.put_model(m); bid = jnp.array([m.body(b).id for b in BODIES]); Qj = jnp.array(Q, jnp.float32)
gid = jnp.array([m.geom(g).id for g in ("table", "A1", "A2", "B")]); mass0 = jnp.array(m.body_mass); inert0 = jnp.array(m.body_inertia)
def sim(theta):  # theta = log [mu, mA1, mA2, mB, dh]
    mu, mA1, mA2, mB, dh = jnp.exp(theta)
    fr = mx.geom_friction.at[gid, 0].set(mu)
    sc = jnp.ones(m.nbody).at[bid].set(jnp.array([mA1, mA2, mB]) / mass0[bid])
    hinge = m.joint("hinge").dofadr[0]
    model = mx.replace(geom_friction=fr, body_mass=mass0 * sc, body_inertia=inert0 * sc[:, None], dof_damping=mx.dof_damping.at[hinge].set(dh))
    dd = mjx.make_data(model); qp = dd.qpos.at[:3].set(Qj[0]); dd = dd.replace(qpos=qp, ctrl=Qj[0])
    dd = mjx.forward(model, dd)
    def step(dd, k):
        dd = dd.replace(ctrl=Qj[jnp.minimum(k // 5, len(Q) - 1)]); dd = mjx.step(model, dd); return dd, None
    def frame(dd, k):
        dd, _ = jax.lax.scan(jax.checkpoint(step), dd, k * 20 + jnp.arange(20)); return dd, dd.xpos[bid][:, :2]
    _, xs = jax.lax.scan(frame, dd, jnp.arange(75)); return xs
th_true = jnp.log(jnp.array([p["mu"], p["mA1"], p["mA2"], p["mB"], p["dh"]]))
t = time.time(); xs = jax.jit(sim)(th_true); xs.block_until_ready(); print("fwd compile+run", round(time.time() - t, 1), "s")
print("MJX vs MuJoCo-CPU max body-pos diff (mm):", float(np.abs(np.array(xs) - P_cpu[:, :, :2]).max() * 1000))
target = xs
loss = lambda th: jnp.mean((sim(th) - target) ** 2) * 1e6
g = jax.jit(lambda th: (loss(th), jax.jacfwd(loss)(th))); th0 = th_true + jnp.array([0.4, -0.3, 0.3, 0.2, 0.5])
t = time.time(); v, gr = g(th0); gr.block_until_ready(); print("grad compile+run", round(time.time() - t, 1), "s  loss", float(v), "grad", np.array(gr))
t = time.time(); v, gr = g(th0); gr.block_until_ready(); print("grad run", round(time.time() - t, 2), "s")

# descent test: Adam on log-params from a perturbed start, target = MJX truth
th = th0; mom = jnp.zeros(5); vv = jnp.zeros(5)
for it in range(40):
    v, gr = g(th); mom = 0.9 * mom + 0.1 * gr; vv = 0.999 * vv + 0.001 * gr ** 2
    th = th - 0.05 * (mom / (1 - 0.9 ** (it + 1))) / (jnp.sqrt(vv / (1 - 0.999 ** (it + 1))) + 1e-8)
    if it % 8 == 0 or it == 39: print(it, "loss", round(float(v), 3), "param err (log)", np.round(np.array(th - th_true), 3))
