import os; os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", ".3")
import numpy as np, jax, jax.numpy as jnp, mujoco
from mujoco import mjx
from scene2 import build, plan, BODIES
from gen2 import GEO, PHY
D = np.load("data/test_id.npz"); dt = 0.004; sub = 30
def params(i):
    p = {k: float(v) for k, v in zip(GEO, D["geo"][i])}; p.update({k: float(v) for k, v in zip(PHY, D["phy"][i])}); a = D["act_f"][i]
    p.update(th=float(a[0]), v=float(a[1]), off=float(a[2]), L=0.12, g=9.81); return p
Ms, Qs, TH = [], [], []
for i in (0, 1):
    p = params(i); m, d = build(p); Qs.append(plan(p, m, d)[0]); m.opt.timestep = dt; Ms.append(m); TH.append(np.log([p["mu"], p["mA1"], p["mA2"], p["mB"], p["dh"]]))
m0 = Ms[0]; bid = jnp.array([m0.body(b).id for b in BODIES]); gid = jnp.array([m0.geom(g).id for g in ("table", "A1", "A2", "B")]); hinge = m0.joint("hinge").dofadr[0]
MX = [mjx.put_model(m) for m in Ms]; rb = np.max(np.stack([np.asarray(x._impl.geom_rbound_hfield) for x in MX]), 0)
imp = MX[0]._impl.replace(geom_rbound_hfield=rb); MX = [x.replace(_impl=imp) for x in MX]
def sim(mx, Q, th):
    mu, mA1, mA2, mB, dh = jnp.exp(th); mass0, inert0 = mx.body_mass, mx.body_inertia
    sc = jnp.ones_like(mass0).at[bid].set(jnp.array([mA1, mA2, mB]) / mass0[bid])
    model = mx.replace(geom_friction=mx.geom_friction.at[gid, 0].set(mu), body_mass=mass0 * sc, body_inertia=inert0 * sc[:, None], dof_damping=mx.dof_damping.at[hinge].set(dh))
    dd = mjx.make_data(model); dd = mjx.forward(model, dd.replace(qpos=dd.qpos.at[:3].set(Q[0]), ctrl=Q[0]))
    def step(dd, k): return mjx.step(model, dd.replace(ctrl=Q[jnp.minimum(k * 4 // 10, Q.shape[0] - 1)])), None
    def frame(dd, f):
        dd, _ = jax.lax.scan(step, dd, f * sub + jnp.arange(sub)); return dd, dd.xpos[bid][:, :2]
    return jax.lax.scan(frame, dd, jnp.arange(25))[1]
th = jnp.array(np.stack(TH), jnp.float32); Q = jnp.array(np.stack(Qs))
A = np.load("data/test_id_amort.npz")["phy"][:2]; print("amort start", np.round(A, 4))
mxb = jax.tree.map(lambda *x: jnp.stack(x), *MX); f = jax.jit(jax.vmap(jax.jacfwd(sim, argnums=2)))
for name, t in (("true", th), ("amortized", jnp.array(np.log(A), jnp.float32)), ("prior mean", jnp.array(np.tile(np.log([0.4, 0.32, 0.17, 0.32, 0.014]), (2, 1)), jnp.float32))):
    J = np.array(f(mxb, Q, t)); print(name, "NaN per scene:", np.isnan(J).any(axis=(1, 2, 3, 4)), "NaN per param:", np.isnan(J).any(axis=(0, 1, 2, 3)), flush=True)
