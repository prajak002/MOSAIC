"""E6 differentiable sys-ID: refine the amortized log-parameters (mu, mA1, mA2, mB, dh) by gradient descent through MJX
on the observed factual body tracks.  Batched over scenes with vmap; forward-mode gradients (jacfwd: the MJX solver's
while_loop blocks reverse mode).  g is assumed 9.81 (unknown to the model).
MJX does not reproduce CPU MuJoCo exactly here (contact code differs), so every proposed step is checked with CPU MuJoCo:
the kept estimate is the one with the best CPU fit to the observed factual (the amortized start included).
python mjx_refine.py SPLIT N_SCENES GPU   -> data/{SPLIT}_refined.npz (idx, amortized, refined, loss trace)"""
import os, sys, time, numpy as np, multiprocessing as mp
SPLIT, NS, GPU = sys.argv[1], int(sys.argv[2]), sys.argv[3]
os.environ["CUDA_VISIBLE_DEVICES"] = GPU; os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", ".85")
from scene2 import build, plan, BODIES
from gen2 import GEO, PHY

DT, SUB, ITERS, LR, BATCH = 0.002, 20, 10, 0.03, 100


def params(geo, phy, act):
    p = {k: float(v) for k, v in zip(GEO, geo)}; p.update({k: float(v) for k, v in zip(PHY, phy)}); p.update(th=float(act[0]), v=float(act[1]), off=float(act[2]), L=0.12, g=9.81)
    return p


def qjob(a):
    p = params(*a); return plan(p, *build(p))[0].astype(np.float32)


def cjob(a):
    """CPU MuJoCo fit of log-params th for scene i (xy of the 3 bodies, all 75 frames)."""
    i, th = a; from scene2 import rollout
    p = params(D["geo"][i], D["phy"][i], D["act_f"][i]); p.update(zip(("mu", "mA1", "mA2", "mB", "dh"), map(float, np.exp(th)))); p["g"] = 9.81
    P = rollout(p, Qs[i])[0]; return float(np.mean((P[..., :2] - D["pose_f"][i][..., :2]) ** 2) * 1e4)


if __name__ == "__main__":
    D = dict(np.load(f"data/{SPLIT}.npz")); A = np.load(f"data/{SPLIT}_amort.npz")["phy"]; idx = np.arange(min(NS, len(D["geo"])))
    with mp.Pool(32) as pool:
        Qs = np.stack(pool.map(qjob, [(D["geo"][i], D["phy"][i], D["act_f"][i]) for i in idx]))
    POOL = mp.Pool(48)                                                                    # forked before JAX starts; inherits D and Qs
    import jax, jax.numpy as jnp, mujoco
    from mujoco import mjx
    target = jnp.array(D["pose_f"][idx][:, 2::3, :, :2])                                 # (n,25,3,2)
    def mk(i):
        p = params(D["geo"][i], D["phy"][i], D["act_f"][i]); m, _ = build(p); m.opt.timestep = DT; return m
    models = [mk(i) for i in idx]; m0 = models[0]
    bid = jnp.array([m0.body(b).id for b in BODIES]); gid = jnp.array([m0.geom(g).id for g in ("table", "A1", "A2", "B")]); hinge = m0.joint("hinge").dofadr[0]
    MX = [mjx.put_model(m) for m in models]
    rb = np.max(np.stack([np.asarray(x._impl.geom_rbound_hfield) for x in MX]), 0)        # the only per-scene static field: use a safe common bound
    imp = MX[0]._impl.replace(geom_rbound_hfield=rb); MX = [x.replace(_impl=imp) for x in MX]
    def sim(mx, Q, th):
        mu, mA1, mA2, mB, dh = jnp.exp(th); mass0, inert0 = mx.body_mass, mx.body_inertia
        sc = jnp.ones_like(mass0).at[bid].set(jnp.array([mA1, mA2, mB]) / mass0[bid])
        model = mx.replace(geom_friction=mx.geom_friction.at[gid, 0].set(mu), body_mass=mass0 * sc, body_inertia=inert0 * sc[:, None], dof_damping=mx.dof_damping.at[hinge].set(dh))
        d = mjx.make_data(model); d = d.replace(qpos=d.qpos.at[:3].set(Q[0]), ctrl=Q[0]); d = mjx.forward(model, d)
        def step(d, k):
            return mjx.step(model, d.replace(ctrl=Q[jnp.minimum(k * 2 // 10, Q.shape[0] - 1)])), None
        def frame(d, f):                                                                   # 3 logged 25 Hz frames (120 ms) per output frame
            d, _ = jax.lax.scan(step, d, f * SUB * 3 + jnp.arange(SUB * 3)); return d, d.xpos[bid][:, :2]
        _, xs = jax.lax.scan(frame, d, jnp.arange(25)); return xs
    def lossgrad(mx, Q, th, tgt, th0):
        """Exact forward-mode gradient on the frames before the first NaN tangent (contact switches can make the tangent NaN
        from that frame on).  Returns loss, gradient, number of frames used."""
        J, xs = jax.jacfwd(lambda t: (sim(mx, Q, t),) * 2, has_aux=True)(th)                     # J (25,3,2,5)
        ok = jnp.cumprod(~jnp.isnan(J).any(axis=(1, 2, 3))).astype(jnp.float32)                    # 1 until the first NaN frame
        r = xs - tgt; L = jnp.mean(r ** 2) * 1e4 + 0.02 * jnp.sum((th - th0) ** 2)
        g = jnp.einsum("t,tbcp,tbc->p", ok, jnp.nan_to_num(J), r) * 2e4 / r.size + 0.04 * (th - th0)
        return L, g, ok.sum()
    vg = jax.jit(jax.vmap(lossgrad))
    th_all = np.log(A[idx]).astype(np.float32); out = th_all.copy(); trace = np.zeros((len(idx), ITERS + 1), np.float32); ctrace = np.zeros((len(idx), ITERS + 1), np.float32); used = np.zeros((len(idx), ITERS + 1), np.float32); t0 = time.time()
    for s in range(0, len(idx), BATCH):
        sl = slice(s, s + BATCH); mxb = jax.tree.map(lambda *x: jnp.stack(x), *MX[sl])
        th = jnp.array(th_all[sl]); th0 = th; mo = jnp.zeros_like(th); vv = jnp.zeros_like(th); Q = jnp.array(Qs[sl]); tg = target[sl]; best = (np.full(len(th), np.inf), np.array(th))
        for it in range(ITERS + 1):
            L, G, U = vg(mxb, Q, th, tg, th0); L = np.array(L); used[sl, it] = np.array(U); thn = np.array(th)
            C = np.array(POOL.map(cjob, [(int(idx[s + j]), thn[j]) for j in range(len(thn))]))     # CPU check of this estimate
            better = C < best[0]; best = (np.where(better, C, best[0]), np.where(better[:, None], thn, best[1])); trace[sl, it] = L; ctrace[sl, it] = C
            if it == ITERS:
                break
            mo = 0.9 * mo + 0.1 * G; vv = 0.999 * vv + 0.001 * G ** 2
            th = th - LR * (mo / (1 - 0.9 ** (it + 1))) / (jnp.sqrt(vv / (1 - 0.999 ** (it + 1))) + 1e-8)
            th = jnp.clip(th, np.log([0.03, 0.03, 0.02, 0.03, 5e-4]), np.log([1.5, 4.0, 2.0, 4.0, 0.5]))
        out[sl] = best[1]; print(SPLIT, s + len(th), "/", len(idx), f"{time.time() - t0:.0f}s MJX loss {trace[sl, 0].mean():.2f} -> {trace[sl, -1].mean():.2f} | CPU fit {ctrace[sl, 0].mean():.2f} -> best {best[0].mean():.2f}  grad frames used {used[sl].mean():.1f}/25", flush=True)
    np.savez(f"data/{SPLIT}_refined.npz", idx=idx, amort=np.exp(th_all), refined=np.exp(out), trace=trace, cpu_trace=ctrace, frames_used=used)
