"""Experiment D (GPU part): (1) forward-mode MJX gradients vs MJX central finite differences on the frames where the
tangent is finite; (2) MJX vs CPU MuJoCo trajectory gap at the true parameters on every test split.
python gradcheck.py GPU N_GRAD N_GAP -> results/gradcheck.json"""
import os, sys, json, numpy as np, multiprocessing as mp
GPU, NG_, NGAP = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
os.environ["CUDA_VISIBLE_DEVICES"] = GPU; os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", ".3")
from scene2 import build, plan, BODIES
from gen2 import GEO, PHY
SPL = ("test_id", "test_mu_lo", "test_heavy", "test_g")


def params(geo, phy, act):
    p = {k: float(v) for k, v in zip(GEO, geo)}; p.update({k: float(v) for k, v in zip(PHY, phy)}); p.update(th=float(act[0]), v=float(act[1]), off=float(act[2]), L=0.12); return p


def qjob(a):
    p = params(*a); return plan(p, *build(p))[0].astype(np.float32)


if __name__ == "__main__":
    Ds = {s: dict(np.load(f"data/{s}.npz")) for s in SPL}
    with mp.Pool(32) as pool:
        Qs = {s: np.stack(pool.map(qjob, [(Ds[s]["geo"][i], Ds[s]["phy"][i], Ds[s]["act_f"][i]) for i in range(NGAP)])) for s in SPL}
    import jax, jax.numpy as jnp
    from mujoco import mjx

    def models(D, n, g_true):
        Ms = []
        for i in range(n):
            p = params(D["geo"][i], D["phy"][i], D["act_f"][i]); p["g"] = float(D["phy"][i][5]) if g_true else 9.81; Ms.append(build(p)[0])
        m0 = Ms[0]; MX = [mjx.put_model(m) for m in Ms]; rb = np.max(np.stack([np.asarray(x._impl.geom_rbound_hfield) for x in MX]), 0)
        imp = MX[0]._impl.replace(geom_rbound_hfield=rb); return m0, jax.tree.map(lambda *x: jnp.stack(x), *[x.replace(_impl=imp) for x in MX])

    def make_sim(m0):
        bid = jnp.array([m0.body(b).id for b in BODIES]); gid = jnp.array([m0.geom(g).id for g in ("table", "A1", "A2", "B")]); hinge = m0.joint("hinge").dofadr[0]
        def sim(mx, Q, th, scale=True):
            mu, mA1, mA2, mB, dh = jnp.exp(th); mass0, inert0 = mx.body_mass, mx.body_inertia
            sc = jnp.ones_like(mass0).at[bid].set(jnp.array([mA1, mA2, mB]) / mass0[bid])
            model = mx.replace(geom_friction=mx.geom_friction.at[gid, 0].set(mu), body_mass=mass0 * sc, body_inertia=inert0 * sc[:, None], dof_damping=mx.dof_damping.at[hinge].set(dh))
            d = mjx.make_data(model); d = mjx.forward(model, d.replace(qpos=d.qpos.at[:3].set(Q[0]), ctrl=Q[0]))
            def step(d, k): return mjx.step(model, d.replace(ctrl=Q[jnp.minimum(k * 2 // 10, Q.shape[0] - 1)])), None
            def frame(d, f):
                d, _ = jax.lax.scan(step, d, f * 60 + jnp.arange(60)); return d, d.xpos[bid][:, :2]
            return jax.lax.scan(frame, d, jnp.arange(25))[1]
        return sim

    out = {"gap_rms_mm": {}, "gap_p90_mm": {}}
    # (2) engine gap at the true parameters (true g)
    for s in SPL:
        m0, mxb = models(Ds[s], NGAP, True); sim = make_sim(m0); th = jnp.array(np.log(Ds[s]["phy"][:NGAP, :5]), jnp.float32)
        xs = np.array(jax.jit(jax.vmap(sim))(mxb, jnp.array(Qs[s]), th)); tgt = Ds[s]["pose_f"][:NGAP, 2::3, :, :2]
        rms = np.sqrt(((xs - tgt) ** 2).mean((1, 2, 3))) * 1000; out["gap_rms_mm"][s] = float(np.median(rms)); out["gap_p90_mm"][s] = float(np.percentile(rms, 90))
        out.setdefault("gap_frac_under_5mm", {})[s] = float((rms < 5).mean()); print(s, "gap median", np.median(rms), flush=True)
    # (1) AD vs FD at the amortized estimate (the point refinement starts from)
    D = Ds["test_id"]; m0, mxb = models(D, NG_, False); sim = make_sim(m0); Q = jnp.array(Qs["test_id"][:NG_])
    th = jnp.array(np.log(np.load("data/test_id_amort.npz")["phy"][:NG_]), jnp.float32)
    J = np.array(jax.jit(jax.vmap(jax.jacfwd(sim, argnums=2)))(mxb, Q, th))                     # (n,25,3,2,5)
    eps = 0.01; fsim = jax.jit(jax.vmap(sim)); FD = []
    for k in range(5):
        e = jnp.zeros(5).at[k].set(eps); FD.append((np.array(fsim(mxb, Q, th + e)) - np.array(fsim(mxb, Q, th - e))) / (2 * eps))
    FD = np.stack(FD, -1)
    ok = np.cumprod(~np.isnan(J).any(axis=(2, 3, 4)), axis=1).astype(bool)                         # (n,25) frames before first NaN
    rel = []
    for k in range(5):
        a = np.where(ok[..., None, None], np.nan_to_num(J[..., k]), 0); b = np.where(ok[..., None, None], FD[..., k], 0)
        rel.append(np.linalg.norm((a - b).reshape(len(a), -1), axis=1) / (np.linalg.norm(b.reshape(len(b), -1), axis=1) + 1e-9))
    rel = np.stack(rel, 1)
    out["ad_vs_fd_rel_err_median"] = np.median(rel, 0).tolist(); out["ad_vs_fd_rel_err_p90"] = np.percentile(rel, 90, 0).tolist()
    out["usable_frames_mean"] = float(ok.sum(1).mean()); out["usable_frames_hist"] = np.bincount(ok.sum(1), minlength=26).tolist()
    out["fd_nan_frac"] = float(np.isnan(FD).mean())
    os.makedirs("results", exist_ok=True); json.dump(out, open("results/gradcheck.json", "w"), indent=1); print(json.dumps(out, indent=1))
