"""MOSAIC slice 1: a planar 3-joint arm pushes a box across a table (MuJoCo).

Covers three mechanisms at once: articulation (the arm), contact (tip on box) and friction (box on table).
Hidden physical parameters: box mass and box-table friction.  Action: where the tip starts, which way it pushes, how fast.
"""
import numpy as np, mujoco

L1, L2, L3 = 0.35, 0.30, 0.15
XML = """
<mujoco model="push">
  <option timestep="0.002" integrator="implicitfast" gravity="0 0 -{g}"/>
  <visual><global offwidth="640" offheight="480"/><headlight ambient=".45 .45 .45" diffuse=".6 .6 .6"/></visual>
  <worldbody>
    <camera name="cam" pos="0.55 -1.15 0.95" xyaxes="1 0 0 0 0.62 0.78" fovy="45"/>
    <geom name="table" type="plane" size="2 2 0.1" rgba=".78 .78 .76 1" friction="{mu} 0.005 0.0001" contype="1" conaffinity="1"/>
    <body name="l1" pos="0 0 0.06"><joint name="j1" type="hinge" axis="0 0 1" damping="2"/>
      <geom name="g1" type="capsule" fromto="0 0 0 {L1} 0 0" size="0.03" rgba=".18 .38 .80 1" contype="2" conaffinity="2"/>
      <body name="l2" pos="{L1} 0 0"><joint name="j2" type="hinge" axis="0 0 1" damping="2"/>
        <geom name="g2" type="capsule" fromto="0 0 0 {L2} 0 0" size="0.028" rgba=".20 .62 .78 1" contype="2" conaffinity="2"/>
        <body name="l3" pos="{L2} 0 0"><joint name="j3" type="hinge" axis="0 0 1" damping="1"/>
          <geom name="g3" type="capsule" fromto="0 0 0 {L3} 0 0" size="0.025" rgba=".25 .75 .55 1" contype="2" conaffinity="2"/>
          <geom name="tip" type="sphere" pos="{L3} 0 0" size="0.035" rgba=".9 .2 .2 1" contype="2" conaffinity="2"/>
          <site name="ee" pos="{L3} 0 0"/>
        </body>
      </body>
    </body>
    <body name="box" pos="{bx} {by} {sz}" quat="{qw} 0 0 {qz}"><freejoint name="boxj"/>
      <geom name="box" type="box" size="{sx} {sy} {sz}" mass="{m}" rgba=".92 .55 .12 1" friction="{mu} 0.005 0.0001" contype="3" conaffinity="3"/>
    </body>
  </worldbody>
  <actuator>
    <position joint="j1" kp="400" kv="40"/><position joint="j2" kp="300" kv="30"/><position joint="j3" kp="150" kv="12"/>
  </actuator>
</mujoco>"""


def sample(rng):
    """One scene + action (a short fast strike: the tip travels L at speed v and stops, the box then slides freely)."""
    r, a = rng.uniform(0.45, 0.62), rng.uniform(-0.6, 0.6); yaw = rng.uniform(-0.7, 0.7)
    th = a + rng.uniform(-0.5, 0.5)                                   # push direction (roughly outward)
    return dict(bx=r * np.cos(a), by=r * np.sin(a), yaw=yaw, sx=rng.uniform(0.04, 0.08), sy=rng.uniform(0.04, 0.08), sz=rng.uniform(0.03, 0.06),
                m=float(np.exp(rng.uniform(np.log(0.1), np.log(2.5)))), mu=rng.uniform(0.1, 1.0),
                th=th, v=rng.uniform(0.3, 1.0), off=rng.uniform(-0.03, 0.03), L=0.10)


def build(p):
    xml = XML.format(L1=L1, L2=L2, L3=L3, g=p.get("g", 9.81), qw=np.cos(p["yaw"] / 2), qz=np.sin(p["yaw"] / 2), **{k: p[k] for k in ("bx", "by", "sx", "sy", "sz", "m", "mu")})
    m = mujoco.MjModel.from_xml_string(xml); return m, mujoco.MjData(m)


def ik(m, d, target, q0, iters=60, lam=0.03, rest=(0.3, -0.8, -0.4)):
    """Damped least squares on the tip's (x, y), with a weak null-space pull to a rest posture.  Returns q, position error."""
    q = np.array(q0, float); sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "ee"); J = np.zeros((3, m.nv)); err = 1e9
    for _ in range(iters):
        d.qpos[:3] = q; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
        e = target - d.site_xpos[sid][:2]; err = float(np.linalg.norm(e))
        if err < 1e-5:
            break
        mujoco.mj_jacSite(m, d, J, None, sid); Ja = J[:2, :3]
        Jp = Ja.T @ np.linalg.inv(Ja @ Ja.T + lam ** 2 * np.eye(2))
        q = q + Jp @ e + 0.05 * (np.eye(3) - Jp @ Ja) @ (np.asarray(rest) - q)
        q = np.clip(q, [-2.6, -2.6, -2.6], [2.6, 2.6, 2.6])
    return q, err


def plan(p, m, d, dt_ctrl=0.02, T=3.0):
    """Joint-space targets (n, 3): move the tip to a start point behind the box, then push a distance L along th at speed v."""
    dirv = np.array([np.cos(p["th"]), np.sin(p["th"])]); nrm = np.array([-dirv[1], dirv[0]]); c = np.array([p["bx"], p["by"]])
    start = c - dirv * (max(p["sx"], p["sy"]) * 1.5 + 0.06) + nrm * p["off"]
    n = int(T / dt_ctrl); t = np.arange(n) * dt_ctrl; t_app = 0.6
    s = np.clip((t - t_app) * p["v"], 0, p["L"])
    q, e0 = ik(m, d, start, (0.3, -0.8, -0.4), iters=300); Q, E = [], []
    for k in range(n):
        q, e = ik(m, d, start + dirv * s[k], q); Q.append(q.copy()); E.append(e)
    return np.array(Q), np.array(E), start, q if False else Q[0]


def rollout(p, Q=None, log_hz=50, T=3.0):
    """Simulate.  Returns dict: t, arm q (n,3), box pos (n,3), box quat (n,4), tip force on box (n,), body poses for Gaussians."""
    m, d = build(p)
    if Q is None:
        Q, E, start, q_init = plan(p, m, d)
    else:
        E = np.zeros(len(Q)); q_init = Q[0]
    mujoco.mj_resetData(m, d); d.qpos[:3] = q_init; d.ctrl[:] = q_init; mujoco.mj_forward(m, d)
    steps = int(round(1 / log_hz / m.opt.timestep)); n = int(T * log_hz); f6 = np.zeros(6)
    tip, box = m.geom("tip").id, m.geom("box").id; bid = [m.body(n_).id for n_ in ("l1", "l2", "l3", "box")]
    out = dict(q=[], bp=[], bq=[], f=[], xpos=[], xmat=[], ee=[])
    for k in range(n):
        d.ctrl[:] = Q[min(len(Q) - 1, int(k / log_hz / 0.02))]; fmax = 0.0
        for _ in range(steps):
            mujoco.mj_step(m, d)
            for i in range(d.ncon):
                c = d.contact[i]
                if {c.geom1, c.geom2} == {tip, box}:
                    mujoco.mj_contactForce(m, d, i, f6); fmax = max(fmax, float(np.linalg.norm(f6[:3])))
        out["q"].append(d.qpos[:3].copy()); out["bp"].append(d.qpos[3:6].copy()); out["bq"].append(d.qpos[6:10].copy()); out["f"].append(fmax)
        out["xpos"].append(d.xpos[bid].copy()); out["xmat"].append(d.xmat[bid].reshape(4, 3, 3).copy()); out["ee"].append(d.site_xpos[0][:2].copy())
    out = {k: np.array(v, np.float32) for k, v in out.items()}; out["Q"] = Q.astype(np.float32); out["ik_err"] = E.astype(np.float32)
    return out, m, d
