"""MOSAIC slice 2: a 3-joint arm strikes an articulated object (two boxes joined by a vertical hinge) which slides and
may collide with a second free box.  Multi-body + articulated + contact + sliding friction.
Hidden: friction mu (shared), masses mA1 mA2 mB, hinge damping dh, gravity g.  Action: strike direction, speed, offset.
Logged state: planar pose (x, y, yaw) of bodies A1, A2, B at 25 Hz for 3 s (75 frames) and the tip position."""
import numpy as np, mujoco

L1, L2, L3 = 0.35, 0.30, 0.15
BODIES = ("A1", "A2", "B")
XML = """
<mujoco model="strike2">
  <option timestep="0.002" integrator="implicitfast" gravity="0 0 -{g}"/>
  <default><geom condim="3"/></default>
  <worldbody>
    <geom name="table" type="plane" size="3 3 0.1" friction="{mu} 0.005 0.0001" contype="1" conaffinity="1"/>
    <body name="l1" pos="0 0 0.05"><joint name="j1" type="hinge" axis="0 0 1" damping="2"/>
      <geom type="capsule" fromto="0 0 0 {L1} 0 0" size="0.03" contype="2" conaffinity="2" mass="1"/>
      <body name="l2" pos="{L1} 0 0"><joint name="j2" type="hinge" axis="0 0 1" damping="2"/>
        <geom type="capsule" fromto="0 0 0 {L2} 0 0" size="0.028" contype="2" conaffinity="2" mass="0.8"/>
        <body name="l3" pos="{L2} 0 0"><joint name="j3" type="hinge" axis="0 0 1" damping="1"/>
          <geom type="capsule" fromto="0 0 0 {L3} 0 0" size="0.025" contype="2" conaffinity="2" mass="0.4"/>
          <geom name="tip" type="sphere" pos="{L3} 0 0" size="0.03" contype="2" conaffinity="2" mass="0.2"/>
          <site name="ee" pos="{L3} 0 0"/>
        </body></body></body>
    <body name="A1" pos="{ax} {ay} {h}" quat="{aqw} 0 0 {aqz}"><freejoint/>
      <geom name="A1" type="box" size="{a1x} {a1y} {h}" mass="{mA1}" friction="{mu} 0.005 0.0001" contype="1" conaffinity="3"/>
      <body name="A2" pos="{a1x} 0 0"><joint name="hinge" type="hinge" axis="0 0 1" damping="{dh}" range="-2.2 2.2"/>
        <geom name="A2" type="box" pos="{a2x} 0 0" size="{a2x} {a2y} {h2}" mass="{mA2}" friction="{mu} 0.005 0.0001" contype="1" conaffinity="3"/>
      </body>
    </body>
    <body name="B" pos="{bx} {by} {hb}" quat="{bqw} 0 0 {bqz}"><freejoint/>
      <geom name="B" type="box" size="{b} {b} {hb}" mass="{mB}" friction="{mu} 0.005 0.0001" contype="1" conaffinity="3"/>
    </body>
  </worldbody>
  <actuator>
    <position joint="j1" kp="3000" kv="150"/><position joint="j2" kp="2000" kv="100"/><position joint="j3" kp="800" kv="40"/>
  </actuator>
</mujoco>"""


def sample(rng, g=9.81):
    r, a = rng.uniform(0.42, 0.52), rng.uniform(-0.5, 0.5); yaw = rng.uniform(-np.pi, np.pi)
    p = dict(ax=r * np.cos(a), ay=r * np.sin(a), ayaw=yaw, a1x=rng.uniform(0.035, 0.06), a1y=rng.uniform(0.035, 0.06),
             a2x=rng.uniform(0.04, 0.07), a2y=rng.uniform(0.02, 0.035), h=rng.uniform(0.025, 0.04),
             mA1=float(np.exp(rng.uniform(np.log(0.1), np.log(1.0)))), mA2=float(np.exp(rng.uniform(np.log(0.05), np.log(0.6)))),
             mB=float(np.exp(rng.uniform(np.log(0.1), np.log(1.0)))), dh=float(np.exp(rng.uniform(np.log(2e-3), np.log(1e-1)))),
             mu=rng.uniform(0.15, 0.8), g=g, b=rng.uniform(0.03, 0.05))
    p["h2"] = p["h"] * 0.8; p["hb"] = p["b"] * 0.8
    th = a + rng.uniform(-0.6, 0.6); d = np.array([np.cos(th), np.sin(th)])   # B sits roughly down-range of the strike
    cB = np.array([p["ax"], p["ay"]]) + d * rng.uniform(0.15, 0.25) + np.array([-d[1], d[0]]) * rng.uniform(-0.08, 0.08)
    p.update(bx=cB[0], by=cB[1], byaw=rng.uniform(-np.pi, np.pi))
    p.update(action(rng, a))
    return p


def action(rng, a):
    return dict(th=a + rng.uniform(-0.6, 0.6), v=rng.uniform(0.8, 2.0), off=rng.uniform(-0.03, 0.03), L=0.12)


def build(p):
    f = dict(p); f.update(L1=L1, L2=L2, L3=L3, aqw=np.cos(p["ayaw"] / 2), aqz=np.sin(p["ayaw"] / 2), bqw=np.cos(p["byaw"] / 2), bqz=np.sin(p["byaw"] / 2))
    m = mujoco.MjModel.from_xml_string(XML.format(**f)); return m, mujoco.MjData(m)


def ik(m, d, target, q0, iters=60, lam=0.03, rest=(0.3, -0.8, -0.4)):
    q = np.array(q0, float); sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "ee"); J = np.zeros((3, m.nv)); err = 1e9
    for _ in range(iters):
        d.qpos[:3] = q; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
        e = target - d.site_xpos[sid][:2]; err = float(np.linalg.norm(e))
        if err < 1e-5:
            break
        mujoco.mj_jacSite(m, d, J, None, sid); Ja = J[:2, :3]
        Jp = Ja.T @ np.linalg.inv(Ja @ Ja.T + lam ** 2 * np.eye(2))
        q = np.clip(q + Jp @ e + 0.05 * (np.eye(3) - Jp @ Ja) @ (np.asarray(rest) - q), -2.6, 2.6)
    return q, err


def tip_path(p, T=3.0, hz=100):
    dirv = np.array([np.cos(p["th"]), np.sin(p["th"])]); nrm = np.array([-dirv[1], dirv[0]]); c = np.array([p["ax"], p["ay"]])
    ext = np.hypot(p["a1x"], p["a1y"]) + 0.05
    t = np.arange(int(T * hz)) / hz; s = np.clip((t - 0.5) * p["v"], 0, p["L"])
    return (c - dirv * ext + nrm * p["off"])[None] + dirv[None] * s[:, None]


def plan(p, m, d):
    P = tip_path(p); q, _ = ik(m, d, P[0], (0.3, -0.8, -0.4), iters=300); Q, E = [], []
    for x in P:
        q, e = ik(m, d, x, q); Q.append(q.copy()); E.append(e)
    return np.array(Q), float(np.max(E))


def planar(d, bid):
    q = d.xquat[bid]; w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.concatenate([d.xpos[bid][:, :2], np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))[:, None]], 1)


def rollout(p, Q, T=3.0, hz=25):
    """-> poses (75, 3 bodies, 3), tip (75, 2), contact flag A-B (bool)."""
    m, d = build(p); mujoco.mj_resetData(m, d); d.qpos[:3] = Q[0]; d.ctrl[:] = Q[0]; mujoco.mj_forward(m, d)
    bid = [m.body(b).id for b in BODIES]; gB = m.geom("B").id; gA = {m.geom("A1").id, m.geom("A2").id}
    sub = int(round(1 / hz / m.opt.timestep)); poses, tips, hit = [], [], False
    for k in range(int(T * hz)):
        for j in range(sub):
            step = k * sub + j; d.ctrl[:] = Q[min(len(Q) - 1, step * 2 // 10)]      # Q at 100 Hz, sim at 500 Hz
            mujoco.mj_step(m, d)
            if not hit:
                for i in range(d.ncon):
                    c = d.contact[i]
                    if (c.geom1 == gB and c.geom2 in gA) or (c.geom2 == gB and c.geom1 in gA):
                        hit = True; break
        poses.append(planar(d, bid)); tips.append(d.site_xpos[0][:2].copy())
    P = np.array(poses, np.float32); P[..., 2] = np.unwrap(P[..., 2], axis=0)
    return P, np.array(tips, np.float32), hit
