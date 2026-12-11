"""MOSAIC scene 3 (5 bodies): the arm strikes a 3-link articulated chain (A1-A2-A3, two damped vertical hinges) that slides
into two free boxes B and C.  Hidden: friction mu, chain link mass scale mA, mB, mC, hinge damping dh, gravity g.
Same interface as scene2.py: sample, action, build, plan, rollout, tip_path, BODIES."""
import numpy as np, mujoco
from scene2 import L1, L2, L3, ik

BODIES = ("A1", "A2", "A3", "B", "C")
XML = """
<mujoco model="strike3">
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
      <geom name="A1" type="box" size="{l1x} {l1y} {h}" mass="{m1}" friction="{mu} 0.005 0.0001" contype="1" conaffinity="3"/>
      <body name="A2" pos="{l1x} 0 0"><joint name="hinge1" type="hinge" axis="0 0 1" damping="{dh}" range="-2.0 2.0"/>
        <geom name="A2" type="box" pos="{l2x} 0 0" size="{l2x} {l2y} {h}" mass="{m2}" friction="{mu} 0.005 0.0001" contype="1" conaffinity="3"/>
        <body name="A3" pos="{l2x2} 0 0"><joint name="hinge2" type="hinge" axis="0 0 1" damping="{dh}" range="-2.0 2.0"/>
          <geom name="A3" type="box" pos="{l3x} 0 0" size="{l3x} {l3y} {h}" mass="{m3}" friction="{mu} 0.005 0.0001" contype="1" conaffinity="3"/>
        </body>
      </body>
    </body>
    <body name="B" pos="{bx} {by} {hb}" quat="{bqw} 0 0 {bqz}"><freejoint/>
      <geom name="B" type="box" size="{b} {b} {hb}" mass="{mB}" friction="{mu} 0.005 0.0001" contype="1" conaffinity="3"/>
    </body>
    <body name="C" pos="{cx} {cy} {hc}" quat="{cqw} 0 0 {cqz}"><freejoint/>
      <geom name="C" type="box" size="{c} {c} {hc}" mass="{mC}" friction="{mu} 0.005 0.0001" contype="1" conaffinity="3"/>
    </body>
  </worldbody>
  <actuator>
    <position joint="j1" kp="3000" kv="150"/><position joint="j2" kp="2000" kv="100"/><position joint="j3" kp="800" kv="40"/>
  </actuator>
</mujoco>"""


def sample(rng, g=9.81):
    r, a = rng.uniform(0.42, 0.50), rng.uniform(-0.45, 0.45)
    p = dict(ax=r * np.cos(a), ay=r * np.sin(a), ayaw=rng.uniform(-np.pi, np.pi), l1x=rng.uniform(0.035, 0.05), l1y=rng.uniform(0.03, 0.045),
             l2x=rng.uniform(0.03, 0.05), l2y=rng.uniform(0.02, 0.03), l3x=rng.uniform(0.03, 0.05), l3y=rng.uniform(0.02, 0.03), h=rng.uniform(0.022, 0.032),
             mA=float(np.exp(rng.uniform(np.log(0.1), np.log(1.0)))), mB=float(np.exp(rng.uniform(np.log(0.1), np.log(1.0)))),
             mC=float(np.exp(rng.uniform(np.log(0.1), np.log(1.0)))), dh=float(np.exp(rng.uniform(np.log(2e-3), np.log(1e-1)))),
             mu=rng.uniform(0.15, 0.8), g=g, b=rng.uniform(0.028, 0.045), c=rng.uniform(0.028, 0.045))
    p["l2x2"] = 2 * p["l2x"]; p["hb"] = p["b"] * 0.8; p["hc"] = p["c"] * 0.8
    th = a + rng.uniform(-0.35, 0.35); d = np.array([np.cos(th), np.sin(th)]); n = np.array([-d[1], d[0]]); c0 = np.array([p["ax"], p["ay"]])
    cB = c0 + d * rng.uniform(0.12, 0.19) + n * rng.uniform(-0.06, 0.06); cC = cB + d * rng.uniform(0.075, 0.12) + n * rng.uniform(-0.05, 0.05)
    p.update(bx=cB[0], by=cB[1], byaw=rng.uniform(-np.pi, np.pi), cx=cC[0], cy=cC[1], cyaw=rng.uniform(-np.pi, np.pi))
    p.update(action(rng, a)); masses(p); return p


def masses(p):
    """Chain link masses from one hidden scale mA, proportional to link footprint (shared density)."""
    v = np.array([p["l1x"] * p["l1y"], p["l2x"] * p["l2y"], p["l3x"] * p["l3y"]]); w = v / v.sum()
    p["m1"], p["m2"], p["m3"] = (p["mA"] * w * 1.5).tolist(); return p


def action(rng, a):
    return dict(th=a + rng.uniform(-0.5, 0.5), v=rng.uniform(1.2, 2.2), off=rng.uniform(-0.03, 0.03), L=0.12)


def build(p):
    p = masses(dict(p)); p.setdefault("l2x2", 2 * p["l2x"]); f = dict(p)
    f.update(L1=L1, L2=L2, L3=L3, aqw=np.cos(p["ayaw"] / 2), aqz=np.sin(p["ayaw"] / 2), bqw=np.cos(p["byaw"] / 2), bqz=np.sin(p["byaw"] / 2),
             cqw=np.cos(p["cyaw"] / 2), cqz=np.sin(p["cyaw"] / 2))
    m = mujoco.MjModel.from_xml_string(XML.format(**f)); return m, mujoco.MjData(m)


def tip_path(p, T=3.0, hz=100):
    dirv = np.array([np.cos(p["th"]), np.sin(p["th"])]); nrm = np.array([-dirv[1], dirv[0]]); c = np.array([p["ax"], p["ay"]])
    ext = np.hypot(p["l1x"], p["l1y"]) + 0.05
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
    """-> poses (75, 5, 3), tip (75, 2), contact flag (chain touches B or C)."""
    m, d = build(p); mujoco.mj_resetData(m, d); d.qpos[:3] = Q[0]; d.ctrl[:] = Q[0]; mujoco.mj_forward(m, d)
    bid = [m.body(b).id for b in BODIES]; gBC = {m.geom("B").id, m.geom("C").id}; gA = {m.geom(n).id for n in ("A1", "A2", "A3")}
    sub = int(round(1 / hz / m.opt.timestep)); poses, tips, hit = [], [], False
    for k in range(int(T * hz)):
        for j in range(sub):
            step = k * sub + j; d.ctrl[:] = Q[min(len(Q) - 1, step * 2 // 10)]; mujoco.mj_step(m, d)
            if not hit:
                for i in range(d.ncon):
                    c = d.contact[i]
                    if (c.geom1 in gBC and c.geom2 in gA) or (c.geom2 in gBC and c.geom1 in gA):
                        hit = True; break
        poses.append(planar(d, bid)); tips.append(d.site_xpos[0][:2].copy())
    P = np.array(poses, np.float32); P[..., 2] = np.unwrap(P[..., 2], axis=0)
    return P, np.array(tips, np.float32), hit
