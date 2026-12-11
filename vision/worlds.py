"""MOSAIC vision film: simulated worlds (MuJoCo ground truth, not MOSAIC predictions).
Each builder returns a World: model, data, a controller, a camera path, labels and the physical parameters that matter.
Counterfactual twins are built by calling the same builder with one physical parameter changed."""
import math, numpy as np, mujoco

MEN = "/workspace/mujoco_menagerie"
VIS = """<visual><global offwidth="1920" offheight="1080" fovy="40"/><quality shadowsize="4096" offsamples="4"/>
<headlight ambient=".22 .22 .24" diffuse=".35 .35 .38" specular=".1 .1 .1"/><map znear="0.01" zfar="200" haze=".3"/>
<rgba haze=".05 .06 .08 1"/></visual>"""
SKY = '<texture type="skybox" builtin="gradient" rgb1=".10 .12 .15" rgb2=".01 .01 .02" width="512" height="512"/>'


def load(xml, robot):
    """Menagerie models resolve meshes relative to the file, so the scene is written next to the robot."""
    import os, hashlib
    fn = f"{MEN}/{robot}/_mosaic_{hashlib.md5(xml.encode()).hexdigest()[:10]}.xml"
    if not os.path.exists(fn):
        open(fn, "w").write(xml)
    return mujoco.MjModel.from_xml_path(fn)


class World:
    def __init__(s, m, d, ctrl, cam, T, labels, params, track, name, every=4):
        s.m, s.d, s.ctrl, s.cam, s.T, s.labels, s.params, s.track, s.name, s.every = m, d, ctrl, cam, T, labels, params, track, name, every


# ---------------------------------------------------------------- A. driving: braking on dry vs wet asphalt, a pedestrian and a crossing car
def car_xml(name, x, y, yaw, body_rgba, mu_tire=0.05):
    q = f"{math.cos(yaw / 2)} 0 0 {math.sin(yaw / 2)}"; w = ""
    for i, (wx, wy) in enumerate(((1.35, 0.82), (1.35, -0.82), (-1.35, 0.82), (-1.35, -0.82))):
        w += (f'<body name="{name}_w{i}" pos="{wx} {wy} -0.12"><joint name="{name}_j{i}" type="hinge" axis="0 1 0" damping="0.5"/>'
              f'<geom type="cylinder" size="0.33 0.11" quat="0.7071 0.7071 0 0" mass="20" rgba=".08 .08 .09 1" friction="{mu_tire} 0.005 0.0001"/>'
              f'<geom type="cylinder" size="0.2 0.115" quat="0.7071 0.7071 0 0" mass="1" rgba=".6 .62 .66 1" contype="0" conaffinity="0" material="chrome"/></body>')
    return (f'<body name="{name}" pos="{x} {y} 0.47" quat="{q}"><freejoint name="{name}_free"/>'
            f'<geom type="box" size="2.2 0.9 0.28" mass="1400" rgba="{body_rgba}" material="paint" contype="2" conaffinity="1"/>'
            f'<geom type="box" size="1.15 0.82 0.26" pos="-0.25 0 0.5" mass="40" rgba=".05 .07 .09 1" material="glass" contype="0" conaffinity="0"/>'
            f'<geom type="box" size="0.03 0.2 0.06" pos="2.2 0.6 0.05" rgba="1 .95 .8 1" material="lamp" contype="0" conaffinity="0"/>'
            f'<geom type="box" size="0.03 0.2 0.06" pos="2.2 -0.6 0.05" rgba="1 .95 .8 1" material="lamp" contype="0" conaffinity="0"/>'
            f'<geom type="box" size="0.03 0.25 0.05" pos="-2.2 0.55 0.1" rgba=".9 .05 .05 1" material="brake" contype="0" conaffinity="0"/>'
            f'<geom type="box" size="0.03 0.25 0.05" pos="-2.2 -0.55 0.1" rgba=".9 .05 .05 1" material="brake" contype="0" conaffinity="0"/>{w}</body>')


def pedestrian_xml():
    return ('<body name="ped" mocap="true" pos="30 -7 0"><geom type="capsule" fromto="0 0 0.95 0 0 1.45" size="0.17" rgba=".85 .55 .2 1" contype="0" conaffinity="0"/>'
            '<geom type="sphere" pos="0 0 1.66" size="0.12" rgba=".75 .6 .5 1" contype="0" conaffinity="0"/></body>'
            + "".join(f'<body name="ped_leg{i}" mocap="true" pos="30 -7 0.95"><geom type="capsule" fromto="0 0 0 0 0 -0.88" size="0.075" rgba=".15 .17 .25 1" contype="0" conaffinity="0"/></body>' for i in range(2))
            + "".join(f'<body name="ped_arm{i}" mocap="true" pos="30 -7 1.42"><geom type="capsule" fromto="0 0 0 0 0 -0.62" size="0.055" rgba=".85 .55 .2 1" contype="0" conaffinity="0"/></body>' for i in range(2)))


def driving(mu_road=0.9, v0=14.0, brake_at=0.4, T=4.5):
    wet = mu_road < 0.6
    scen = ""
    for k in range(-12, 13):                                                              # lane markings (dashed centre line), crosswalk, kerbs, buildings
        scen += f'<geom type="box" size="1.2 0.07 0.002" pos="{k * 5} 0 0.002" rgba=".9 .85 .5 1" contype="0" conaffinity="0"/>'
    for k in range(8):
        scen += f'<geom type="box" size="0.25 2.6 0.002" pos="30 {-6 + k * 1.0 + 0.5 - 0.5 * 0} 0.003" rgba=".92 .92 .92 1" contype="0" conaffinity="0"/>' if False else ""
    for k in range(7):
        scen += f'<geom type="box" size="1.9 0.22 0.002" pos="30 {-5.1 + k * 0.75 * 2.2 / 1.1} 0.003" rgba=".9 .9 .9 1" contype="0" conaffinity="0"/>' if False else ""
    for k in range(9):
        scen += f'<geom type="box" size="2.0 0.25 0.002" pos="30 {-4.6 + k * 1.15} 0.003" rgba=".88 .88 .88 1" material="paintline" contype="0" conaffinity="0"/>'
    for sgn in (1, -1):
        scen += f'<geom type="box" size="80 2.5 0.08" pos="0 {sgn * 8.5} 0.08" rgba=".35 .35 .37 1" contype="0" conaffinity="0"/>'
        for k in range(-6, 9):
            hgt = 6 + 5 * ((k * 7919 + (sgn > 0) * 31) % 5); scen += (f'<geom type="box" size="4.2 4 {hgt}" pos="{k * 10 - 5} {sgn * 16} {hgt}" rgba="{.16 + .03 * (k % 3)} {.17 + .02 * (k % 2)} .2 1" material="building" contype="0" conaffinity="0"/>')
    xml = f"""<mujoco model="drive">{VIS}<option timestep="0.002" integrator="implicitfast"/>
<asset>{SKY}<texture name="asph" type="2d" builtin="flat" rgb1="{'.07 .075 .085' if wet else '.17 .17 .18'}" rgb2=".1 .1 .1" width="1024" height="1024" mark="random" random="0.25" markrgb="{'.12 .13 .15' if wet else '.26 .26 .27'}"/>
<material name="asph" texture="asph" texrepeat="60 60" reflectance="{0.55 if wet else 0.04}"/><material name="paint" specular="1" shininess=".9" reflectance=".2"/><material name="glass" specular="1" shininess="1" reflectance=".4"/>
<material name="chrome" specular="1" shininess="1"/><material name="lamp" emission="2"/><material name="brake" emission="1.5"/><material name="paintline" specular=".2"/>
<texture name="win" type="2d" builtin="checker" rgb1=".55 .5 .35" rgb2=".1 .11 .13" width="64" height="64"/><material name="building" texture="win" texrepeat="6 10" emission=".15"/></asset>
<worldbody><light pos="10 -10 30" dir="-0.2 0.3 -1" directional="true" castshadow="true" diffuse=".7 .7 .72"/><light pos="40 10 20" dir="-.5 -.2 -1" directional="true" castshadow="false" diffuse=".25 .3 .38"/>
<geom name="road" type="plane" size="120 120 0.1" material="asph" friction="{mu_road} 0.005 0.0001"/>{scen}
{car_xml("ego", 0, -2.2, 0, ".85 .87 .9 1")}{car_xml("lead", 24, 2.2, math.pi, ".12 .35 .8 1")}{pedestrian_xml()}</worldbody>
<actuator>{"".join(f'<motor name="ego_b{i}" joint="ego_j{i}" ctrlrange="-1 1" gear="1800"/>' for i in range(4))}{"".join(f'<motor name="lead_b{i}" joint="lead_j{i}" ctrlrange="-1 1" gear="1800"/>' for i in range(4))}</actuator></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(m)
    for nm, v, yaw in (("ego", v0, 0.0), ("lead", 9.0, math.pi)):                            # initial speeds; wheels rolling
        a = m.joint(f"{nm}_free").qposadr[0]; va = m.joint(f"{nm}_free").dofadr[0]
        d.qvel[va] = v * math.cos(yaw); d.qvel[va + 1] = v * math.sin(yaw)
        for i in range(4):
            d.qvel[m.joint(f"{nm}_j{i}").dofadr[0]] = v / 0.33
    mujoco.mj_forward(m, d); ped0 = np.array([30.0, -7.0])
    jd = {nm: [m.joint(f"{nm}_j{i}").dofadr[0] for i in range(4)] for nm in ("ego", "lead")}
    mc = {k: m.body(k).mocapid[0] for k in ("ped", "ped_leg0", "ped_leg1", "ped_arm0", "ped_arm1")}

    def ctrl(m, d):
        t = d.time
        for nm, tb in (("ego", brake_at), ("lead", 1.6)):
            for i in range(4):
                w = d.qvel[jd[nm][i]]; d.ctrl[m.actuator(f"{nm}_b{i}").id] = float(np.clip(-w * 0.8, -1, 1)) if t > tb else 0.0
        y = -7.0 + 1.4 * t; p = np.array([30.0, y]); ph = 1.4 * t / 0.75 * math.pi           # pedestrian walks across at 1.4 m/s
        d.mocap_pos[mc["ped"]] = [p[0], p[1], 0]
        for i, sgn in enumerate((1, -1)):
            ang = 0.45 * math.sin(ph) * sgn; d.mocap_pos[mc[f"ped_leg{i}"]] = [p[0] + 0.1 * sgn, p[1], 0.95]
            d.mocap_quat[mc[f"ped_leg{i}"]] = [math.cos(ang / 2), math.sin(ang / 2), 0, 0]
            d.mocap_pos[mc[f"ped_arm{i}"]] = [p[0] + 0.24 * sgn, p[1], 1.42]; d.mocap_quat[mc[f"ped_arm{i}"]] = [math.cos(-ang / 2), math.sin(-ang / 2), 0, 0]

    def cam(t):
        ex = d_ref.body("ego").xpos[0] if d_ref else 0
        return np.array([min(ex, 40) + 9, -1.0, 0.8]), 26.0, -130 + 8 * t / T, -24
    d_ref = None
    w = World(m, d, ctrl, cam, T, {"ego": "Ego vehicle", "lead": "Oncoming vehicle", "ped": "Pedestrian"},
              dict(mu=mu_road, v0=v0), ["ego", "lead"], "driving", every=8)

    def cam2(t, w=w):
        ex = w.d.body("ego").xpos[0]; return np.array([min(ex, 34) + 8, -0.5, 0.8]), 24.0, -128 + 10 * t / T, -22
    w.cam = cam2
    return w


# ---------------------------------------------------------------- B. robotic manipulation: Franka pushes a box into a can
def manipulation(mu=0.4, mbox=0.3, T=3.6):
    xml = f"""<mujoco model="push"><include file="panda.xml"/>{VIS}
<option timestep="0.002" integrator="implicitfast"/>
<asset>{SKY}<texture name="bench" type="2d" builtin="checker" rgb1=".23 .24 .26" rgb2=".2 .21 .23" width="512" height="512" mark="edge" markrgb=".3 .32 .35"/>
<material name="bench" texture="bench" texrepeat="10 10" reflectance=".12"/><material name="obj" specular=".6" shininess=".5"/></asset>
<worldbody><light pos="0.6 -0.8 2.2" dir="-0.1 0.4 -1" castshadow="true" diffuse=".85 .85 .85"/><light pos="-1 1 2" dir="0.5 -0.5 -1" diffuse=".25 .28 .35"/>
<geom name="bench" type="plane" size="3 3 .1" material="bench" friction="{mu} 0.005 0.0001"/>
<body name="box" pos="0.56 0.0 0.03"><freejoint/><geom name="box" type="box" size="0.03 0.03 0.03" mass="{mbox}" rgba=".95 .55 .1 1" material="obj" friction="{mu} 0.005 0.0001"/></body>
<body name="can" pos="0.74 0.02 0.05"><freejoint/><geom name="can" type="cylinder" size="0.028 0.05" mass="0.25" rgba=".15 .45 .9 1" material="obj" friction="{mu} 0.005 0.0001"/></body>
<body name="block" pos="0.6 0.18 0.025"><freejoint/><geom name="block" type="box" size="0.05 0.025 0.025" mass="0.4" rgba=".25 .75 .6 1" material="obj" friction="{mu} 0.005 0.0001"/></body>
</worldbody></mujoco>"""
    m = load(xml, "franka_emika_panda"); d = mujoco.MjData(m)
    k = m.key("home").id; d.qpos[:9] = m.key_qpos[k][:9]; d.ctrl[:] = m.key_ctrl[k]; d.ctrl[7] = 0; mujoco.mj_forward(m, d)
    hand = m.body("hand").id; Rt = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1.0]]) @ np.array([[math.cos(-math.pi / 4), -math.sin(-math.pi / 4), 0], [math.sin(-math.pi / 4), math.cos(-math.pi / 4), 0], [0, 0, 1]])
    WP = [(0.0, (0.40, 0.0, 0.30)), (0.7, (0.44, 0.0, 0.035)), (1.1, (0.44, 0.0, 0.035)), (1.55, (0.66, 0.0, 0.035)), (1.75, (0.66, 0.0, 0.035)), (2.4, (0.5, 0.0, 0.3)), (9, (0.5, 0.0, 0.3))]
    def target(t):
        for (t0, a), (t1, b) in zip(WP[:-1], WP[1:]):
            if t <= t1:
                u = (t - t0) / (t1 - t0); u = u * u * (3 - 2 * u) if t0 < 1.1 or t0 >= 1.75 else u; return np.array(a) + (np.array(b) - np.array(a)) * u
        return np.array(WP[-1][1])
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv)); q = d.qpos[:7].copy()

    def ctrl(m, d):
        nonlocal q
        tip = d.xpos[hand] + d.xmat[hand].reshape(3, 3) @ [0, 0, 0.105]; mujoco.mj_jac(m, d, jp, jr, tip, hand)
        R = d.xmat[hand].reshape(3, 3); er = 0.5 * sum(np.cross(R[:, i], Rt[:, i]) for i in range(3))
        e = np.concatenate([target(d.time) - tip, er]); J = np.vstack([jp[:, :7], jr[:, :7]])
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e); q = d.qpos[:7] + dq; d.ctrl[:7] = q; d.ctrl[7] = 0

    w = World(m, d, ctrl, None, T, {"hand": "Franka gripper", "box": "Box", "can": "Can", "block": "Block"}, dict(mu=mu, mbox=mbox), ["box", "can"], "manipulation", every=4)
    w.cam = lambda t: (np.array([0.55, 0.05, 0.08]), 1.05, -150 + 25 * t / T, -26)
    return w


# ---------------------------------------------------------------- C. everyday: a table with a sliding glass, a book stack, a ball and a bottle
def everyday(mu_glass=0.25, T=3.0):
    books = "".join(f'<body name="book{i}" pos="{-0.25 + 0.012 * i * (1 + i % 2)} 0.18 {0.79 + 0.035 * i}" quat="{math.cos(0.08 * i)} 0 0 {math.sin(0.08 * i)}"><freejoint/>'
                    f'<geom type="box" size="0.11 0.075 0.0175" mass="0.4" rgba="{[".55 .12 .12", ".15 .3 .55", ".2 .45 .25", ".7 .55 .2", ".35 .2 .45"][i]} 1" material="cloth"/></body>' for i in range(5))
    xml = f"""<mujoco model="table">{VIS}<option timestep="0.002" integrator="implicitfast"/>
<asset>{SKY}<texture name="wood" type="2d" builtin="flat" rgb1=".42 .27 .15" rgb2=".3 .19 .1" width="512" height="512" mark="random" random=".15" markrgb=".5 .33 .2"/>
<material name="wood" texture="wood" texrepeat="3 3" specular=".35" shininess=".4" reflectance=".08"/>
<texture name="floor" type="2d" builtin="checker" rgb1=".2 .2 .21" rgb2=".17 .17 .18" width="512" height="512"/><material name="floor" texture="floor" texrepeat="8 8" reflectance=".15"/>
<material name="glass" specular="1" shininess="1" rgba=".7 .85 .95 .45"/><material name="cloth" specular=".1"/><material name="shiny" specular=".9" shininess=".8"/></asset>
<worldbody><light pos="0.5 -1 2.5" dir="-0.2 0.4 -1" castshadow="true" diffuse=".9 .88 .85"/><light pos="-1.5 1 2" dir="0.6 -0.4 -1" diffuse=".2 .24 .3"/>
<geom name="floor" type="plane" size="6 6 .1" material="floor"/>
<body name="table" pos="0 0 0"><geom name="top" type="box" size="0.6 0.4 0.02" pos="0 0 0.74" material="wood" friction="{mu_glass} 0.005 0.0001"/>
{"".join(f'<geom type="box" size="0.025 0.025 0.36" pos="{sx * 0.55} {sy * 0.35} 0.36" material="wood"/>' for sx in (1, -1) for sy in (1, -1))}</body>
<body name="glass" pos="0.3 -0.12 0.82"><freejoint/><geom type="cylinder" size="0.035 0.06" mass="0.2" material="glass" friction="{mu_glass} 0.005 0.0001"/></body>
<body name="bottle" pos="-0.05 -0.2 0.87"><freejoint/><geom type="cylinder" size="0.04 0.09" mass="0.5" rgba=".1 .4 .2 1" material="shiny"/><geom type="capsule" fromto="0 0 0.09 0 0 0.16" size="0.016" mass="0.03" rgba=".1 .4 .2 1" material="shiny"/></body>
<body name="ball" pos="0.1 0.2 1.4"><freejoint/><geom type="sphere" size="0.05" mass="0.1" rgba=".9 .3 .2 1" material="shiny" solref="0.01 0.05"/></body>
{books}</worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    def setv(b, v, w=(0, 0, 0)):
        a = m.body(b).jntadr[0]; da = m.jnt_dofadr[a]; d.qvel[da:da + 3] = v; d.qvel[da + 3:da + 6] = w
    setv("glass", (1.9, 0, 0)); setv("bottle", (0, 0, 0), (2.2, 0, 0)); setv("book4", (0.0, -0.35, 0)); setv("ball", (0.3, -0.2, 0))
    w = World(m, d, lambda m, d: None, None, T, {"glass": "Glass", "bottle": "Bottle", "ball": "Ball", "book4": "Book stack"}, dict(mu=mu_glass), ["glass", "ball", "bottle"], "everyday", every=4)
    w.cam = lambda t: (np.array([0.15, 0.0, 0.62]), 2.25, -115 + 20 * t / T, -20)
    return w


# ---------------------------------------------------------------- C2. articulated household: a door on a damped hinge and a drawer on a rail
def door(damp=0.4, T=3.0):
    xml = f"""<mujoco model="door">{VIS}<option timestep="0.002" integrator="implicitfast"/>
<asset>{SKY}<texture name="wood" type="2d" builtin="flat" rgb1=".55 .38 .22" rgb2=".4 .27 .15" width="512" height="512" mark="random" random=".12" markrgb=".6 .42 .25"/>
<material name="wood" texture="wood" specular=".3" shininess=".3"/><material name="wall" rgba=".55 .56 .58 1" specular=".1"/><material name="metal" rgba=".75 .76 .78 1" specular="1" shininess=".9"/>
<texture name="floor" type="2d" builtin="checker" rgb1=".24 .22 .2" rgb2=".2 .18 .17" width="512" height="512"/><material name="floor" texture="floor" texrepeat="8 8" reflectance=".12"/></asset>
<worldbody><light pos="1 -2 2.6" dir="-0.3 0.6 -1" castshadow="true" diffuse=".85 .85 .85"/><light pos="-2 -1 2" dir="0.6 0.3 -1" diffuse=".2 .24 .3"/>
<geom type="plane" size="6 6 .1" material="floor"/>
<geom type="box" size="0.6 0.05 1.2" pos="-1.05 0 1.2" material="wall"/><geom type="box" size="1.5 0.05 0.2" pos="0.3 0 2.2" material="wall"/><geom type="box" size="0.9 0.05 1.2" pos="1.95 0 1.2" material="wall"/>
<body name="door" pos="-0.45 0 1.0"><joint name="hinge" type="hinge" axis="0 0 1" damping="{damp}" range="-0.1 2.4" armature="0.05"/>
<geom type="box" size="0.45 0.025 0.98" pos="0.45 0 0" material="wood" mass="15"/><geom type="capsule" fromto="0.8 -0.07 0 0.8 -0.07 0.12" size="0.015" material="metal" contype="0" conaffinity="0"/></body>
<body name="cabinet" pos="1.6 -0.45 0"><geom type="box" size="0.3 0.3 0.4" pos="0 0 0.4" material="wood"/>
<body name="drawer" pos="0 -0.3 0.55"><joint name="rail" type="slide" axis="0 -1 0" range="0 0.4" damping="{damp * 6}"/>
<geom type="box" size="0.27 0.02 0.1" material="wood" mass="2"/><geom type="capsule" fromto="-0.08 -0.05 0 0.08 -0.05 0" size="0.012" material="metal" contype="0" conaffinity="0"/></body></body>
</worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    d.qvel[m.joint("hinge").dofadr[0]] = 2.4; d.qvel[m.joint("rail").dofadr[0]] = 0.9
    w = World(m, d, lambda m, d: None, None, T, {"door": "Door (hinge)", "drawer": "Drawer (rail)"}, dict(damping=damp), ["door", "drawer"], "door", every=4)
    w.cam = lambda t: (np.array([0.5, -0.4, 0.9]), 4.2, -118 + 12 * t / T, -16)
    return w


# ---------------------------------------------------------------- E. humanoid: Unitree H1 holding a stance under a push
H1_STAND = {"left_hip_pitch": -0.4, "left_knee": 0.8, "left_ankle": -0.4, "right_hip_pitch": -0.4, "right_knee": 0.8, "right_ankle": -0.4}
def humanoid(push=180.0, mu=1.0, T=3.0):
    xml = f"""<mujoco model="h1"><include file="h1.xml"/>{VIS}<option timestep="0.002" integrator="implicitfast"/>
<asset>{SKY}<texture name="fl" type="2d" builtin="checker" rgb1=".2 .21 .23" rgb2=".16 .17 .19" width="512" height="512" mark="edge" markrgb=".28 .3 .33"/><material name="fl" texture="fl" texrepeat="12 12" reflectance=".15"/></asset>
<worldbody><light pos="1 -2 4" dir="-0.2 0.5 -1" castshadow="true" diffuse=".85 .85 .85"/><light pos="-2 1 3" dir="0.6 -0.3 -1" diffuse=".25 .28 .35"/>
<geom name="floor" type="plane" size="8 8 .1" material="fl" friction="{mu} 0.005 0.0001"/></worldbody></mujoco>"""
    m = load(xml, "unitree_h1"); d = mujoco.MjData(m)
    qd = np.zeros(m.nq); qd[2] = 0.98; qd[3] = 1
    for j, v in H1_STAND.items():
        qd[m.joint(j).qposadr[0]] = v
    d.qpos[:] = qd; mujoco.mj_forward(m, d)
    acts = [(i, m.actuator(i).trnid[0]) for i in range(m.nu)]; torso = m.body("torso_link").id

    def ctrl(m, d):
        for i, j in acts:
            qa, va = m.jnt_qposadr[j], m.jnt_dofadr[j]; kp = 400 if "knee" in m.joint(j).name or "hip" in m.joint(j).name else 120
            u = kp * (qd[qa] - d.qpos[qa]) - 8 * d.qvel[va]; lo, hi = m.actuator_ctrlrange[i]; d.ctrl[i] = np.clip(u, lo, hi)
        d.xfrc_applied[torso] = [0, push, 0, 0, 0, 0] if 1.0 < d.time < 1.2 else 0
    w = World(m, d, ctrl, None, T, {"torso_link": "Humanoid (H1)"}, dict(push=push, mu=mu), ["pelvis"], "humanoid", every=4)
    w.cam = lambda t: (np.array([0.0, 0.2, 0.9]), 3.6, -160 + 30 * t / T, -12)
    return w
