"""RBO Dataset of Articulated Objects and Interactions (Martin-Martin et al., IJRR 2019) -> aligned arrays for RBO-Dyn.
Separate MOSAIC module: nothing here imports or modifies slice1 / slice2 / scene3.

Conventions (all verified or checked in gate0.py, not assumed silently):
  * time: ROS *header* stamps. The recorder ('%time') stamps contain duplicates (several messages written within <1 ms).
  * poses: mocap rigid bodies from rb_poses_array.csv, ROS quaternions (x, y, z, w), frame /map, metres.
  * marker ids: from <object>_in.yaml 'link_ids' ({marker id: link index}); the F/T tool is marker 5 (ftSensor_in.yaml),
    the camera marker frame is published in tf.csv as /map -> AsusXtionCameraFrame.
  * wrench: ft_sensor_netft_data.csv, frame 'myframe' = ftSensor marker * ft_frame * ft_frame2 (ftSensor.urdf).
"""
import os, re, csv, glob, json, xml.etree.ElementTree as ET, numpy as np
from scipy.spatial.transform import Rotation as Rot

ROOT = os.environ.get("RBO_ROOT", "/workspace/rbo")
FT_MASS, FT_COM = 0.163, np.array([0.0, 0.0, -0.015])           # paper: tool dynamic properties for gravity compensation (frame: measurement frame)
G = 9.81


# ------------------------------------------------------------------ small SE(3) helpers
def T_from(p, q_xyzw):
    T = np.eye(4); T[:3, :3] = Rot.from_quat(q_xyzw).as_matrix(); T[:3, 3] = p; return T


def T_xyz_rpy(xyz, rpy):
    T = np.eye(4); T[:3, :3] = Rot.from_euler("xyz", rpy).as_matrix(); T[:3, 3] = xyz; return T


def parse_origin(el):
    if el is None:
        return np.eye(4)
    xyz = [float(v) for v in el.get("xyz", "0 0 0").split()]; rpy = [float(v) for v in el.get("rpy", "0 0 0").split()]; return T_xyz_rpy(xyz, rpy)


# ------------------------------------------------------------------ csv readers (header stamps)
def _read(fn):
    rows = list(csv.reader(open(fn))); return rows[0], rows[1:]


def joint_states(seq_dir, obj):
    h, R = _read(f"{seq_dir}/{obj}_joint_states.csv"); ix = {k: i for i, k in enumerate(h)}
    t = np.array([float(r[ix["field.header.stamp"]]) for r in R]) / 1e9
    names = [k for k in h if re.fullmatch(r"field\.name\d+", k)]; out = {}
    for k in names:
        j = k[len("field.name"):]; nm = R[0][ix[k]]
        out[nm] = np.array([float(r[ix[f"field.position{j}"]]) for r in R])
    raw_t = np.array([float(r[0]) for r in R]) / 1e9
    return t, out, raw_t


def rb_poses(seq_dir):
    h, R = _read(f"{seq_dir}/rb_poses_array.csv"); ix = {k: i for i, k in enumerate(h)}
    n_all = len(R); R = [r for r in R if len(r) == len(h)]                       # rows with a marker missing (1-3 per affected sequence) are dropped and counted
    rb_poses.dropped = n_all - len(R)
    t = np.array([float(r[ix["field.markers0.header.stamp"]]) for r in R]) / 1e9; out = {}
    m = 0
    while f"field.markers{m}.id" in ix:
        p = f"field.markers{m}."; mid = int(R[0][ix[p + "id"]])
        P = np.array([[float(r[ix[p + f"pose.position.{c}"]]) for c in "xyz"] for r in R]); Q = np.array([[float(r[ix[p + f"pose.orientation.{c}"]]) for c in "xyzw"] for r in R])
        ids = np.array([int(r[ix[p + "id"]]) for r in R]); assert (ids == mid).all(), "marker order changes within the sequence"
        out[mid] = (P, Q); m += 1
    return t, out


def wrench(seq_dir):
    h, R = _read(f"{seq_dir}/ft_sensor_netft_data.csv"); ix = {k: i for i, k in enumerate(h)}
    t = np.array([float(r[ix["field.header.stamp"]]) for r in R]) / 1e9
    F = np.array([[float(r[ix[f"field.wrench.force.{c}"]]) for c in "xyz"] for r in R]); M = np.array([[float(r[ix[f"field.wrench.torque.{c}"]]) for c in "xyz"] for r in R])
    frame = R[0][ix["field.header.frame_id"]]; return t, F, M, frame


def camera(seq_dir):
    h, R = _read(f"{seq_dir}/camera_rgb_camera_info.csv"); ix = {k: i for i, k in enumerate(h)}
    K = np.array([float(R[0][ix[f"field.K{i}"]]) for i in range(9)]).reshape(3, 3); D = [float(R[0][ix[f"field.D{i}"]]) for i in range(5) if f"field.D{i}" in ix]
    W, H = int(R[0][ix["field.width"]]), int(R[0][ix["field.height"]])
    h2, R2 = _read(f"{seq_dir}/tf.csv"); ix2 = {k: i for i, k in enumerate(h2)}
    tt = np.array([float(r[ix2["field.transforms0.header.stamp"]]) for r in R2]) / 1e9
    P = np.array([[float(r[ix2[f"field.transforms0.transform.translation.{c}"]]) for c in "xyz"] for r in R2])
    Q = np.array([[float(r[ix2[f"field.transforms0.transform.rotation.{c}"]]) for c in "xyzw"] for r in R2])
    child = R2[0][ix2["field.transforms0.child_frame_id"]]
    imgs = sorted(glob.glob(f"{seq_dir}/camera_rgb/*.png")); ti = np.array([float(os.path.basename(f)[:-4].split("-")[1]) for f in imgs])
    deps = sorted(glob.glob(f"{seq_dir}/camera_depth_mm/*.png")); td = np.array([float(os.path.basename(f)[:-4].split("-")[1]) for f in deps])   # uint16 mm, 0 = missing (rbo_fetch.py)
    return dict(K=K, D=D, W=W, H=H, tf_t=tt, tf_P=P, tf_Q=Q, tf_child=child, rgb=imgs, rgb_t=ti, depth=deps, depth_t=td)


# ------------------------------------------------------------------ object model
def object_model(obj, date):
    d = f"{ROOT}/objects/{obj}/configuration_{date}"
    if not os.path.isdir(d):                                                       # fall back to the nearest configuration date (reported)
        cands = sorted(glob.glob(f"{ROOT}/objects/{obj}/configuration_*")); d = cands[0] if cands else d
    y = open(glob.glob(f"{d}/*_in.yaml")[0]).read()
    link_ids = {int(a): int(b) for a, b in re.findall(r"(\d+):\s*\"(\d+)\"", re.search(r"link_ids:\s*\{([^}]*)\}", y).group(1))}
    base = re.search(r'base_marker:\s*"?([^"\n]+)"?', y).group(1).strip()
    mesh_files = dict(re.findall(r'"(rb\d+)":\s*"([^"]+\.dae)"', y))
    mesh_poses = {k: parse_origin(ET.fromstring(v.replace("'", '"'))) for k, v in re.findall(r'"(rb\d+)":\s*"(<origin[^>]*/>)"', y)}
    root = ET.parse(glob.glob(f"{d}/*.urdf")[0]).getroot(); joints = []
    for j in root.findall("joint"):
        ax = j.find("axis"); joints.append(dict(name=j.get("name"), type=j.get("type"), parent=j.find("parent").get("link"), child=j.find("child").get("link"),
                                                T=parse_origin(j.find("origin")), axis=np.array([float(v) for v in ax.get("xyz").split()]) if ax is not None else None))
    return dict(obj=obj, config_dir=d, link_ids=link_ids, base_marker=base, mesh_files=mesh_files, mesh_poses=mesh_poses, joints=joints)


def ft_model():
    root = ET.parse(f"{ROOT}/objects/ftSensor/ftSensor.urdf").getroot(); J = {j.get("name"): parse_origin(j.find("origin")) for j in root.findall("joint")}
    vis = parse_origin(root.find("link").find("visual").find("origin")); return dict(T_marker_meas=J["ft_frame"] @ J["ft_frame2"], T_marker_mesh=vis)


def fk_marker_pred(model, T_base, q):
    """Predicted world pose of every non-base link frame and *_marker frame, from the base marker pose and joint states."""
    T = {"rb0": T_base}; changed = True
    while changed:
        changed = False
        for j in model["joints"]:
            if j["parent"] in T and j["child"] not in T:
                M = T[j["parent"]] @ j["T"]
                if j["type"] in ("revolute", "continuous"):
                    R_ = np.eye(4); R_[:3, :3] = Rot.from_rotvec(j["axis"] / np.linalg.norm(j["axis"]) * q.get(j["name"], 0.0)).as_matrix(); M = M @ R_
                elif j["type"] == "prismatic":
                    P_ = np.eye(4); P_[:3, 3] = j["axis"] / np.linalg.norm(j["axis"]) * q.get(j["name"], 0.0); M = M @ P_
                T[j["child"]] = M; changed = True
    return T


# ------------------------------------------------------------------ one sequence, aligned to joint-state times
def load(seq_dir, index_row):
    obj = index_row["Object"]; date = index_row["recording date(marker set id)"]
    tj, Q, raw_t = joint_states(seq_dir, obj); tp, P = rb_poses(seq_dir); tw, F, M, frame = wrench(seq_dir)
    model = object_model(obj, date); cam = camera(seq_dir)
    t0 = max(tj[0], tp[0], tw[0]); t1 = min(tj[-1], tp[-1], tw[-1]); keep = (tj >= t0) & (tj <= t1); t = tj[keep]
    interp = lambda ts, X: np.stack([np.interp(t, ts, X[:, k]) for k in range(X.shape[1])], 1)

    def pose_series(mid):
        Pm, Qm = P[mid]; Qm = Qm.copy()
        for i in range(1, len(Qm)):                                                    # hemisphere continuity before interpolation
            if Qm[i] @ Qm[i - 1] < 0:
                Qm[i] = -Qm[i]
        Pi = interp(tp, Pm); Qi = interp(tp, Qm); Qi /= np.linalg.norm(Qi, axis=1, keepdims=True)
        return np.stack([T_from(a, b) for a, b in zip(Pi, Qi)])
    poses = {mid: pose_series(mid) for mid in P}
    return dict(seq=os.path.basename(seq_dir), obj=obj, date=date, index=index_row, t=t - t[0], t_abs=t, q={k: v[keep] for k, v in Q.items()},
                poses=poses, ft_t=tw, ft_F=F, ft_M=M, ft_frame=frame, model=model, cam=cam,
                raw_time_dups=int((np.diff(raw_t) < 1e-3).sum()), header_dt=dict(median=float(np.median(np.diff(tj))), min=float(np.diff(tj).min()), max=float(np.diff(tj).max())),
                rb_dt=float(np.median(np.diff(tp))), mocap_rows_dropped=rb_poses.dropped, ft_dt=float(np.median(np.diff(tw))), marker_ids=sorted(P))


def index_rows():
    return {r["Name"]: r for r in csv.DictReader(open(f"{ROOT}/interactions_index.csv"))}
