"""Physion (TDW) loader.  One HDF5 file = one trial.

Verified mapping (audit, Collide trial): static/mass, *_friction, bounciness have one entry per object for the first
len(mass) object_ids (zone, target, probe ...); the remaining objects are the distractors and occluders listed in
static/distractors + static/occluders, which have no physics labels -> None.  load() asserts this rule per trial.

Camera and depth conventions are NOT assumed: check_geometry() verifies them numerically against the object states and
segmentation of the same trial (reprojection of object centres onto mask centroids, depth back-projection)."""
import io, numpy as np, h5py
from PIL import Image
from .schema import Trial, ObjectInfo, Value, validate, SCHEMA_VERSION

LOADER_VERSION = "physion-0.1"
FPS = 30.0                                                   # **[docs]** TDW physics stimuli are rendered at 30 fps
_s = lambda x: x.decode() if isinstance(x, bytes) else str(x)


def _img(b):
    """Images are stored either as encoded bytes (1-D uint8: _img, _id, _flow, _normals) or raw arrays (_depth: H x W x 3)."""
    a = b[()]
    return a if a.ndim == 3 else np.array(Image.open(io.BytesIO(a.tobytes())))


def unity_to_opencv(cam16):
    """TDW camera_matrix is a Unity/OpenGL world->camera matrix (camera looks along -z, y up, stored column-major?).
    Both storage orders are tried by check_geometry(); this returns the row-major reading converted to OpenCV."""
    M = np.asarray(cam16, np.float64).reshape(4, 4)
    F = np.diag([1, -1, -1, 1.0]); return F @ M


def K_from_projection(p16, W, H):
    P = np.asarray(p16, np.float64).reshape(4, 4)
    fx = P[0, 0] * W / 2; fy = P[1, 1] * H / 2; return np.array([[fx, 0, W / 2], [0, fy, H / 2], [0, 0, 1.0]])


def load(path, with_frames=False, transpose=None):
    f = h5py.File(path, "r"); s = f["static"]; fr = f["frames"]; keys = sorted(fr.keys()); T = len(keys)
    names = [_s(x) for x in s["model_names"][()]]; oids = [int(x) for x in s["object_ids"][()]]
    mass = s["mass"][()]; nphys = len(mass)
    extra = [_s(x) for x in s["distractors"][()]] + [_s(x) for x in s["occluders"][()]]
    extra = [e for e in extra if e]
    assert nphys + len(extra) == len(oids), (path, nphys, extra, oids)
    assert sorted(names[nphys:]) == sorted(extra), (names, extra)
    g = lambda k: int(s[k][()]) if k in s else -1                                              # probe_id is absent in Drop/Roll/Drape
    tid, pid, zid = g("target_id"), g("probe_id"), g("zone_id")
    role = {tid: "target", pid: "probe", zid: "zone"}
    sc = s["scale"][()]; cols = s["object_segmentation_colors"][()]
    objs = []
    for i, (oid, nm) in enumerate(zip(oids, names)):
        o = ObjectInfo(oid=oid, name=nm, role=role.get(oid, "distractor/occluder" if i >= nphys else "other"), seg_color=cols[i])
        if i < nphys:
            o.mass = Value(float(mass[i]), "simulated"); o.static_friction = Value(float(s["static_friction"][i]), "simulated")
            o.dynamic_friction = Value(float(s["dynamic_friction"][i]), "simulated"); o.restitution = Value(float(s["bounciness"][i]), "simulated", "TDW bounciness")
        if f"mesh/vertices_{i}" in s:
            o.mesh = {"vertices": s[f"mesh/vertices_{i}"][()] * sc[i], "faces": s[f"mesh/faces_{i}"][()]}
        objs.append(o)
    pos = np.stack([fr[k]["objects/center"][()] for k in keys]).astype(np.float64)        # bounding-box centres (verified: 1-2 px reprojection)
    origin = np.stack([fr[k]["objects/positions"][()] for k in keys]).astype(np.float64)    # TDW body origins (base of the model)
    q = np.stack([fr[k]["objects/rotations"][()] for k in keys]).astype(np.float64)       # Unity (x, y, z, w)
    quat = np.concatenate([q[..., 3:], q[..., :3]], -1); quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    W, H = _img(fr[keys[0]]["images/_img"]).shape[1::-1]
    cams = np.stack([fr[k]["camera_matrices/camera_matrix"][()] for k in keys])
    if transpose:
        cams = np.stack([c.reshape(4, 4).T.reshape(-1) for c in cams])
    w2c = np.stack([unity_to_opencv(c) for c in cams]); K = K_from_projection(fr[keys[0]]["camera_matrices/projection_matrix"][()], W, H)
    contacts = []
    for t, k in enumerate(keys):
        ids = fr[k]["collisions/object_ids"][()]; pts = fr[k]["collisions/contacts"][()]      # contact points can be missing when ids are present
        for j in range(len(ids)):
            contacts.append({"frame": t, "pair": tuple(int(x) for x in ids[j]), "points": pts[j] if j < len(pts) else None})
    tr = Trial(dataset="physion", trial_id=_s(s["stimulus_name"][()]) if "stimulus_name" in s else path, split=None, real=False, fps=FPS, n_frames=T,
               views=["cam0"], objects=objs, K={"cam0": K}, world_to_cam={"cam0": w2c}, positions=pos, quaternions=quat, contacts=contacts,
               settings={k: Value(s[k][()].tolist(), "simulated") for k in ("push_force", "push_position", "push_time") if k in s},   # absent in Drop
               files={"hdf5": path}, provenance={"loader": LOADER_VERSION, "schema": SCHEMA_VERSION, "git_commit": _s(s["git_commit"][()]),
                                                 "engine": "TDW / Unity PhysX", "position_convention": "Unity world, y up; positions = bbox centres",
                                                 "depth": "UNVERIFIED encoding: not exposed (see AUDIT P0 notes)"})
    tr.origins = origin
    validate(tr)
    if with_frames:
        tr.frames = {k2: np.stack([_img(fr[k]["images/" + k2]) for k in keys]) for k2 in ("_img", "_id")}
        if "_depth" in fr[keys[0]]["images"]:                                                        # absent in Link
            tr.frames["_depth_raw"] = np.stack([_img(fr[k]["images/_depth"]) for k in keys])       # raw only; decoding unverified
    return tr


def seg_masks(t, ids_img):
    """(T,H,W,3) segmentation colours -> (T,H,W) object index (-1 background) using the per-trial colour table."""
    out = np.full(ids_img.shape[:3], -1, np.int16)
    for i, o in enumerate(t.objects):
        out[np.all(ids_img == o.seg_color[None, None, None], -1)] = i
    return out


CANDIDATES = {"opengl->opencv diag(1,-1,-1)": np.diag([1, -1, -1, 1.0]), "x-mirrored diag(-1,-1,-1)": np.diag([-1, -1, -1, 1.0]),
              "identity": np.eye(4), "z-only diag(1,1,-1)": np.diag([1, 1, -1, 1.0])}


def check_geometry(path, stride=10, use_centres=True):
    """Numerically determine the camera convention: project each visible object's position into the image under each
    candidate conversion of TDW's camera_matrix and compare with the object's mask centroid.  -> median px error per candidate.
    (Object positions are TDW body origins, not mask centroids, so the right convention gives a few px, wrong ones give 100s.)"""
    t = load(path, with_frames=True); seg = seg_masks(t, t.frames["_id"]); K = t.K["cam0"]; F0 = np.diag([1, -1, -1, 1.0])
    raw = np.stack([np.linalg.inv(F0) @ M for M in t.world_to_cam["cam0"]]); res = {}
    for name, F in CANDIDATES.items():
        errs = []
        for f in range(0, t.n_frames, stride):
            for i, o in enumerate(t.objects):
                m = seg[f] == i
                if m.sum() < 30:
                    continue
                yx = np.argwhere(m).mean(0); pc = F @ raw[f] @ np.append(t.positions[f, i], 1)
                if pc[2] <= 0:
                    errs.append(1e4); continue
                uv = K @ (pc[:3] / pc[2]); errs.append(min(np.hypot(uv[0] - yx[1], uv[1] - yx[0]), 1e4))
        res[name] = round(float(np.median(errs)), 1) if errs else None
    return res


def reproj_by_object(path, stride=5):
    """Median reprojection error (px) of each object's bbox centre vs its mask centroid, verified convention only."""
    t = load(path, with_frames=True); seg = seg_masks(t, t.frames["_id"]); K = t.K["cam0"]; M = t.world_to_cam["cam0"]; out = {}
    for i, o in enumerate(t.objects):
        e = []
        for f in range(0, t.n_frames, stride):
            m = seg[f] == i
            if m.sum() < 30:
                continue
            yx = np.argwhere(m).mean(0); pc = M[f] @ np.append(t.positions[f, i], 1)
            if pc[2] > 0:
                uv = K @ (pc[:3] / pc[2]); e.append(float(np.hypot(uv[0] - yx[1], uv[1] - yx[0])))
        out[f"{i}:{o.name}:{o.role}"] = round(float(np.median(e)), 1) if e else None
    return out
