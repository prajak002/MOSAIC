"""Physics 101 (MIT, BMVC 2016) loader.  Real data, 5 views per trial, no calibration.

Layout (verified): phys101/scenarios/{scenario}/{object}/{setting}/{trial}/{view}.mp4 for ramp, fall, spring, multi;
liquid has no setting level.  Measured per object: mass (g) and volume (ml) in phys101/objects/{mass,vol}.
Known per setting: ramp angle (10 or 20 deg) and the resting object on the table (cardbox or styrofoam); fall surface;
spring type.  NOT available: camera intrinsics/extrinsics, friction, restitution, spring constants, masses of the
cardbox / styrofoam / ramp.  Those stay None."""
import os, re, json, subprocess, numpy as np
from .schema import Trial, ObjectInfo, Value, validate, SCHEMA_VERSION

LOADER_VERSION = "physics101-0.1"
VIEWS = ("Camera_1", "Camera_2", "Kinect_RGB_1", "Kinect_FullDepth_1", "Kinect_RGB-D_1")
FPS = {"Camera_1": 30000 / 1001, "Camera_2": 30000 / 1001, "Kinect_RGB_1": 30.0, "Kinect_FullDepth_1": 30.0, "Kinect_RGB-D_1": 30.0}   # verified by ffprobe on samples
LANDING = {"01": "green cardbox", "02": "styrofoam"}


def read_table(fn):
    return {l.split()[0]: float(l.split()[1]) for l in open(fn) if l.strip()}


def index(root):
    """-> list of (scenario, object, setting or None, trial, dir)."""
    out = []; sc = os.path.join(root, "scenarios")
    for s in sorted(os.listdir(sc)):
        for o in sorted(os.listdir(os.path.join(sc, s))):
            base = os.path.join(sc, s, o)
            for a in sorted(os.listdir(base)):
                p = os.path.join(base, a)
                subs = sorted(os.listdir(p))
                if all(os.path.isdir(os.path.join(p, x)) for x in subs) and subs and not any(x.endswith(".mp4") for x in subs):
                    out += [(s, o, a, t, os.path.join(p, t)) for t in subs]
                else:
                    out.append((s, o, None, a, p))
    return out


def probe(fn):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,nb_frames,r_frame_rate", "-of", "json", fn],
                       capture_output=True, text=True)
    st = json.loads(r.stdout)["streams"][0]; return int(st["width"]), int(st["height"]), int(st.get("nb_frames", 0)), st["r_frame_rate"]


def settings_for(scn, setting):
    S = {}
    if scn == "ramp" and setting:
        S["ramp_angle_deg"] = Value(float(setting.split("_")[0]), "setting"); S["landing_object"] = Value(LANDING[setting.split("_")[1]], "setting")
    elif scn == "multi" and setting:
        a, b = setting.split("_"); S["first_object"] = Value(LANDING[a], "setting"); S["second_object"] = Value(LANDING[b], "setting")
        S["ramp_angle_deg"] = Value(None, "setting", "not stated in the readme for multi")
    elif scn == "fall":
        S["surface"] = Value(setting, "setting")
    elif scn == "spring":
        S["spring"] = Value(setting, "setting")
    return S


def load(entry, root, mass, vol, probe_frames=True):
    scn, obj, setting, trial, d = entry
    files = {v: os.path.join(d, v + ".mp4") for v in VIEWS}; missing = [v for v, f in files.items() if not os.path.exists(f)]
    views = [v for v in VIEWS if v not in missing]
    meta = {}
    for v in list(views):
        try:
            meta[v] = probe(files[v]) if probe_frames else None
        except Exception:                                                                     # unreadable video: dropped from views, reported
            views.remove(v); missing.append(v + " (unreadable)")
    nf = min(m[2] for m in meta.values() if m) if any(meta.values()) else 1
    o = ObjectInfo(oid=0, name=obj, role="slider" if scn in ("ramp", "multi") else "object",                # no entry in the tables -> None (not guessed)
                   mass=Value(mass[obj] / 1000.0, "measured", "kg, from objects/mass (g)") if obj in mass else None,
                   volume=Value(vol[obj] * 1e-6, "measured", "m^3, from objects/vol (ml)") if obj in vol else None)
    objs = [o]
    if scn == "ramp":
        objs.append(ObjectInfo(oid=1, name=LANDING[setting.split("_")[1]], role="resting object"))
    if scn == "multi":
        a, b = setting.split("_"); objs += [ObjectInfo(oid=1, name=LANDING[a], role="resting object 1"), ObjectInfo(oid=2, name=LANDING[b], role="resting object 2")]
    t = Trial(dataset="physics101", trial_id=f"{scn}/{obj}/{setting or '-'}/{trial}", split=None, real=True, fps=FPS["Camera_1"], n_frames=max(nf, 1), views=views,
              objects=objs, K=None, world_to_cam=None, positions=None, quaternions=None, contacts=None, settings=settings_for(scn, setting),
              files=files, provenance={"loader": LOADER_VERSION, "schema": SCHEMA_VERSION, "release": "phys101_v1.0 (Jan 4, 2017)",
                                       "calibration": "none in release", "sync": "readme states the 5 videos are temporally aligned (not yet verified)",
                                       "video_meta": json.dumps({v: m for v, m in meta.items()}), "missing_views": json.dumps(missing)})
    validate(t); return t
