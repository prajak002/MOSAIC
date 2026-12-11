"""Real2Twin unified per-trial schema.

Every field is either data or None.  Nothing is filled in: a dataset without calibration has camera=None, a dataset without
measured friction has friction=None.  Every physical value carries a provenance tag:
  measured   - measured in the real world by the dataset authors (scale, dynamometer, ...)
  simulated  - simulator input parameter of a synthetic dataset (exact ground truth for that simulator)
  setting    - known experimental setting (e.g. ramp angle), not a per-object measurement
  estimated  - produced by our pipeline (never written by a loader)

Conventions (enforced by validate):
  cameras: OpenCV pinhole.  K (3,3) in pixels; world_to_cam (T,4,4) maps world -> camera, camera looks along +z, y down.
  poses:   world frame, metres, quaternions (w, x, y, z).
"""
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Any
import numpy as np

PROVENANCE = ("measured", "simulated", "setting", "estimated")
SCHEMA_VERSION = "0.1.0"


@dataclass
class Value:
    value: Any
    source: str
    note: str = ""

    def __post_init__(s):
        assert s.source in PROVENANCE, s.source


@dataclass
class ObjectInfo:
    oid: int
    name: str
    role: str = ""                                    # e.g. target / probe / zone / distractor / occluder / slider
    mass: Optional[Value] = None                      # kg
    volume: Optional[Value] = None                    # m^3
    static_friction: Optional[Value] = None
    dynamic_friction: Optional[Value] = None
    restitution: Optional[Value] = None
    mesh: Optional[Dict[str, np.ndarray]] = None      # {"vertices": (V,3), "faces": (F,3)} in the object frame, scale applied
    seg_color: Optional[np.ndarray] = None            # (3,) uint8 colour of the object in the segmentation image


@dataclass
class Trial:
    dataset: str
    trial_id: str
    split: Optional[str]                              # only if the dataset defines one; our own splits live in manifests
    real: bool
    fps: float
    n_frames: int
    views: List[str]                                  # names of the image streams
    objects: List[ObjectInfo]
    K: Optional[Dict[str, np.ndarray]] = None         # per view (3,3)
    world_to_cam: Optional[Dict[str, np.ndarray]] = None   # per view (T,4,4)
    positions: Optional[np.ndarray] = None            # (T, n_obj, 3)
    quaternions: Optional[np.ndarray] = None          # (T, n_obj, 4) w x y z
    contacts: Optional[List[Dict[str, Any]]] = None   # [{"frame", "pair": (oid, oid), "points": (k,3)}]
    settings: Dict[str, Value] = field(default_factory=dict)
    files: Dict[str, str] = field(default_factory=dict)        # raw sources for lazy frame access
    provenance: Dict[str, str] = field(default_factory=dict)   # dataset version, url, loader version


def validate(t: Trial):
    n = len(t.objects); T = t.n_frames
    assert t.fps > 0 and T > 0 and t.views
    if t.positions is not None:
        assert t.positions.shape == (T, n, 3), t.positions.shape
    if t.quaternions is not None:
        assert t.quaternions.shape == (T, n, 4); qn = np.linalg.norm(t.quaternions, axis=-1); assert np.allclose(qn, 1, atol=1e-3), qn.min()
    if t.K is not None:
        for v, K in t.K.items():
            assert v in t.views and K.shape == (3, 3) and K[2, 2] == 1
    if t.world_to_cam is not None:
        for v, M in t.world_to_cam.items():
            assert M.shape == (T, 4, 4) and np.allclose(M[:, 3], [0, 0, 0, 1])
            R = M[:, :3, :3]; assert np.allclose(R @ R.transpose(0, 2, 1), np.eye(3), atol=1e-3)
    ids = [o.oid for o in t.objects]; assert len(set(ids)) == n
    for o in t.objects:
        for k in ("mass", "volume", "static_friction", "dynamic_friction", "restitution"):
            v = getattr(o, k); assert v is None or isinstance(v, Value)
    return True
