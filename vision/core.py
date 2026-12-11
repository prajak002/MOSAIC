"""Rendering and measured layers for the vision film.
Layers (all from the simulator state, none invented): RGB (MuJoCo), body segmentation, depth, body-bound Gaussians (gsplat),
contacts (position, normal, normal force from mj_contactForce), body trajectories."""
import math, numpy as np, torch, mujoco
from gsplat import rasterization
dev = "cuda:0"
PAL = np.array([[64, 224, 208], [255, 170, 60], [120, 160, 255], [240, 90, 120], [160, 230, 110], [200, 140, 255], [255, 220, 90], [90, 200, 255],
                [255, 120, 70], [130, 255, 200], [230, 150, 200], [180, 180, 255]], np.uint8)


def cam_basis(look, dist, az, el):
    az, el = math.radians(az), math.radians(el); fwd = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    pos = np.asarray(look) - fwd * dist; r = np.cross(fwd, [0, 0, 1.0]); r /= np.linalg.norm(r); u = np.cross(r, fwd); return pos, fwd, r, u


def project(pts, cam, W, H, fovy):
    pos, fwd, r, u = cam_basis(*cam); v = np.atleast_2d(pts) - pos; z = v @ fwd; f = (H / 2) / math.tan(math.radians(fovy) / 2)
    return np.stack([W / 2 + f * (v @ r) / z, H / 2 - f * (v @ u) / z], -1), z


def mjcam(cam):
    c = mujoco.MjvCamera(); c.lookat[:] = cam[0]; c.distance = cam[1]; c.azimuth = cam[2]; c.elevation = cam[3]; return c


def geom_rgba(m, g):
    mid = m.geom_matid[g]; c = m.mat_rgba[mid] if mid >= 0 and np.allclose(m.geom_rgba[g], [0.5, 0.5, 0.5, 1]) else m.geom_rgba[g]; return c


def sample_gaussians(m, per=160, skip_bodies=(0,)):
    """Body-bound Gaussians: points on every visible geom surface, stored in the geom frame. -> dict of arrays."""
    rng = np.random.default_rng(0); P, G, C, S = [], [], [], []
    for g in range(m.ngeom):
        b = m.geom_bodyid[g]; t = m.geom_type[g]; sz = m.geom_size[g]; c = geom_rgba(m, g)
        if b in skip_bodies or c[3] < 0.05 or t == mujoco.mjtGeom.mjGEOM_PLANE or (m.geom_group[g] == 3 and m.ngeom > 60):
            continue
        if t == mujoco.mjtGeom.mjGEOM_MESH:
            mi = m.geom_dataid[g]; V = m.mesh_vert[m.mesh_vertadr[mi]:m.mesh_vertadr[mi] + m.mesh_vertnum[mi]]
            pts = V[rng.choice(len(V), min(per, len(V)), replace=False)] if len(V) else np.zeros((0, 3)); ext = np.ptp(V, 0).mean() if len(V) else 0.01
        elif t == mujoco.mjtGeom.mjGEOM_BOX:
            n = per; f = rng.integers(0, 6, n); uv = rng.uniform(-1, 1, (n, 2)); pts = np.zeros((n, 3))
            ax = f // 2; sg = np.where(f % 2, 1, -1)
            for i in range(n):
                o = [k for k in range(3) if k != ax[i]]; pts[i, ax[i]] = sg[i] * sz[ax[i]]; pts[i, o[0]] = uv[i, 0] * sz[o[0]]; pts[i, o[1]] = uv[i, 1] * sz[o[1]]
            ext = sz.mean() * 2
        elif t in (mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_ELLIPSOID):
            v = rng.normal(size=(per, 3)); v /= np.linalg.norm(v, axis=1, keepdims=True); pts = v * (sz if t == mujoco.mjtGeom.mjGEOM_ELLIPSOID else sz[0]); ext = sz[0] * 2
        elif t in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER):
            a = rng.uniform(0, 2 * math.pi, per); z = rng.uniform(-sz[1], sz[1], per); pts = np.stack([sz[0] * np.cos(a), sz[0] * np.sin(a), z], 1); ext = max(sz[0] * 2, sz[1])
        else:
            continue
        n = len(pts); P.append(pts); G.append(np.full(n, g)); C.append(np.tile(c[:3], (n, 1))); S.append(np.full(n, ext / math.sqrt(n) * 1.1))
    return dict(p=np.concatenate(P).astype(np.float32), g=np.concatenate(G), c=np.concatenate(C).astype(np.float32), s=np.concatenate(S).astype(np.float32))


def render_gaussians(GS, d, m, cam, W, H, fovy, colors=None, bg=(0.03, 0.035, 0.045), scale=1.0):
    R = d.geom_xmat[GS["g"]].reshape(-1, 3, 3); x = np.einsum("nij,nj->ni", R, GS["p"]) + d.geom_xpos[GS["g"]]
    pos, fwd, r, u = cam_basis(*cam); Rv = np.stack([r, -u, fwd]); V = np.eye(4); V[:3, :3] = Rv; V[:3, 3] = -Rv @ pos
    f = (H / 2) / math.tan(math.radians(fovy) / 2); K = torch.tensor([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], dtype=torch.float32, device=dev)
    t = lambda a: torch.tensor(np.ascontiguousarray(a), dtype=torch.float32, device=dev); n = len(x)
    sc = t(np.repeat(GS["s"][:, None] * scale, 3, 1)); col = t(GS["c"] if colors is None else colors)
    img, a, _ = rasterization(t(x), t(np.tile([1, 0, 0, 0], (n, 1))), sc, torch.full((n,), 0.9, device=dev), col, t(V)[None], K[None], W, H, packed=False)
    img = img[0] + (1 - a[0]) * torch.tensor(bg, device=dev); return (img.clamp(0, 1) * 255).byte().cpu().numpy()


def simulate(w, W, H, layers=("rgb",), gs_scale=1.0):
    """Run world w; return list of frames: dict(rgb, seg, gauss, contacts[(xy, nxy, force)], bodies{name: xy}, t)."""
    m, d = w.m, w.d; R = mujoco.Renderer(m, H, W); fovy = m.vis.global_.fovy; out = []
    GS = sample_gaussians(m) if "gauss" in layers else None
    if GS is not None:
        bcol = PAL[(m.geom_bodyid[GS["g"]] * 7) % len(PAL)] / 255.0
    f6 = np.zeros(6); steps = int(w.T / m.opt.timestep)
    for k in range(steps):
        w.ctrl(m, d); mujoco.mj_step(m, d)
        if k % w.every:
            continue
        cam = w.cam(d.time); fr = dict(t=d.time, cam=cam)
        R.update_scene(d, mjcam(cam)); fr["rgb"] = R.render().copy()
        if "seg" in layers:
            R.enable_segmentation_rendering(); R.update_scene(d, mjcam(cam)); sg = R.render()[..., 0].copy(); R.disable_segmentation_rendering()
            gid = np.where(sg >= 0, sg, 0); body = np.where(sg >= 0, m.geom_bodyid[np.clip(gid, 0, m.ngeom - 1)], -1)
            img = PAL[(np.clip(body, 0, None) * 7) % len(PAL)].copy(); img[body <= 0] = (14, 16, 20); fr["seg"] = img
        if "depth" in layers:
            R.enable_depth_rendering(); R.update_scene(d, mjcam(cam)); dp = R.render().copy(); R.disable_depth_rendering(); fr["depth"] = dp
        if GS is not None:
            fr["gauss"] = render_gaussians(GS, d, m, cam, W, H, fovy, scale=gs_scale); fr["gauss_body"] = render_gaussians(GS, d, m, cam, W, H, fovy, colors=bcol, scale=gs_scale)
        cs = []
        for i in range(d.ncon):
            c = d.contact[i]; mujoco.mj_contactForce(m, d, i, f6)
            if f6[0] < 0.05:
                continue
            nrm = c.frame[:3]; L = 0.03 * w.params.get("arrow", 1.0) * (1 + math.log1p(f6[0]))
            xy, _ = project(np.stack([c.pos, c.pos + nrm * L]), cam, W, H, fovy); cs.append((xy[0], xy[1], float(f6[0]), int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])))
        fr["contacts"] = cs
        fr["bodies"] = {nm: project(d.xpos[m.body(nm).id], cam, W, H, fovy)[0][0] for nm in list(w.labels) + list(w.track)}
        fr["world"] = {nm: d.xpos[m.body(nm).id].copy() for nm in w.track}
        out.append(fr)
    return out
