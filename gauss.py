"""Mechanism-bound Gaussians: every Gaussian lives in the local frame of one physical body and moves only with that body.

bind(m)            -> Gaussians sampled on each body's collision geometry (local mean, local covariance, colour, body index)
pose(G, xpos, xmat) -> world-space means and covariances for one simulator state
render(...)        -> a small EWA splatting rasteriser (numpy) so a simulator state, or a model's predicted state, becomes an image
"""
import numpy as np, mujoco

BODIES = ("l1", "l2", "l3", "box")


def _disc(n_hat, s_t, s_n):
    """Covariance of a flat disc Gaussian with normal n_hat (rows)."""
    a = np.where(np.abs(n_hat[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]]); t1 = np.cross(n_hat, a); t1 /= np.linalg.norm(t1, axis=1, keepdims=True); t2 = np.cross(n_hat, t1)
    return s_t ** 2 * (t1[:, :, None] * t1[:, None, :] + t2[:, :, None] * t2[:, None, :]) + s_n ** 2 * n_hat[:, :, None] * n_hat[:, None, :]


def bind(m, spacing=0.012, seed=0):
    rng = np.random.default_rng(seed); mu, cov, col, bid, nrm = [], [], [], [], []
    for bi, bn in enumerate(BODIES):
        b = m.body(bn).id
        for g in range(m.ngeom):
            if m.geom_bodyid[g] != b:
                continue
            size, gp, gm, rgba, typ = m.geom_size[g], m.geom_pos[g], np.zeros(9), m.geom_rgba[g], m.geom_type[g]
            mujoco.mju_quat2Mat(gm, m.geom_quat[g]); gm = gm.reshape(3, 3)
            if typ == mujoco.mjtGeom.mjGEOM_BOX:
                P, N = [], []
                for ax in range(3):
                    for sg in (-1, 1):
                        u, v = [a for a in range(3) if a != ax]; n = max(8, int(4 * size[u] * size[v] / spacing ** 2))
                        p = np.zeros((n, 3)); p[:, ax] = sg * size[ax]; p[:, u] = rng.uniform(-size[u], size[u], n); p[:, v] = rng.uniform(-size[v], size[v], n)
                        nn = np.zeros((n, 3)); nn[:, ax] = sg; P.append(p); N.append(nn)
                P, N = np.concatenate(P), np.concatenate(N)
            elif typ == mujoco.mjtGeom.mjGEOM_SPHERE:
                n = max(40, int(4 * np.pi * size[0] ** 2 / spacing ** 2)); N = rng.normal(size=(n, 3)); N /= np.linalg.norm(N, axis=1, keepdims=True); P = N * size[0]
            elif typ == mujoco.mjtGeom.mjGEOM_CAPSULE:       # local axis z, half-length size[1], radius size[0]
                r, hl = size[0], size[1]; n = max(60, int((2 * np.pi * r * 2 * hl + 4 * np.pi * r * r) / spacing ** 2))
                z = rng.uniform(-hl - r, hl + r, n); th = rng.uniform(0, 2 * np.pi, n); zc = np.clip(z, -hl, hl); dz = z - zc; rr = np.sqrt(np.maximum(r * r - dz * dz, 0))
                N = np.stack([rr * np.cos(th), rr * np.sin(th), dz], 1) / r; P = np.stack([rr * np.cos(th), rr * np.sin(th), z], 1)
            else:
                continue
            P = P @ gm.T + gp; N = N @ gm.T
            mu.append(P); nrm.append(N); cov.append(_disc(N, spacing * 0.75, spacing * 0.15)); col.append(np.tile(rgba[:3], (len(P), 1))); bid.append(np.full(len(P), bi))
    return dict(mu=np.concatenate(mu), cov=np.concatenate(cov), col=np.concatenate(col), bid=np.concatenate(bid), nrm=np.concatenate(nrm))


def pose(G, xpos, xmat):
    """xpos (4,3), xmat (4,3,3) for BODIES -> world means (N,3), covariances (N,3,3), normals (N,3)."""
    R = xmat[G["bid"]]; return np.einsum("nij,nj->ni", R, G["mu"]) + xpos[G["bid"]], R @ G["cov"] @ R.transpose(0, 2, 1), np.einsum("nij,nj->ni", R, G["nrm"])


def camera(m, d, name="cam"):
    c = m.camera(name).id; return d.cam_xpos[c].copy(), d.cam_xmat[c].reshape(3, 3).copy(), float(m.cam_fovy[c])


def render(mu, cov, col, nrm, cam, W=320, H=240, bg=(0.78, 0.78, 0.76), light=(0.3, -0.4, 0.85)):
    """Front-to-back alpha compositing of projected Gaussians.  Returns image (H,W,3) and coverage alpha (H,W)."""
    cp, cR, fovy = cam; f = 0.5 * H / np.tan(np.radians(fovy) / 2)
    pc = (mu - cp) @ cR; z = -pc[:, 2]; keep = z > 0.05                         # camera looks along -z, x right, y up
    view = (cp - mu); view /= np.linalg.norm(view, axis=1, keepdims=True); keep &= (nrm * view).sum(1) > 0.0     # back-face cull
    lv = np.asarray(light) / np.linalg.norm(light); shade = 0.45 + 0.55 * np.clip(nrm @ lv, 0, 1)
    idx = np.where(keep)[0]; idx = idx[np.argsort(z[idx])]
    img = np.zeros((H, W, 3)); T = np.ones((H, W))
    for i in idx:
        x, y, zz = pc[i, 0], pc[i, 1], z[i]; u, v = W / 2 + f * x / zz, H / 2 - f * y / zz
        J = np.array([[f / zz, 0, f * x / zz ** 2], [0, -f / zz, -f * y / zz ** 2]]) @ np.diag([1, 1, -1.0]) @ cR.T
        S = J @ cov[i] @ J.T + 0.3 * np.eye(2); r = int(3 * np.sqrt(max(S[0, 0], S[1, 1]))) + 1
        x0, x1, y0, y1 = max(0, int(u) - r), min(W, int(u) + r + 1), max(0, int(v) - r), min(H, int(v) + r + 1)
        if x0 >= x1 or y0 >= y1:
            continue
        Si = np.linalg.inv(S); dx = np.arange(x0, x1) + 0.5 - u; dy = np.arange(y0, y1) + 0.5 - v
        a = 0.95 * np.exp(-0.5 * (Si[0, 0] * dx[None] ** 2 + 2 * Si[0, 1] * dx[None] * dy[:, None] + Si[1, 1] * dy[:, None] ** 2))
        t = T[y0:y1, x0:x1]; img[y0:y1, x0:x1] += (t * a)[..., None] * col[i] * shade[i]; T[y0:y1, x0:x1] = t * (1 - a)
    return img + T[..., None] * np.asarray(bg), 1 - T
