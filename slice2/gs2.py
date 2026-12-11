"""Body-bound 3D Gaussians for scene2 and a differentiable gsplat renderer (torch, batched over scenes x frames).

Each body (A1, A2, B) carries 48 surface Gaussians (flat discs) in its local frame.  A planar pose (x, y, yaw) per body
places them in the world.  The tip is drawn as 16 small red Gaussians.  Everything is differentiable in the poses
(and in free per-Gaussian means, for unbound models)."""
import math, numpy as np, torch
from gsplat import rasterization

NB, NG = 3, 48
COL = torch.tensor([[0.15, 0.35, 0.85], [0.2, 0.75, 0.85], [0.95, 0.55, 0.1]])
W = H = 64


def _unit_pattern(seed=0):
    rng = np.random.default_rng(seed); P, N = [], []
    for ax, sg, n in ((2, 1, 16), (0, 1, 8), (0, -1, 8), (1, 1, 8), (1, -1, 8)):
        u, v = [a for a in range(3) if a != ax]; p = np.zeros((n, 3)); p[:, ax] = sg
        g = np.stack(np.meshgrid(np.linspace(-0.75, 0.75, int(math.sqrt(n * 2)) if ax == 2 else 4), np.linspace(-0.75, 0.75, 4 if ax == 2 else 2)), -1).reshape(-1, 2)[:n]
        p[:, u], p[:, v] = g[:, 0], g[:, 1]; nn = np.zeros((n, 3)); nn[:, ax] = sg; P.append(p); N.append(nn)
    return torch.tensor(np.concatenate(P), dtype=torch.float32), torch.tensor(np.concatenate(N), dtype=torch.float32)


UP, UN = _unit_pattern()


def _quat_z_to(n):
    """Quaternion (w,x,y,z) rotating +z onto unit normal n (..., 3)."""
    z = torch.tensor([0.0, 0.0, 1.0]).expand_as(n); c = torch.cross(z, n, dim=-1); d = (z * n).sum(-1, keepdim=True)
    q = torch.cat([1 + d, c], -1); q = torch.where((d < -0.999), torch.tensor([0.0, 1.0, 0.0, 0.0]).expand_as(q), q)
    return q / q.norm(dim=-1, keepdim=True)


QL = _quat_z_to(UN)                                                     # (48, 4) local disc orientations


def qmul(a, b):
    aw, ax, ay, az = a.unbind(-1); bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def local_gaussians(geo):
    """geo (B,14) -> local means (B,3,48,3), body half-sizes (B,3,3), body frame heights (B,3).
    geo order: ax ay ayaw a1x a1y a2x a2y h h2 b hb bx by byaw."""
    a1x, a1y, a2x, a2y, h, h2, b, hb = (geo[:, i] for i in range(3, 11))
    half = torch.stack([torch.stack([a1x, a1y, h], -1), torch.stack([a2x, a2y, h2], -1), torch.stack([b, b, hb], -1)], 1)
    mu = UP.to(geo)[None, None] * half[:, :, None]; mu[:, 1, :, 0] += a2x[:, None]          # A2's box sits a2x beyond its hinge
    return mu, half, torch.stack([h, h, hb], -1)


def world(mu_loc, zb, pose):
    """mu_loc (B,3,48,3), zb (B,3), pose (B,T,3,3) planar -> means (B,T,144,3), quats (B,T,144,4), body ids (144,)."""
    c, s = torch.cos(pose[..., 2]), torch.sin(pose[..., 2])                                  # (B,T,3)
    x = c[..., None] * mu_loc[:, None, :, :, 0] - s[..., None] * mu_loc[:, None, :, :, 1] + pose[..., None, 0]
    y = s[..., None] * mu_loc[:, None, :, :, 0] + c[..., None] * mu_loc[:, None, :, :, 1] + pose[..., None, 1]
    z = mu_loc[:, None, :, :, 2] + zb[:, None, :, None]
    m = torch.stack([x, y, z.expand_as(x)], -1).flatten(2, 3)
    qy = torch.stack([torch.cos(pose[..., 2] / 2), torch.zeros_like(c), torch.zeros_like(c), torch.sin(pose[..., 2] / 2)], -1)
    q = qmul(qy[..., None, :], QL.to(pose)[None, None, None]).flatten(2, 3)
    return m, q


def camera(dev):
    eye = torch.tensor([0.58, -0.22, 0.95]); at = torch.tensor([0.58, 0.0, 0.0]); up = torch.tensor([0.0, 0.0, 1.0])
    f = (at - eye) / (at - eye).norm(); r = torch.cross(f, up, dim=0); r = r / r.norm(); u = torch.cross(r, f, dim=0)
    R = torch.stack([r, -u, f]); V = torch.eye(4); V[:3, :3] = R; V[:3, 3] = -R @ eye             # OpenCV convention
    fl = 0.5 * W / math.tan(math.radians(50) / 2); K = torch.tensor([[fl, 0, W / 2], [0, fl, H / 2], [0, 0, 1.0]])
    return V.to(dev), K.to(dev)


def render(means, quats, half, tip=None, colors=None, bg=0.8):
    """means (M,144,3), quats (M,144,4) for M images; half (M,3,3) for disc sizes; tip (M,2). -> (M,H,W,3)."""
    M, dev = means.shape[0], means.device
    sc = (half.mean(-1, keepdim=True) * 0.55).repeat_interleave(NG, 1)                     # (M,144,1) disc radius
    scales = torch.cat([sc, sc, sc * 0.15], -1)
    col = COL.to(dev).repeat_interleave(NG, 0)[None].expand(M, -1, -1) if colors is None else colors
    op = torch.full((M, means.shape[1]), 0.95, device=dev)
    if tip is not None:
        k = torch.linspace(0, 2 * math.pi, 9, device=dev)[:-1]
        ring = torch.stack([0.02 * torch.cos(k), 0.02 * torch.sin(k), torch.zeros_like(k)], -1)
        tp = torch.cat([tip, torch.full_like(tip[:, :1], 0.05)], -1)[:, None] + torch.cat([ring, ring * 0.5], 0)[None]
        means = torch.cat([means, tp], 1); quats = torch.cat([quats, torch.tensor([1.0, 0, 0, 0], device=dev).expand(M, 16, 4)], 1)
        scales = torch.cat([scales, torch.full((M, 16, 3), 0.012, device=dev)], 1)
        col = torch.cat([col, torch.tensor([0.9, 0.1, 0.1], device=dev).expand(M, 16, 3)], 1); op = torch.cat([op, torch.full((M, 16), 0.95, device=dev)], 1)
    V, K = camera(dev)
    img, alpha, _ = rasterization(means, quats, scales, op, col, V[None].expand(M, 1, 4, 4), K[None].expand(M, 1, 3, 3), W, H, packed=False)
    img = img[:, 0]; a = alpha[:, 0]
    return img + (1 - a) * bg
