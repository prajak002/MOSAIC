"""5-body Gaussian binding for scene 3 (same API as gs2: local_gaussians, world, render, UN, COL, NB, NG, QL, qmul)."""
import torch
import gs2
from gs2 import world, render as _render, UN, QL, qmul, UP, W, H, camera

NB, NG = 5, gs2.NG
COL = torch.tensor([[0.15, 0.35, 0.85], [0.2, 0.75, 0.85], [0.45, 0.3, 0.85], [0.95, 0.55, 0.1], [0.9, 0.8, 0.15]])


def local_gaussians(geo):
    """geo (B,20): ax ay ayaw l1x l1y l2x l2y l3x l3y h b hb bx by byaw c hc cx cy cyaw."""
    l1x, l1y, l2x, l2y, l3x, l3y, h, b, hb = (geo[:, i] for i in range(3, 12)); c, hc = geo[:, 15], geo[:, 16]
    half = torch.stack([torch.stack(v, -1) for v in ((l1x, l1y, h), (l2x, l2y, h), (l3x, l3y, h), (b, b, hb), (c, c, hc))], 1)
    mu = UP.to(geo)[None, None] * half[:, :, None]; mu[:, 1, :, 0] += l2x[:, None]; mu[:, 2, :, 0] += l3x[:, None]
    return mu, half, torch.stack([h, h, h, hb, hc], -1)


def render(means, quats, half, tip=None, colors=None, bg=0.8):
    if colors is None:
        colors = COL.to(means.device).repeat_interleave(NG, 0)[None].expand(means.shape[0], -1, -1)
    return _render(means, quats, half, tip, colors, bg)
