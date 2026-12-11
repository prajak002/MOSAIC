"""MOSAIC slice-2 architecture with switchable parts (see GATES_slice2.md).

  python model2.py KIND SEED GPU          KIND in E1 E2 E3 E4 E5 E7 E8 E6net
Observation encoder  : pos (Gaussian xyz tracks) | 3dgs (+ colour/scale/normal) | rgb (gsplat frames) | full (3dgs + rgb)
Representation       : oracle bodies | learned slots (K=4, no labels) | 4dgs (per-Gaussian deformation)
Physics pathway (E7) : parameter head (supervised) + conditioning on a MuJoCo rollout made with the inferred parameters
E6net                : the amortized parameter network used by E6 and to make E7's simulator inputs."""
import os, sys, json, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from gs2 import local_gaussians, world, render, UN, COL, NB, NG

S = 5.0                        # world metres -> model units (20 cm = 1)
TI = np.arange(0, 75, 3)       # 25 frames used for input and output
NGT = NB * NG
PHY_MEAN = np.array([np.log(0.4), np.log(0.32), np.log(0.17), np.log(0.32), np.log(0.014)], np.float32)
PHY_STD = np.array([0.45, 0.66, 0.72, 0.66, 1.13], np.float32)
CFG = {  # kind: (encoder, representation, physics)
    "E1": ("pos", "oracle", False), "E2": ("rgb", "oracle", False), "E3": ("3dgs", "oracle", False),
    "E4": ("pos", "4dgs", False), "E5": ("pos", "slots", False),
    "E7": ("full", "slots", True), "E8": ("full", "slots", False), "E6net": ("full", "none", True)}


def phy_norm(phy):
    return (np.log(phy[:, :5]) - PHY_MEAN) / PHY_STD


def phy_denorm(z):
    return np.exp(z * PHY_STD + PHY_MEAN)


class Data:
    """Holds one split on the GPU (poses only); Gaussians and images are made per batch."""

    def __init__(s, path, dev, sim=None):
        D = np.load(path); s.n = len(D["geo"]); s.dev = dev; t = lambda a: torch.tensor(a, device=dev)
        s.geo, s.pf, s.pc = t(D["geo"]), t(D["pose_f"][:, TI]), t(D["pose_c"][:, TI])
        s.tf, s.tc = t(D["tip_f"][:, TI]), t(D["tip_c"][:, TI]); s.phy = t(phy_norm(D["phy"])); s.hit = t(D["hit_c"].astype(np.float32))
        s.sim = None if sim is None else t(np.load(sim)["pose_c"][:, TI])             # MuJoCo cf rollout with inferred params
        s.raw = D

    def batch(s, idx, img=False, perm=True):
        geo = s.geo[idx]; o = geo[:, None, :2]; mu, half, zb = local_gaussians(geo)
        gf, qf = world(mu, zb, s.pf[idx]); gc, _ = world(mu, zb, s.pc[idx])                # (b,25,144,3)
        bid = torch.arange(NB, device=s.dev).repeat_interleave(NG)
        yaw0 = s.pf[idx][:, 0, :, 2]; c, si = torch.cos(yaw0), torch.sin(yaw0); n = UN.to(s.dev)
        nrm = torch.stack([c[..., None] * n[:, 0] - si[..., None] * n[:, 1], si[..., None] * n[:, 0] + c[..., None] * n[:, 1], n[:, 2].expand(c.shape + (NG,))], -1).flatten(1, 2)
        attr = torch.cat([COL.to(s.dev)[bid].expand(len(idx), -1, -1), half.repeat_interleave(NG, 1) * 10, nrm], -1)
        b = dict(gf=gf, gc=gc, attr=attr, bid=bid.expand(len(idx), -1), tf=s.tf[idx], tc=s.tc[idx], o=o, phy=s.phy[idx], hit=s.hit[idx], half=half, qf=qf, idx=idx)
        if s.sim is not None:
            b["gs"] = world(mu, zb, s.sim[idx])[0]
        if img:
            T = gf.shape[1]
            with torch.no_grad():
                b["img"] = render(gf.flatten(0, 1), qf.flatten(0, 1), half[:, None].expand(-1, T, -1, -1).flatten(0, 1), s.tf[idx].flatten(0, 1)).view(len(idx), T, 64, 64, 3)
        if perm:                                                                            # unordered Gaussians: no index leaks body identity
            p = torch.stack([torch.randperm(NGT, device=s.dev) for _ in idx])
            g = lambda x: torch.gather(x, -2, p.view(len(idx), *([1] * (x.dim() - 3)), NGT, 1).expand(*x.shape[:-1], x.shape[-1])) if x.dim() >= 3 else torch.gather(x, 1, p)
            for k in ("gf", "gc", "attr", "qf", "gs"):
                if k in b:
                    b[k] = g(b[k])
            b["bid"] = torch.gather(b["bid"], 1, p)
        return b


def mlp(i, h, o, n=2):
    L = [nn.Linear(i, h), nn.SiLU()]
    for _ in range(n - 1):
        L += [nn.Linear(h, h), nn.SiLU()]
    return nn.Sequential(*L, nn.Linear(h, o))


class CNN(nn.Module):
    def __init__(s, H):
        super().__init__()
        s.c = nn.Sequential(nn.Conv2d(3, 32, 4, 2, 1), nn.SiLU(), nn.Conv2d(32, 64, 4, 2, 1), nn.SiLU(), nn.Conv2d(64, 96, 4, 2, 1), nn.SiLU(),
                            nn.Conv2d(96, 128, 4, 2, 1), nn.SiLU(), nn.Flatten(), nn.Linear(128 * 16, H))
        s.g = nn.GRU(H + 4, H, batch_first=True)

    def forward(s, img, tf):
        B, T = img.shape[:2]; f = s.c(img.flatten(0, 1).permute(0, 3, 1, 2)).view(B, T, -1)
        h, _ = s.g(torch.cat([f, tf, torch.diff(tf, dim=1, prepend=tf[:, :1]) * 5], -1)); return h[:, -1]


class Mosaic(nn.Module):
    def __init__(s, kind, H=128, K=4):
        super().__init__(); s.kind = kind; s.enc, s.rep, s.phys = CFG[kind]; s.H, s.K = H, (NB if CFG[kind][1] == "oracle" else K)
        din = 3 + 3 * len(TI) + (9 if s.enc in ("3dgs", "full") else 0)
        if s.enc == "rgb":
            din = 3
        s.gin = mlp(din, H, H); s.tip_tok = mlp(4 * len(TI), H, H)
        s.set = nn.TransformerEncoder(nn.TransformerEncoderLayer(H, 4, 2 * H, 0.0, batch_first=True, norm_first=True), 2)
        if s.enc in ("rgb", "full"):
            s.cnn = CNN(H)
        s.glob = nn.Linear(H * {"pos": 1, "3dgs": 1, "rgb": 3, "full": 2}[s.enc], H)
        if s.phys:
            s.phead = mlp(H, H, 5)
        if s.rep == "none":
            return
        if s.rep == "slots":
            s.assign = mlp(H, H, s.K)
        if s.rep == "4dgs":
            s.dyn = nn.GRU(4 + H, H, batch_first=True); s.deform = mlp(2 * H, H, 2, 3); return
        s.slot0 = mlp(2 * H + 2, H, H); pin = 4 + 2 + (3 + 16 if s.phys else 0)
        if s.phys:
            s.pemb = mlp(5, 32, 16)
        s.cell = nn.GRUCell(pin + H, H); s.inter = nn.MultiheadAttention(H, 4, batch_first=True); s.ln = nn.LayerNorm(H); s.out = nn.Linear(H, 3)

    # ---------------------------------------------------------------- encoder
    def encode(s, b):
        g0 = (b["gf"][:, 0] - F.pad(b["o"], (0, 1))) * S                                  # (B,144,3)
        B = g0.shape[0]; tip = torch.cat([(b["tf"] - b["o"]) * S, (b["tc"] - b["o"]) * S], -1).flatten(1)
        if s.enc == "rgb":
            x = g0
        else:
            x = torch.cat([g0, ((b["gf"] - b["gf"][:, :1]) * S * 4).permute(0, 2, 1, 3).flatten(2)], -1)
            if s.enc in ("3dgs", "full"):
                x = torch.cat([x, b["attr"]], -1)
        tok = torch.cat([s.gin(x), s.tip_tok(tip)[:, None]], 1); f = s.set(tok); fg, ft = f[:, :-1], f[:, -1]
        parts = [fg.mean(1)]
        if s.enc == "rgb":
            parts += [ft, s.cnn(b["img"] * 2 - 1, (b["tf"] - b["o"]) * S)]
        elif s.enc == "full":
            parts += [s.cnn(b["img"] * 2 - 1, (b["tf"] - b["o"]) * S)]
        return fg, s.glob(torch.cat(parts, -1)), g0

    # ---------------------------------------------------------------- forward
    def forward(s, b, steer=None, phy_override=None):
        fg, gl, g0 = s.encode(b)
        if steer is not None:
            gl = gl + steer
        out = {"glob": gl}
        if s.phys:
            out["phy"] = s.phead(gl)
            if s.rep == "none":
                return out
        B = g0.shape[0]; tc = (b["tc"] - b["o"]) * S; vel = torch.diff(tc, dim=1, prepend=tc[:, :1]) * 5
        if s.rep == "4dgs":
            h, _ = s.dyn(torch.cat([tc, vel, gl[:, None].expand(-1, tc.shape[1], -1)], -1))
            d = s.deform(torch.cat([h[:, :, None].expand(-1, -1, NGT, -1), fg[:, None].expand(-1, h.shape[1], -1, -1)], -1))
            out["g"] = g0[:, None, :, :2] + d; return out
        A = F.one_hot(b["bid"], NB).float() if s.rep == "oracle" else torch.softmax(s.assign(fg), -1)       # (B,144,K)
        out["A"] = A; w = A / (A.sum(1, keepdim=True) + 1e-6)
        piv = torch.einsum("bgk,bgc->bkc", w, g0[..., :2]); sf = torch.einsum("bgk,bgh->bkh", w, fg)
        h = s.slot0(torch.cat([sf, gl[:, None].expand(-1, s.K, -1), piv], -1))
        if s.phys:
            ph = out["phy"] if phy_override is None else phy_override
            e = s.pemb(ph)[:, None].expand(-1, s.K, -1)
            gs = (b["gs"][..., :2] - b["o"][:, None]) * S                                  # sim Gaussian xy (B,T,144,2)
            sim_pose = slot_se2(w, g0[..., :2], gs, piv)                                 # (B,T,K,3)
        poses = []
        for t in range(tc.shape[1]):
            u = [tc[:, t, None] - piv, vel[:, t, None].expand(-1, s.K, -1), piv]
            if s.phys:
                u += [sim_pose[:, t], e]
            h = s.cell(torch.cat(u + [h], -1).flatten(0, 1), h.flatten(0, 1)).view(B, s.K, -1)
            h = s.ln(h + s.inter(h, h, h)[0]); p = s.out(h)
            poses.append(p + sim_pose[:, t] if s.phys else p)
        P = torch.stack(poses, 1)                                                          # (B,T,K,3) dx dy dtheta per slot
        c, si = torch.cos(P[..., 2]), torch.sin(P[..., 2]); r = g0[:, None, :, None, :2] - piv[:, None, None]       # (B,1,144,K,2)
        xk = torch.stack([c[:, :, None] * r[..., 0] - si[:, :, None] * r[..., 1], si[:, :, None] * r[..., 0] + c[:, :, None] * r[..., 1]], -1) + (piv[:, None] + P[..., :2])[:, :, None]
        out["g"] = (A[:, None, :, :, None] * xk).sum(3); out["pose"] = P; return out


def slot_se2(w, g0, gs, piv):
    """Weighted 2D Procrustes of each slot's Gaussians from t0 to the simulated positions. -> (B,T,K,3)."""
    ct = torch.einsum("bgk,btgc->btkc", w, gs); r0 = g0[:, :, None] - piv[:, None]            # (B,144,K,2)
    rt = gs[:, :, :, None] - ct[:, :, None]                                                       # (B,T,144,K,2)
    cr = (w[:, None] * (r0[:, None, ..., 0] * rt[..., 1] - r0[:, None, ..., 1] * rt[..., 0])).sum(2)
    dt = (w[:, None] * (r0[:, None, ..., 0] * rt[..., 0] + r0[:, None, ..., 1] * rt[..., 1])).sum(2)
    return torch.cat([ct - piv[:, None], torch.atan2(cr, dt + 1e-6)[..., None]], -1)       # eps: atan2 has no gradient at (0, 0)


def loss_fn(m, b, out):
    L = 0.0
    if "g" in out:
        L = ((out["g"] - (b["gc"][..., :2] - b["o"][:, None]) * S) ** 2).mean() * 100
    if "phy" in out:
        L = L + (0.1 if "g" in out else 1.0) * ((out["phy"] - b["phy"]) ** 2).mean()
    return L


def nparams(m):
    return sum(p.numel() for p in m.parameters())


def make(kind):
    if kind != "E8":
        return Mosaic(kind)
    target = nparams(Mosaic("E7")); best = None
    for H in range(120, 200, 4):                                                           # parameter-matched control
        n = nparams(Mosaic("E8", H=H))
        if best is None or abs(n - target) < abs(best[1] - target):
            best = (H, n)
    return Mosaic("E8", H=best[0])


def predict(m, data, idx_all, bs=250, **kw):
    """-> dict of numpy arrays (Gaussian xy in world metres, in the batch's Gaussian order with bid, A, phy, glob)."""
    m.eval(); R = {}
    with torch.no_grad():
        for i in range(0, len(idx_all), bs):
            idx = idx_all[i:i + bs]; b = data.batch(idx, img=m.enc in ("rgb", "full"), perm=False); out = m(b, **{k: (v[i:i + bs] if torch.is_tensor(v) else v) for k, v in kw.items()})
            if "g" in out:
                out["g"] = out["g"] / S + b["o"][:, None]
            for k, v in out.items():
                R.setdefault(k, []).append(v.cpu())
    return {k: torch.cat(v).numpy() for k, v in R.items()}


if __name__ == "__main__":
    kind, seed, gpu = sys.argv[1], int(sys.argv[2]), sys.argv[3]; dev = f"cuda:{gpu}"; torch.manual_seed(seed); np.random.seed(seed)
    EP = int(os.environ.get("EP", 40)); fold = os.environ.get("FOLD")                        # FOLD=0/1: E6net cross-fitting on train
    sim = (lambda s: f"data/{s}_sim_amort.npz") if CFG[kind][2] and kind != "E6net" else (lambda s: None)
    tr = Data("data/train.npz", dev, sim("train")); va = Data("data/val.npz", dev, sim("val"))
    idx_tr = torch.arange(tr.n, device=dev)
    if fold is not None:
        idx_tr = idx_tr[idx_tr % 2 != int(fold)]
    m = make(kind).to(dev); print(kind, "params", nparams(m), flush=True)
    opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-4); BS = 128
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=EP * (len(idx_tr) // BS + 1)); best = (1e9, None)
    for ep in range(EP):
        m.train(); perm = idx_tr[torch.randperm(len(idx_tr), device=dev)]
        for i in range(0, len(perm), BS):
            b = tr.batch(perm[i:i + BS], img=m.enc in ("rgb", "full")); L = loss_fn(m, b, m(b))
            opt.zero_grad(); L.backward(); gn = nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            if torch.isfinite(L) and torch.isfinite(gn):                                     # skip a non-finite update instead of poisoning the weights
                opt.step()
            else:
                nskip = globals().get("nskip", 0) + 1; globals()["nskip"] = nskip
            sched.step()
        m.eval(); vl = []
        with torch.no_grad():
            for i in range(0, va.n, 250):
                b = va.batch(torch.arange(i, min(va.n, i + 250), device=dev), img=m.enc in ("rgb", "full")); vl.append(loss_fn(m, b, m(b)).item())
        vl = float(np.mean(vl))
        if vl < best[0]:
            best = (vl, {k: v.clone() for k, v in m.state_dict().items()})
        if ep % 5 == 0 or ep == EP - 1:
            print(kind, seed, ep, f"train {L.item():.4f} val {vl:.4f} skipped {globals().get('nskip', 0)}", flush=True)
    os.makedirs("runs", exist_ok=True); tag = f"{kind}_s{seed}" + (f"_f{fold}" if fold is not None else "")
    torch.save(best[1], f"runs/{tag}.pt"); print("saved", tag, "best val", best[0])
