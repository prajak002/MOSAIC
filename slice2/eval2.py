"""Score every slice-2 model on every test split.  python eval2.py GPU   -> results/eval_{model}.npz (per-scene) + results/summary.json
Groups: physical prediction (trajectory error per body, collision consistency), 3D (Gaussian position error, Chamfer),
structure (ARI of learned slots), sys-ID (|log| parameter error), visual (PSNR, SSIM, LPIPS: reported, not physics evidence)."""
import os, sys, glob, json, numpy as np, torch, torch.nn.functional as F
from sklearn.metrics import adjusted_rand_score
from model2 import Data, make, predict, CFG, TI, S, phy_norm, phy_denorm, NGT
from gs2 import local_gaussians, world, render, NB, NG, QL, qmul
import lpips

dev = f"cuda:{sys.argv[1]}"; SPLITS = ("test_id", "test_mu_lo", "test_heavy", "test_g"); os.makedirs("results", exist_ok=True)
LP = lpips.LPIPS(net="alex", verbose=False).to(dev)
BID = np.repeat(np.arange(NB), NG)


def ssim(a, b):  # a, b (M,3,H,W) in [0,1]
    k = torch.exp(-(torch.arange(11, device=a.device) - 5.0) ** 2 / (2 * 1.5 ** 2)); k = (k / k.sum()); k = (k[:, None] * k[None])[None, None].repeat(3, 1, 1, 1)
    f = lambda x: F.conv2d(x, k, groups=3); mu1, mu2 = f(a), f(b); s11, s22, s12 = f(a * a) - mu1 ** 2, f(b * b) - mu2 ** 2, f(a * b) - mu1 * mu2
    c1, c2 = 0.01 ** 2, 0.03 ** 2; return (((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / ((mu1 ** 2 + mu2 ** 2 + c1) * (s11 + s22 + c2))).mean((1, 2, 3))


def truth(data):
    geo = data.geo; mu, half, zb = local_gaussians(geo); gc, qc = world(mu, zb, data.pc); return gc, qc, half, zb


def scores(data, g_xy, rot=None, thr=None):
    """g_xy (N,25,144,2) world metres in canonical order (bid = BID). rot (N,25,144) predicted yaw change per Gaussian or None."""
    gc, qc, half, zb = truth(data); G = torch.tensor(g_xy, device=dev); T = gc[..., :2]
    e = (G - T).norm(dim=-1)                                                                          # (N,25,144)
    out = dict(gauss_mm=e.mean((1, 2)) * 1000)
    ch = []
    for t in range(G.shape[1]):
        d = torch.cdist(G[:, t], T[:, t]); ch.append((d.min(1)[0].mean(1) + d.min(2)[0].mean(1)) / 2)
    out["chamfer_mm"] = torch.stack(ch, 1).mean(1) * 1000
    cen = lambda X: torch.stack([X[:, :, BID == k].mean(2) for k in range(NB)], 2)
    out["traj_mm"] = (cen(G) - cen(T)).norm(dim=-1).mean((1, 2)) * 1000
    A, B = G[:, :, BID < 2], G[:, :, BID == 2]; md = torch.stack([torch.cdist(A[:, t], B[:, t]).amin((1, 2)) for t in range(G.shape[1])], 1).amin(1)
    out["min_ab_mm"] = md * 1000; out["coll_ok"] = ((md < thr).float() == data.hit).float() if thr is not None else md * 0
    # visual: render predicted Gaussians (rotation from model if any) vs truth
    zt = gc[..., 2:]; Gm = torch.cat([G, zt], -1); N, Tn = G.shape[:2]
    if rot is None:
        q = world(*local_gaussians(data.geo)[::2], data.pc[:, :1].expand(-1, Tn, -1, -1))[1]
    else:
        R = torch.tensor(rot, device=dev); q0 = world(*local_gaussians(data.geo)[::2], data.pc[:, :1].expand(-1, Tn, -1, -1))[1]
        q = qmul(torch.stack([torch.cos(R / 2), 0 * R, 0 * R, torch.sin(R / 2)], -1), q0)
    ps, ss, ls = [], [], []
    for i in range(0, N, 50):
        sl = slice(i, i + 50); n = min(50, N - i); hh = half[sl, None].expand(-1, Tn, -1, -1).flatten(0, 1); tip = data.tc[sl].flatten(0, 1)
        with torch.no_grad():
            a = render(Gm[sl].flatten(0, 1), q[sl].flatten(0, 1), hh, tip).clamp(0, 1).permute(0, 3, 1, 2)
            b = render(gc[sl].flatten(0, 1), qc[sl].flatten(0, 1), hh, tip).clamp(0, 1).permute(0, 3, 1, 2)
            ps.append((-10 * torch.log10(((a - b) ** 2).mean((1, 2, 3)) + 1e-10)).view(n, Tn).mean(1)); ss.append(ssim(a, b).view(n, Tn).mean(1))
            ls.append(LP(a * 2 - 1, b * 2 - 1).view(n, Tn).mean(1))
    out.update(psnr=torch.cat(ps), ssim=torch.cat(ss), lpips=torch.cat(ls))
    return {k: v.cpu().numpy() for k, v in out.items()}


def rot_from(P):
    """Per-Gaussian yaw change implied by the slot poses: sum_k A_gk theta_k.  -> (N,25,144)."""
    return np.einsum("ngk,ntk->ntg", P["A"], P["pose"][..., 2])


def coll_thr():
    va = Data("data/val.npz", dev); gc = truth(va)[0][..., :2]
    A, B = gc[:, :, BID < 2], gc[:, :, BID == 2]; md = torch.stack([torch.cdist(A[:, t], B[:, t]).amin((1, 2)) for t in range(gc.shape[1])], 1).amin(1)
    best = max(np.linspace(0.0, 0.03, 61), key=lambda t: float(((md < t).float() == va.hit).float().mean())); return float(best)


if __name__ == "__main__":
    THR = coll_thr(); print("collision threshold (m)", THR); summary = {"coll_thr": THR}
    # learned models
    for f in sorted(glob.glob("runs/E[1-578]_s*.pt")):
        kind, seed = os.path.basename(f)[:-3].split("_s"); m = make(kind).to(dev); m.load_state_dict(torch.load(f, map_location=dev)); res = {}
        for sp in SPLITS:
            sim = f"data/{sp}_sim_amort.npz" if CFG[kind][2] else None; data = Data(f"data/{sp}.npz", dev, sim); idx = torch.arange(data.n, device=dev)
            P = predict(m, data, idx); r = scores(data, P["g"], None if "pose" not in P else rot_from(P), THR)
            if "A" in P and CFG[kind][1] == "slots":
                r["ari"] = np.array([adjusted_rand_score(BID, P["A"][i].argmax(-1)) for i in range(len(P["A"]))])
            if "phy" in P:
                r["phy_abs_log_err"] = np.abs(P["phy"] - phy_norm(data.raw["phy"])) * np.array([0.45, 0.66, 0.72, 0.66, 1.13])
            res[sp] = r
        np.savez(f"results/eval_{kind}_s{seed}.npz", **{f"{sp}/{k}": v for sp, r in res.items() for k, v in r.items()})
        summary[f"{kind}_s{seed}"] = {sp: {k: float(np.mean(v)) for k, v in r.items()} for sp, r in res.items()}; print(kind, seed, {sp: round(summary[f"{kind}_s{seed}"][sp]["gauss_mm"], 2) for sp in SPLITS}, flush=True)
    # E6: amortized / refined parameters -> MuJoCo re-simulation
    for tag in ("amort", "refined", "dfo11", "dfo44"):
        res = {}
        for sp in SPLITS:
            fsim = f"data/{sp}_sim_{tag}.npz"
            if not os.path.exists(fsim):
                continue
            Z = np.load(fsim); idx = Z["idx"]; data = Data(f"data/{sp}.npz", dev)
            sub = lambda x: x[torch.tensor(idx, device=dev)]
            for k in ("geo", "pf", "pc", "tf", "tc", "phy", "hit"):
                setattr(data, k, sub(getattr(data, k)))
            data.n = len(idx); mu, half, zb = local_gaussians(data.geo); g = world(mu, zb, torch.tensor(Z["pose_c"][:, TI], device=dev))[0][..., :2].cpu().numpy()
            rot = np.repeat((Z["pose_c"][:, TI][..., 2] - data.raw["pose_c"][idx][:, :1, :, 2]), NG, axis=2)
            r = scores(data, g, rot, THR); P = np.load(f"data/{sp}_amort.npz")["phy"][idx] if tag == "amort" else np.load(f"data/{sp}_{tag}.npz")["refined"]
            r["phy_abs_log_err"] = np.abs(np.log(P) - np.log(data.raw["phy"][idx][:, :5])); r["idx"] = idx; res[sp] = r
        if res:
            np.savez(f"results/eval_E6{tag}.npz", **{f"{sp}/{k}": v for sp, r in res.items() for k, v in r.items()})
            summary[f"E6{tag}"] = {sp: {k: float(np.mean(v)) for k, v in r.items() if k != "idx"} for sp, r in res.items()}; print("E6", tag, {sp: round(v["gauss_mm"], 2) for sp, v in summary[f"E6{tag}"].items()}, flush=True)
    json.dump(summary, open("results/summary.json", "w"), indent=1)
