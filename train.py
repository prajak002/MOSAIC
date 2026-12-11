"""Learned models of the MOSAIC slice-1 matrix (see GATES.md).  python train.py MODEL SEED GPU
MODEL in: M0 N1 N2 N3 N4 H1.  Writes runs/MODEL_sSEED.pt and runs/MODEL_sSEED.json (metrics on every test split)."""
import sys, json, os, numpy as np, torch, torch.nn as nn
from analytic import fit_and_predict

S, SD = 10.0, 50.0                      # position scale for inputs (dm), displacement scale for targets (1 unit = 2 cm)
SPLITS = ("val", "test_id", "test_lo", "test_hi")
GX = np.stack(np.meshgrid(np.linspace(-1, 1, 8), np.linspace(-1, 1, 8)), -1).reshape(-1, 2).astype(np.float32)  # 64 Gaussians


def anal_cached(name, D):
    f = f"data/{name}_p1.npz"
    if not os.path.exists(f):
        pose, a = fit_and_predict(D); np.savez_compressed(f, box_c=pose, a=a)
    return np.load(f)["box_c"]


def features(D, anal, box_f=None, ee_f=None):
    box_f = D["box_f"] if box_f is None else box_f; ee_f = D["ee_f"] if ee_f is None else ee_f
    o = box_f[:, :1, :2]; par = D["par"]
    fact = np.concatenate([(D["tip_f"] - o) * S, (ee_f - o) * S, (box_f[..., :2] - o) * SD, (box_f[..., 2:] - box_f[:, :1, 2:])], -1)
    stat = np.stack([par[:, 3] * S, par[:, 4] * S, par[:, 5] * S, np.cos(par[:, 2]), np.sin(par[:, 2]), np.ones(len(par))], -1)
    cf = (D["tip_c"] - o) * S
    an = np.concatenate([(anal[..., :2] - o) * SD, anal[..., 2:] - box_f[:, :1, 2:]], -1)
    loc = GX[None] * par[:, None, 3:5]                                                 # (N,64,2) metres, box frame
    return {k: torch.tensor(v, dtype=torch.float32) for k, v in dict(fact=fact, stat=stat, cf=cf, an=an, loc=loc, o=o[:, 0], yaw0=box_f[:, 0, 2]).items()}


def gauss_world(pose, loc):
    """pose (N,T,3) [x,y,yaw] world, loc (N,64,2) -> (N,T,64,2)."""
    c, s = torch.cos(pose[..., 2]), torch.sin(pose[..., 2])
    R = torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)          # (N,T,2,2)
    return pose[..., None, :2] + torch.einsum("ntij,ngj->ntgi", R, loc)


class Net(nn.Module):
    def __init__(s, kind, H=128, Z=32):
        super().__init__(); s.kind = kind
        if kind == "N4":
            s.pf, s.pc = nn.Linear(7 + 6, H), nn.Linear(2 + 6, H); s.pos = nn.Parameter(torch.randn(150, H) * 0.02)
            s.tr = nn.TransformerEncoder(nn.TransformerEncoderLayer(H, 4, 4 * H, 0.0, batch_first=True, norm_first=True), 4); s.head = nn.Linear(H, 3); return
        s.enc = nn.GRU(7 + 6, H, 2, batch_first=True); s.z = nn.Linear(H, Z)
        s.dec = nn.GRU(2 + 6 + Z + (3 if kind == "H1" else 0), H, 2, batch_first=True)
        s.head = {"N1": nn.Linear(H, 128), "N2": nn.Sequential(nn.Linear(H + 2, H), nn.SiLU(), nn.Linear(H, H), nn.SiLU(), nn.Linear(H, 2))}.get(kind, nn.Linear(H, 3))

    def encode(s, b):
        st = b["stat"][:, None].expand(-1, 75, -1); h, _ = s.enc(torch.cat([b["fact"], st], -1)); z = s.z(h[:, -1])
        return z * 0 if s.kind == "M0" else z

    def forward(s, b, z=None):
        """-> Gaussian world xy (N,75,64,2), pose or None."""
        st = b["stat"][:, None].expand(-1, 75, -1)
        if s.kind == "N4":
            x = torch.cat([s.pf(torch.cat([b["fact"], st], -1)), s.pc(torch.cat([b["cf"], st], -1))], 1) + s.pos
            out = s.head(s.tr(x)[:, 75:]); return s.pose_to_g(out, b)
        z = s.encode(b) if z is None else z
        inp = [b["cf"], st, z[:, None].expand(-1, 75, -1)] + ([b["an"]] if s.kind == "H1" else [])
        h, _ = s.dec(torch.cat(inp, -1))
        if s.kind == "N1":                                                          # unstructured: every Gaussian's displacement
            g0 = gauss_world(torch.cat([b["o"], b["yaw0"][:, None]], -1)[:, None], b["loc"])
            return g0 + s.head(h).view(*h.shape[:2], 64, 2) / SD, None
        if s.kind == "N2":                                                          # deformation field per Gaussian, no rigidity
            g0 = gauss_world(torch.cat([b["o"], b["yaw0"][:, None]], -1)[:, None], b["loc"])
            q = torch.cat([h[:, :, None].expand(-1, -1, 64, -1), (b["loc"] * S)[:, None].expand(-1, 75, -1, -1)], -1)
            return g0 + s.head(q) / SD, None
        out = s.head(h) + (b["an"] if s.kind == "H1" else 0)
        return s.pose_to_g(out, b)

    def pose_to_g(s, out, b):
        pose = torch.cat([b["o"][:, None] + out[..., :2] / SD, b["yaw0"][:, None, None] + out[..., 2:]], -1)
        return gauss_world(pose, b["loc"]), pose


def metrics(G, Gt):
    e = (G - Gt).norm(dim=-1) * 1000                                                 # mm
    Pf, Pt = G[:, -1], Gt[:, -1]; dp = (torch.cdist(Pf, Pf) - torch.cdist(Pt, Pt)).abs().mean((1, 2)) * 1000
    return dict(gauss_mm=e.mean().item(), final_mm=e[:, -1].mean().item(), rigid_mm=dp.mean().item(), per_scene=e.mean((1, 2)).cpu().numpy())


def load(name):
    D = dict(np.load(f"data/{name}.npz")); return D, features(D, anal_cached(name, D))


def truth(D, b, key="box_c"):
    return gauss_world(torch.tensor(D[key]), b["loc"])


def batched(model, b, dev, bs=1000, z=None):
    outs = []
    for i in range(0, len(b["o"]), bs):
        bb = {k: v[i:i + bs].to(dev) for k, v in b.items()}
        with torch.no_grad():
            outs.append(model(bb, None if z is None else z[i:i + bs].to(dev))[0].cpu())
    return torch.cat(outs)


if __name__ == "__main__":
    kind, seed, gpu = sys.argv[1], int(sys.argv[2]), sys.argv[3]; dev = f"cuda:{gpu}"; torch.manual_seed(seed); np.random.seed(seed)
    os.makedirs("runs", exist_ok=True)
    Dt, bt = load("train"); Gt = truth(Dt, bt)
    data = {n: load(n) for n in SPLITS}
    model = Net(kind).to(dev); opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-4)
    EP = int(os.environ.get("EP", 80)); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=EP * (len(Gt) // 256 + 1))
    bt_dev = {k: v.to(dev) for k, v in bt.items()}; Gt = Gt.to(dev); best = (1e9, None)
    for ep in range(EP):
        model.train(); perm = torch.randperm(len(Gt), device=dev)
        for i in range(0, len(Gt), 256):
            idx = perm[i:i + 256]; G, _ = model({k: v[idx] for k, v in bt_dev.items()})
            loss = (((G - Gt[idx]) * SD) ** 2).mean(); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        model.eval(); Dv, bv = data["val"]; vm = metrics(batched(model, bv, dev), truth(Dv, bv))["gauss_mm"]
        if vm < best[0]:
            best = (vm, {k: v.clone() for k, v in model.state_dict().items()})
        if ep % 10 == 0 or ep == EP - 1:
            print(kind, seed, ep, f"loss {loss.item():.4f} val {vm:.3f} mm", flush=True)
    model.load_state_dict(best[1]); torch.save(best[1], f"runs/{kind}_s{seed}.pt")
    res = {}
    for n in SPLITS:
        D, b = data[n]; m = metrics(batched(model, b, dev), truth(D, b)); m.pop("per_scene"); res[n] = m
    json.dump(res, open(f"runs/{kind}_s{seed}.json", "w"), indent=1); print(kind, seed, res)
