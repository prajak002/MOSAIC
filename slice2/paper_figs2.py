"""Designed paper figures (run in /workspace/slice2 on the GPU box; MUJOCO_GL=egl).
  figs/fig_teaser.pdf   (a) observe one strike (MuJoCo)  (b) infer hidden physics  (c) predict an unseen strike  (d) intervene
  figs/fig_method.pdf   pipeline drawn from real renders and real model internals
  figs/fig_qual.pdf     one scene per test split: truth / 4DGS / no physics / MOSAIC, trails + zoom insets
Every image is a MuJoCo render or a gsplat render of ground truth or of a real model prediction; every number is computed here
from the same predictions or read from results/. Scene selection rules are printed and stated in the captions."""
import os, sys, math, json, io, numpy as np, torch, mujoco, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches as mp, patheffects as pe
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
from PIL import Image, ImageDraw
from gsplat import rasterization
import scene2, gs2
from scene2 import build, plan
from gen2 import GEO, PHY
from gs2 import local_gaussians, world, NG
from model2 import Data, make, predict, TI

dev = "cuda:0"; os.makedirs("figs", exist_ok=True)
# ------------------------------------------------------------------ visual system
INK, MUTED, GRID = "#1d2430", "#6b7280", "#e5e7eb"
TEAL, ORANGE, VIOLET, TRUTH = "#0f9d8a", "#e07b39", "#8b6fc9", "#111827"
LEARN_F, LEARN_E = "#fff1e6", "#ee9a5c"; SIM_F, SIM_E = "#e8f0fe", "#5b8def"; DATA_F, DATA_E = "#f3f4f6", "#b8bec8"
BODY = [tuple(c) for c in gs2.COL.tolist()]; BNAME = ("A1", "A2", "B")
from matplotlib import font_manager as fm
FAM = next((f for f in ("Linux Libertine O", "Libertinus Serif", "Linux Libertine") if any(f == x.name for x in fm.fontManager.ttflist)), "DejaVu Serif")
plt.rcParams.update({"font.family": "serif", "font.serif": [FAM, "DejaVu Serif"], "mathtext.fontset": "stix", "font.size": 7.5,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "savefig.dpi": 400})
print("font", FAM, flush=True)


def panel_label(ax, s, x=0.0, y=1.0, **kw):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=8.5, fontweight="bold", color=INK, va="bottom", ha="left", **kw)


def clean(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def badge(ax, x, y, s, col, fs=7, transform=None):
    ax.text(x, y, s, transform=transform or ax.transAxes, fontsize=fs, color="white", fontweight="bold", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.28,rounding_size=0.5", fc=col, ec="none"))


# ------------------------------------------------------------------ MuJoCo light-theme renders
LOOK = """<visual><global offwidth="1600" offheight="1600"/><quality shadowsize="4096" offsamples="8"/>
<headlight ambient=".42 .42 .44" diffuse=".45 .45 .46" specular=".05 .05 .05"/><map znear="0.005" haze=".15"/></visual>
<asset><texture type="skybox" builtin="gradient" rgb1="1 1 1" rgb2=".93 .94 .96" width="512" height="512"/>
<texture name="grid" type="2d" builtin="checker" rgb1=".96 .965 .975" rgb2=".925 .93 .945" width="512" height="512" mark="edge" markrgb=".84 .86 .89"/>
<material name="grid" texture="grid" texrepeat="16 16" reflectance=".05"/><material name="metal" rgba=".55 .58 .64 1" specular=".6" shininess=".6" reflectance=".05"/></asset>"""


def styled_xml():
    x = scene2.XML.replace('<mujoco model="strike2">', '<mujoco model="strike2">' + LOOK.replace("{", "{{").replace("}", "}}"))
    x = x.replace('<default><geom condim="3"/></default>', '<default><geom condim="3" material="metal"/></default>')
    x = x.replace('<geom name="table" type="plane"', '<geom name="table" type="plane" material="grid" rgba="1 1 1 1"')
    x = x.replace('<worldbody>', '<worldbody><light pos="0.3 -0.6 1.8" dir="0.2 0.5 -1" castshadow="true" diffuse=".55 .55 .55" specular=".2 .2 .2"/>')
    for nm, c in zip(BNAME, BODY):
        x = x.replace(f'<geom name="{nm}" type="box"', f'<geom name="{nm}" type="box" rgba="{c[0]} {c[1]} {c[2]} 1"')
    return x.replace('<geom name="tip" type="sphere"', '<geom name="tip" type="sphere" rgba=".9 .25 .2 1"')


def params(D, i, phy=None, act="act_f"):
    p = {k: float(v) for k, v in zip(GEO, D["geo"][i])}; p.update({k: float(v) for k, v in zip(PHY, D["phy"][i])})
    if phy is not None:
        p.update({k: float(v) for k, v in zip(PHY[:5], phy[:5])}); p["g"] = 9.81                  # the simulator inside MOSAIC assumes g = 9.81
    a = D[act][i]; p.update(th=float(a[0]), v=float(a[1]), off=float(a[2]), L=0.12); return p


def mj_frames(p, times, w=900, h=640, az=-112, el=-34, dist=1.05):
    """Render the strike defined by p at the given times (s); also return body-centre pixel tracks for every 10 ms."""
    Q = plan(p, *build(p))[0]
    f = dict(p); f.update(L1=scene2.L1, L2=scene2.L2, L3=scene2.L3, aqw=np.cos(p["ayaw"] / 2), aqz=np.sin(p["ayaw"] / 2), bqw=np.cos(p["byaw"] / 2), bqz=np.sin(p["byaw"] / 2))
    m = mujoco.MjModel.from_xml_string(styled_xml().format(**f)); d = mujoco.MjData(m); d.qpos[:3] = Q[0]; d.ctrl[:] = Q[0]; mujoco.mj_forward(m, d)
    look = np.array([(p["ax"] + p["bx"]) / 2 * 0.85, (p["ay"] + p["by"]) / 2 * 0.85, 0.04]); cam = mujoco.MjvCamera(); cam.lookat[:] = look
    cam.distance, cam.azimuth, cam.elevation = dist, az, el; R = mujoco.Renderer(m, h, w); out, track = {}, []
    fovy = m.vis.global_.fovy; want = sorted(times); dt = m.opt.timestep
    def proj(x):
        a_, e_ = math.radians(az), math.radians(el); fwd = np.array([math.cos(e_) * math.cos(a_), math.cos(e_) * math.sin(a_), math.sin(e_)])
        c = look - fwd * dist; r = np.cross(fwd, [0, 0, 1.0]); r /= np.linalg.norm(r); u = np.cross(r, fwd); v = np.asarray(x) - c
        fl = (h / 2) / math.tan(math.radians(fovy) / 2); z = v @ fwd; return (w / 2 + fl * (v @ r) / z, h / 2 - fl * (v @ u) / z)
    for step in range(int(3.0 / dt) + 1):
        t = step * dt
        if step % 5 == 0:
            track.append([proj(d.body(n).xpos) for n in BNAME])
        while want and t >= want[0] - 1e-9:
            R.update_scene(d, cam); out[want.pop(0)] = R.render().copy()
        d.ctrl[:] = Q[min(len(Q) - 1, step * 2 // 10)]; mujoco.mj_step(m, d)
    return [out[t] for t in sorted(times)], np.array(track), proj


# ------------------------------------------------------------------ gsplat renders on a light floor
def viewmat(eye, at):
    eye, at = torch.tensor(eye, dtype=torch.float32), torch.tensor(at, dtype=torch.float32); up = torch.tensor([0, 0, 1.0])
    f = (at - eye) / (at - eye).norm(); r = torch.cross(f, up, dim=0); r = r / r.norm(); u = torch.cross(r, f, dim=0)
    R = torch.stack([r, -u, f]); V = torch.eye(4); V[:3, :3] = R; V[:3, 3] = -R @ eye; return V


class Cam:
    def __init__(s, eye, at, w, h, fov=42):
        s.V = viewmat(eye, at); s.w, s.h = w, h; fl = 0.5 * w / math.tan(math.radians(fov) / 2)
        s.K = torch.tensor([[fl, 0, w / 2], [0, fl, h / 2], [0, 0, 1.0]])

    def px(s, P):                                                                                 # world (...,3) -> pixels (...,2)
        P = torch.as_tensor(np.asarray(P), dtype=torch.float32); X = P @ s.V[:3, :3].T + s.V[:3, 3]; uv = X @ s.K.T; return (uv[..., :2] / uv[..., 2:]).numpy()

    def floor(s, z=0.0, ext=3.0, step=0.05):
        im = Image.new("RGB", (s.w, s.h), (247, 248, 250)); dr = ImageDraw.Draw(im)
        for k in np.arange(-ext, ext + 1e-6, step):
            for a, b in (((k, -ext, z), (k, ext, z)), ((-ext, k, z), (ext, k, z))):
                pa, pb = s.px([a, b]); dr.line([tuple(pa), tuple(pb)], fill=(226, 229, 234), width=max(1, s.w // 400))
        return np.asarray(im).astype(np.float32) / 255


def gs_img(cam, means, quats, half, cols, op=None, extra=None):
    sc = (half.mean(-1, keepdim=True) * 0.30).repeat_interleave(NG, 0); scales = torch.cat([sc, sc, sc * 0.12], -1)
    op = torch.full((means.shape[0],), 0.99, device=dev) if op is None else op
    for em, es, ec, eo in (extra or []):
        means = torch.cat([means, em]); scales = torch.cat([scales, es]); cols = torch.cat([cols, ec]); op = torch.cat([op, eo])
        quats = torch.cat([quats, torch.tensor([1.0, 0, 0, 0], device=dev).expand(len(em), 4)])
    f32 = lambda x: x.float().contiguous(); means, quats, scales, op, cols = map(f32, (means, quats, scales, op, cols))
    img, a, _ = rasterization(means, quats, scales, op, cols, cam.V.to(dev)[None], cam.K.to(dev)[None], cam.w, cam.h, packed=False)
    fl = torch.tensor(cam.floor(), device=dev); return (img[0] + (1 - a[0]) * fl).clamp(0, 1).cpu().numpy()


def tip_extra(tip, r=0.02):
    k = torch.linspace(0, 2 * math.pi, 13, device=dev)[:-1]; ring = torch.stack([r * torch.cos(k), r * torch.sin(k), torch.zeros_like(k)], -1)
    pts = torch.tensor([*tip, 0.05], device=dev)[None] + torch.cat([ring, ring * 0.5]); n = len(pts)
    return (pts, torch.full((n, 3), 0.013, device=dev), torch.tensor([0.9, 0.25, 0.2], device=dev).expand(n, 3), torch.full((n,), 0.95, device=dev))


GCOL = gs2.COL.to(dev).repeat_interleave(NG, 0)
MODELS = {}


def model(k):
    if k not in MODELS:
        m = make(k).to(dev); m.load_state_dict(torch.load(f"runs/{k}_s0.pt", map_location=dev)); MODELS[k] = m
    return MODELS[k]


class Scene:
    """One test scene: truth Gaussians (75 frames) and model predictions (25 frames, xy) in the same Gaussian order."""

    def __init__(s, sp, i, ks=("E4", "E8", "E7")):
        s.sp, s.i = sp, i; s.D = dict(np.load(f"data/{sp}.npz")); d = Data(f"data/{sp}.npz", dev, f"data/{sp}_sim_amort.npz"); idx = torch.tensor([i], device=dev)
        s.mu, s.half, s.zb = local_gaussians(d.geo[idx]); s.half = s.half[0]
        s.Tm, s.Tq = (x[0] for x in world(s.mu, s.zb, torch.tensor(s.D["pose_c"][i][None], device=dev, dtype=torch.float32)))
        s.Fm, s.Fq = (x[0] for x in world(s.mu, s.zb, torch.tensor(s.D["pose_f"][i][None], device=dev, dtype=torch.float32)))
        s.P = {k: predict(model(k), d, idx) for k in ks}; s.g = {k: v["g"][0] for k, v in s.P.items()}
        T = s.Tm[TI].cpu().numpy()[..., :2]; s.err = {k: float(np.linalg.norm(g - T, axis=-1).mean() * 1000) for k, g in s.g.items()}
        s.ctr = s.Tm[0].mean(0).cpu().numpy()

    def pred_means(s, k, f):                                                                      # f indexes TI
        g = torch.tensor(s.g[k][f], device=dev, dtype=torch.float32); return torch.cat([g, s.Tm[TI[f], :, 2:]], -1)

    def render(s, cam, k=None, f=-1, ghost=False, factual=False):
        if factual:
            M, Q, tip = s.Fm[TI[f]], s.Fq[TI[f]], s.D["tip_f"][s.i][TI[f]]
        else:
            M, Q, tip = (s.Tm[TI[f]] if k is None else s.pred_means(k, f)), s.Tq[TI[f]], s.D["tip_c"][s.i][TI[f]]
        ex = [tip_extra(tip)]
        if ghost:
            gm = s.Tm[TI[f]]; ex.append((gm, torch.full((len(gm), 3), 0.006, device=dev) * torch.tensor([1, 1, 0.3], device=dev),
                                         torch.full((len(gm), 3), 0.12, device=dev), torch.full((len(gm),), 0.55, device=dev)))
        return gs_img(cam, M, Q, s.half, GCOL, extra=ex)

    def tracks(s, cam, k=None):                                                                   # per-body centroid pixel tracks over TI
        if k is None:
            X = s.Tm[TI].cpu().numpy()
        else:
            X = np.concatenate([s.g[k], s.Tm[TI].cpu().numpy()[..., 2:]], -1)
        return np.stack([cam.px(X[:, b * NG:(b + 1) * NG].mean(1)) for b in range(3)], 1)    # (T,3,2)

    def cam(s, w, h, fov=40, d=(0.05, -0.42, 0.62), shift=(0, 0)):
        """auto-fit: centre on everything that moves (truth and predictions), back off the camera if the scene is large"""
        X = [s.Tm[TI].cpu().numpy()[..., :2].reshape(-1, 2)] + [g.reshape(-1, 2) for g in s.g.values()]; X = np.concatenate(X)
        lo, hi = np.percentile(X, 1, 0), np.percentile(X, 99, 0); at = np.array([*(lo + hi) / 2, 0.03]); at[:2] += shift
        ext = float(max(hi - lo)); k = max(1.0, (ext + 0.10) / 0.42); return Cam(at + np.array(d) * k, at, w, h, fov)


def pick(sp, q=0.7, ks=("E8", "E7")):
    """Selection rule: among scenes where the strike reaches the free box, the scene at the q-quantile of the E8-minus-E7 error gap
    (seed-averaged eval results), i.e. a representative, not best-case, example."""
    D = np.load(f"data/{sp}.npz"); per = lambda k: np.mean([np.load(f"results/eval_{k}_s{s}.npz")[f"{sp}/gauss_mm"] for s in range(3)], 0)
    gap = per(ks[0]) - per(ks[1]); cand = np.where(D["hit_c"])[0]; return int(cand[np.argsort(gap[cand])[int(q * (len(cand) - 1))]])


def draw_tracks(ax, tr, styles, lw=1.1):
    xl, yl = ax.get_xlim(), ax.get_ylim()
    for b in range(3):
        ax.plot(tr[:, b, 0], tr[:, b, 1], **styles(b), lw=lw, solid_capstyle="round")
    ax.set_xlim(xl); ax.set_ylim(yl)


# ================================================================== FIG 1: teaser
def fig_teaser():
    sp = "test_heavy"; i = pick(sp); S = Scene(sp, i); D = S.D; print("teaser scene", sp, i, S.err, flush=True)
    est = np.load(f"data/{sp}_amort.npz")["phy"][i]; F = json.load(open("results/fisher_scene2.json"))
    ident = np.array(F["frac_identifiable_3s"]); crb = np.array(F["crb_median_by_duration"]["3.0"])
    fig = plt.figure(figsize=(7.0, 2.45)); TOP = 0.955
    L = lambda x, s_: fig.text(x, TOP, s_, fontsize=8.5, fontweight="bold", color=INK, va="top", ha="left")
    # (a) observe one strike: MuJoCo, with body trails and a filmstrip
    W_, H_ = 900, 760; pf = params(D, i); fr, tr, proj = mj_frames(pf, [0.0, 0.6, 1.4, 2.96], w=W_, h=H_, dist=0.78, el=-38)
    ax = fig.add_axes([0.004, 0.25, 0.205, 0.62]); ax.imshow(fr[-1]); clean(ax)
    for b in range(3):
        ax.plot(tr[:, b, 0], tr[:, b, 1], color=BODY[b], lw=1.3, path_effects=[pe.Stroke(linewidth=2.6, foreground="white"), pe.Normal()])
        ax.scatter(*tr[0, b], s=10, color="white", edgecolor=BODY[b], lw=0.9, zorder=5)
    pA, pB = tr[-1, 0], tr[-1, 2]
    for xy, s_, txy in ((pA, "articulated object\n(hinge, hidden damping)", (pA[0] + 40, 90)), (pB, "free box", (pB[0] - 10, H_ - 70))):
        ax.annotate(s_, xy, xytext=txy, fontsize=5.6, color=INK, ha="center", va="center", linespacing=0.9,
                    arrowprops=dict(arrowstyle="-", color=INK, lw=0.5, shrinkA=1, shrinkB=3))
    ax.text(W_ * 0.80, H_ * 0.80, "robot arm", fontsize=5.6, color=INK, ha="center")
    sx = fig.add_axes([0.004, 0.02, 0.205, 0.21]); strip = [f_[int(H_ * .12):int(H_ * .88), int(W_ * .05):int(W_ * .95)] for f_ in fr[:3]]
    sx.imshow(np.concatenate([np.pad(s_, ((0, 0), (0, 12), (0, 0)), constant_values=255) for s_ in strip], 1)); clean(sx)
    for k_, t_ in enumerate((0.0, 0.6, 1.4)):
        sx.text(k_ * (strip[0].shape[1] + 12) + 18, 30, f"t = {t_:.1f} s", fontsize=5.2, color=INK, va="top")
    L(0.006, "(a) Observe one strike")
    # (b) infer hidden physics
    from model2 import PHY_MEAN, PHY_STD
    ax = fig.add_axes([0.225, 0.04, 0.19, 0.80]); names = [r"friction $\mu$", r"mass $m_{A1}$", r"mass $m_{A2}$", r"mass $m_B$", r"damping $d_h$"]
    lo, hi = PHY_MEAN - 2 * PHY_STD, PHY_MEAN + 2 * PHY_STD; z = lambda v, j: (np.log(v) - lo[j]) / (hi[j] - lo[j])
    for j in range(5):
        y = 4 - j; ax.plot([0, 1], [y, y], color=GRID, lw=3.4, solid_capstyle="round", zorder=1)
        c0 = z(est[j], j); w_ = 2 * crb[j] / (hi[j] - lo[j]); ax.plot([c0 - w_, c0 + w_], [y, y], color=TEAL, alpha=0.35, lw=3.4, solid_capstyle="round", zorder=2)
        ax.scatter(z(D["phy"][i][j], j), y, s=28, facecolor="white", edgecolor=INK, lw=0.9, zorder=4); ax.scatter(c0, y, s=14, color=TEAL, zorder=5)
        ax.text(0.0, y + 0.30, names[j], fontsize=6.2, color=INK, ha="left", va="bottom")
        ok = ident[j] > 0.95; ax.text(1.0, y + 0.30, f"identifiable in {100 * ident[j]:.0f}% of scenes", fontsize=4.9, color=TEAL if ok else ORANGE, ha="right", va="bottom")
    ax.set_xlim(-0.03, 1.03); ax.set_ylim(-0.75, 4.75); clean(ax)
    ax.scatter([0.02], [-0.5], s=20, facecolor="white", edgecolor=INK, lw=0.9); ax.text(0.07, -0.5, "true", fontsize=5.5, va="center", color=MUTED)
    ax.scatter([0.30], [-0.5], s=11, color=TEAL); ax.text(0.35, -0.5, r"inferred $\hat\theta$", fontsize=5.5, va="center", color=MUTED)
    ax.plot([0.66, 0.74], [-0.5, -0.5], color=TEAL, alpha=0.35, lw=3.4, solid_capstyle="round"); ax.text(0.77, -0.5, r"$\pm2\,$CRB", fontsize=5.5, va="center", color=MUTED)
    L(0.225, "(b) Infer hidden physics")
    # (c) predict an unseen strike
    cam = S.cam(500, 600, fov=38); trT = S.tracks(cam); x0, wc = 0.432, 0.124
    for j, (k, nm, col) in enumerate(((None, "Ground truth", TRUTH), ("E8", "No physics", ORANGE), ("E7", "MOSAIC", TEAL))):
        ax = fig.add_axes([x0 + j * (wc + 0.004), 0.04, wc, 0.76]); ax.imshow(S.render(cam, k, ghost=k is not None), aspect="auto"); clean(ax)
        draw_tracks(ax, trT, lambda b: dict(color="black", ls=(0, (2, 1.5)), alpha=0.55), lw=0.8)
        if k is not None:
            draw_tracks(ax, S.tracks(cam, k), lambda b: dict(color=BODY[b]), lw=1.2); badge(ax, 0.5, 0.07, f"{S.err[k]:.1f} mm", col)
        ax.set_title(nm, fontsize=7.2, color=col, pad=2, fontweight="bold" if k == "E7" else "normal")
        for s_ in ax.spines.values():
            s_.set_visible(k == "E7"); s_.set_edgecolor(TEAL); s_.set_linewidth(1.2)
        if j == 0:
            ax.text(0.04, 0.97, "new action,\nheavier objects\nthan in training", transform=ax.transAxes, fontsize=5.2, color=MUTED, va="top", linespacing=0.95)
    L(0.432, "(c) Predict a strike it never saw")
    # (d) intervene
    ax = fig.add_axes([0.82, 0.12, 0.172, 0.72]); G = json.load(open("results/report2.json"))["gates"]
    vals = [("edit $\\mu$ in physics pathway", 100 * G["S6_intervention"]["mu_cut"], TEAL), ("edit $m_{A1}$ in physics pathway", 100 * G["S6_intervention"]["mA1_cut"], TEAL),
            ("steer latent along $\\mu$ probe", 100 * max(abs(v["rank1_cut"]) for v in G["S7_atlas"]["per_run"].values()), ORANGE),
            ("patch latent from new-$\\mu$ scene", 100 * max(abs(v["patch_cut"]) for v in G["S7_atlas"]["per_run"].values()), ORANGE)]
    for j, (nm, v, c) in enumerate(vals):
        y = 3 - j; ax.barh(y, max(v, 0.4), color=c, height=0.36); ax.text(max(v, 0.4) + 1.5, y, f"{v:.0f}%", fontsize=6.3, va="center", color=c, fontweight="bold")
        ax.text(0, y + 0.25, nm, fontsize=5.5, va="bottom", color=INK)
    ax.axvline(30, color=MUTED, ls=(0, (2, 2)), lw=0.6, ymax=0.93); ax.text(31, 3.62, "pre-registered\nthreshold", fontsize=4.8, color=MUTED, va="center", linespacing=0.9)
    ax.set_xlim(0, 60); ax.set_ylim(-0.45, 3.95); clean(ax)
    ax.text(0, -0.62, "error reduction vs. re-simulation", fontsize=5.4, color=MUTED, va="top")
    L(0.82, "(d) Intervene")
    fig.savefig("figs/fig_teaser.pdf"); fig.savefig("figs/fig_teaser.png", dpi=220); plt.close(fig); return i, S.err


# ================================================================== FIG 2: method (two bands + zoom box)
FW, FH = 7.0, 3.05


class Canvas:
    """Inch coordinates on a full-figure axes; images are placed as child axes."""

    def __init__(s):
        s.fig = plt.figure(figsize=(FW, FH)); s.ax = s.fig.add_axes([0, 0, 1, 1]); s.ax.set_xlim(0, FW); s.ax.set_ylim(0, FH); s.ax.axis("off")

    def img(s, im, x, y, w, h=None, border=None, lw=0.6):
        h = h or w * im.shape[0] / im.shape[1]; a = s.fig.add_axes([x / FW, y / FH, w / FW, h / FH]); a.imshow(im, aspect="auto"); clean(a)
        if border:
            for sp_ in a.spines.values():
                sp_.set_visible(True); sp_.set_edgecolor(border); sp_.set_linewidth(lw)
        return a

    def stack(s, ims, x, y, w, dx=0.07, dy=0.07, border="#9aa3af", dots=True):
        for j, im in enumerate(ims):
            s.img(im, x + j * dx, y + (len(ims) - 1 - j) * dy, w, border=border)
        if dots:
            s.t(x + len(ims) * dx + w * 0.5, y - 0.07, "$\\cdots$", 7, MUTED)

    def t(s, x, y, txt, fs=6.5, col=INK, ha="center", va="center", **kw):
        s.ax.text(x, y, txt, fontsize=fs, color=col, ha=ha, va=va, **kw)

    def box(s, x, y, w, h, fc, ec, r=0.06, ls="-", lw=0.8, z=1):
        s.ax.add_patch(mp.FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))

    def trap(s, x, y, w, h, shrink, fc, ec, left_big=True, z=2):
        a, b = (h, h * shrink) if left_big else (h * shrink, h); cy = y + h / 2
        s.ax.add_patch(mp.Polygon([(x, cy - a / 2), (x + w, cy - b / 2), (x + w, cy + b / 2), (x, cy + a / 2)], closed=True, fc=fc, ec=ec, lw=0.8, zorder=z))

    def cube(s, x, y, w, h, d, fc, ec="#7a4a24", z=3):
        k = 0.6; s.ax.add_patch(mp.Rectangle((x, y), w, h, fc=fc, ec=ec, lw=0.6, zorder=z))
        s.ax.add_patch(mp.Polygon([(x, y + h), (x + d, y + h + d * k), (x + w + d, y + h + d * k), (x + w, y + h)], fc=fc, ec=ec, lw=0.6, zorder=z, alpha=0.8))
        s.ax.add_patch(mp.Polygon([(x + w, y), (x + w + d, y + d * k), (x + w + d, y + h + d * k), (x + w, y + h)], fc=fc, ec=ec, lw=0.6, zorder=z, alpha=0.65))

    def arrow(s, p0, p1, col=INK, lw=0.8, ls="-", rad=0.0, hw=0.16):
        s.ax.annotate("", p1, p0, arrowprops=dict(arrowstyle=f"-|>,head_length={hw * 2.2},head_width={hw}", color=col, lw=lw, ls=ls,
                                                  connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0), zorder=6)

    def flame(s, x, y, r=0.06):
        th = np.linspace(0, 2 * np.pi, 80); px = x + r * 0.75 * np.sin(th); py = y - r * np.cos(th)
        py = np.where(np.cos(th) < 0, y + (py - y) * 1.9, py); px = np.where(np.cos(th) < 0, x + (px - x) * (0.55 + 0.45 * np.abs(np.cos(th))), px)
        s.ax.add_patch(mp.Polygon(np.c_[px, py], fc="#f97316", ec="none", zorder=8))
        s.ax.add_patch(mp.Polygon(np.c_[x + (px - x) * 0.5, y - r * 0.5 + (py - y) * 0.5], fc="#fde047", ec="none", zorder=9))

    def snow(s, x, y, fs=8):
        s.ax.text(x, y, "❄", fontsize=fs, color=SIM_E, ha="center", va="center", family="DejaVu Sans", zorder=8)

    def unet(s, x, y, w, h, bars=("t", "s", "t")):
        """dynamics block: grey trapezoid pair carrying module bars (cyan: recurrent cell, white: slot attention)"""
        s.trap(x, y, w * 0.42, h, 0.55, "#d9dce1", "#b6bcc5"); s.trap(x + w * 0.58, y, w * 0.42, h, 0.55, "#d9dce1", "#b6bcc5", left_big=False)
        s.ax.add_patch(mp.Rectangle((x + w * 0.42, y + h * 0.29), w * 0.16, h * 0.42, fc="#d9dce1", ec="#b6bcc5", lw=0.8, zorder=2))
        for j, kind in enumerate(bars * 2):
            xx = x + w * (0.07 + j * 0.155); hh = h * (0.62 if j in (0, 5) else 0.40)
            s.box(xx, y + h / 2 - hh / 2, w * 0.05, hh, "#e0f7fa" if kind == "t" else "white", "#14a3b8" if kind == "t" else "#9aa3af", r=0.02, z=3)


def fig_method():
    sp = "test_heavy"; i = pick(sp); S = Scene(sp, i, ks=("E7",)); D = S.D; est = np.load(f"data/{sp}_amort.npz")["phy"][i]
    A = np.asarray(S.P["E7"]["A"][0]); A = A if A.shape[0] == NG * 3 else A.T; slot = A.argmax(-1); print("method scene", i, "slots", np.unique(slot), flush=True)
    C = Canvas(); ax = C.ax
    # ---------------- band titles, divider, legend
    ax.plot([0.05, 5.22], [1.62, 1.62], color="#c7ccd4", lw=0.7, ls=(0, (5, 4)))
    C.t(0.06, 2.93, "Infer", 9.5, INK, ha="left", fontweight="bold"); C.t(0.06, 1.50, "Predict", 9.5, INK, ha="left", fontweight="bold")
    C.box(0.75, 2.86, 0.11, 0.09, "#e0f7fa", "#14a3b8", r=0.015); C.t(0.90, 2.905, "recurrent cell", 5.8, INK, ha="left")
    C.box(1.62, 2.86, 0.11, 0.09, "white", "#9aa3af", r=0.015); C.t(1.77, 2.905, "slot attention", 5.8, INK, ha="left")
    C.flame(2.62, 2.89, 0.04); C.t(2.70, 2.905, "learned", 5.8, INK, ha="left"); C.snow(3.20, 2.905, 7); C.t(3.28, 2.905, "fixed (not trained)", 5.8, INK, ha="left")
    # ---------------- INFER band
    camF = S.cam(300, 300, fov=46, d=(0.0, -0.36, 0.60))
    C.t(0.55, 2.66, "Factual strike", 6.5, INK); C.t(0.55, 2.57, "Gaussian tracks $\\{x_i(t)\\}$", 5.6, MUTED)
    C.stack([S.render(camF, f=f, factual=True) for f in (0, 12, 24)], 0.12, 1.80, 0.55, dx=0.09, dy=0.075)
    C.arrow((1.05, 2.15), (1.25, 2.15))
    C.trap(1.27, 1.88, 0.30, 0.58, 0.55, "#dbe7fb", SIM_E); C.t(1.42, 2.17, "$\\mathcal{E}$", 11); C.flame(1.42, 2.55, 0.04)
    C.t(1.42, 1.82, "set transformer\nover Gaussians", 5.4, MUTED, va="top")
    C.arrow((1.59, 2.30), (1.88, 2.36)); C.arrow((1.59, 2.02), (3.18, 2.02))
    SC = torch.tensor([[0.85, 0.33, 0.1], [0.12, 0.47, 0.71], [0.4, 0.4, 0.4], [0.58, 0.4, 0.74]], device=dev)
    camB = S.cam(300, 300, fov=30, d=(0.0, -0.30, 0.50)); C.img(gs_img(camB, S.Fm[TI[0]], S.Fq[TI[0]], S.half, SC[torch.tensor(slot, device=dev) % len(SC)]), 1.90, 2.08, 0.55, border=LEARN_E)
    C.t(2.17, 2.74, "Soft binding $A_{ik}$", 6.5, INK); C.t(2.47, 2.30, "colour =\nargmax slot", 5.2, MUTED, ha="left")
    C.flame(2.52, 2.63, 0.04)
    C.cube(3.22, 1.90, 0.34, 0.28, 0.10, "#f4a26b"); C.flame(3.39, 2.33, 0.04)
    C.t(4.26, 1.92, "$\\hat\\theta=(\\mu, m_{A1}, m_{A2}, m_B, d_h)$", 5.8, INK)
    from model2 import PHY_MEAN, PHY_STD
    zz = (np.log(est[:5]) - PHY_MEAN) / PHY_STD; tt = (np.log(D["phy"][i][:5]) - PHY_MEAN) / PHY_STD
    for j in range(5):
        yy = 2.50 - j * 0.09; C.t(3.86, yy, [r"$\mu$", r"$m_{A1}$", r"$m_{A2}$", r"$m_B$", r"$d_h$"][j], 5.0, MUTED, ha="right")
        ax.plot([3.90, 4.62], [yy, yy], color=GRID, lw=2.4, solid_capstyle="round", zorder=2)
        ax.scatter(4.26 + 0.14 * np.clip(tt[j], -2.4, 2.4), yy, s=9, facecolor="white", edgecolor=INK, lw=0.6, zorder=4)
        ax.scatter(4.26 + 0.14 * np.clip(zz[j], -2.4, 2.4), yy, s=6, color=TEAL, zorder=5)
    C.t(4.26, 2.64, "estimate $\\bullet$  true $\\circ$", 5.0, MUTED)
    # ---------------- PREDICT band
    pc = params(D, i, phy=est, act="act_c"); fr, _, _ = mj_frames(pc, [0.0, 1.0, 2.0, 2.96], w=380, h=300, dist=0.95)
    C.t(0.50, 1.32, "New action $a'$", 6.5, INK); C.img(fr[0], 0.17, 0.62, 0.66, border="#9aa3af"); C.t(0.50, 0.55, "unseen strike", 5.4, MUTED, va="top")
    C.arrow((3.36, 1.88), (1.55, 1.14), col=TEAL, rad=0.06); C.t(2.62, 1.44, "$\\hat\\theta$ (amortized)", 5.6, TEAL)
    C.arrow((0.85, 0.88), (1.20, 0.88))
    C.box(1.22, 0.62, 0.62, 0.52, SIM_F, SIM_E, r=0.05); C.t(1.53, 0.93, "MuJoCo", 7, INK, fontweight="bold"); C.t(1.53, 0.78, "$g=9.81$ assumed", 5.2, MUTED); C.snow(1.76, 1.04, 7)
    C.arrow((1.86, 0.88), (2.02, 0.88)); C.t(2.42, 1.32, "Simulated rollout", 6.5, INK)
    C.stack(fr[1:], 2.04, 0.55, 0.50, dx=0.10, dy=0.09, border=SIM_E)
    C.t(2.45, 0.42, "per-slot Procrustes $\\rightarrow\\pi^{sim}_k(t)$", 5.4, MUTED, va="top")
    C.arrow((2.92, 0.88), (3.10, 0.88))
    C.unet(3.12, 0.53, 1.02, 0.70); C.flame(3.63, 1.31, 0.04); C.t(3.63, 1.43, "Slot dynamics", 6.5, INK)
    ax.add_patch(mp.FancyArrowPatch((3.95, 0.50), (3.30, 0.50), connectionstyle="arc3,rad=-0.5", arrowstyle="-|>,head_length=0.12,head_width=0.07", color=MUTED, lw=0.6, ls=(0, (2, 1.5)), zorder=6))
    C.t(3.63, 0.30, "for $t=1\\ldots T$", 5.4, MUTED)
    C.arrow((4.16, 0.88), (4.36, 0.88))
    C.trap(4.38, 0.60, 0.30, 0.56, 0.55, "#dbe7fb", SIM_E, left_big=False); C.t(4.53, 0.88, "$\\mathcal{R}$", 11); C.t(4.53, 0.53, "gsplat", 5.4, MUTED, va="top"); C.snow(4.53, 1.24, 6)
    C.arrow((4.70, 0.88), (4.97, 0.88))
    camP = S.cam(360, 360, fov=40); a = C.img(S.render(camP, "E7", ghost=True), 4.99, 0.36, 0.90, border=TEAL, lw=1.0)
    draw_tracks(a, S.tracks(camP), lambda b: dict(color="black", ls=(0, (2, 1.5)), alpha=0.5), lw=0.7)
    draw_tracks(a, S.tracks(camP, "E7"), lambda b: dict(color=BODY[b]), lw=1.0); badge(a, 0.5, 0.08, f"{S.err['E7']:.1f} mm", TEAL, fs=6)
    C.t(5.44, 1.45, "Predicted world", 6.5, INK); C.t(5.44, 1.36, "colour: prediction, grey: truth", 5.2, MUTED)
    RED = "#dc2626"; ax.plot([5.44, 5.44, 4.36], [0.36, 0.09, 0.09], color=RED, lw=0.8, ls=(0, (3, 2)), zorder=7)
    C.arrow((4.36, 0.09), (4.0, 0.09), col=RED, lw=0.8, ls=(0, (3, 2)), hw=0.08)
    C.t(5.52, 0.16, "Loss: Gaussian error $+\\,0.1\\,\\|\\hat\\theta-\\theta\\|^2$", 5.6, RED, ha="left")
    C.t(5.52, 0.06, "backpropagated to all learned modules", 5.0, RED, ha="left")
    # ---------------- zoom box: one slot-dynamics step
    C.box(5.30, 1.68, 1.66, 1.32, "white", "#6b7280", r=0.08, ls=(0, (3, 2)), lw=0.7); C.t(6.13, 2.90, "One step of slot $k$", 6.5, INK, fontweight="bold")
    ins = [("tip $\\tau(t)-p_k$, velocity", INK), ("pivot $p_k$", INK), ("sim. pose $\\pi^{sim}_k(t)$", SIM_E), ("$\\hat\\theta$ embedding", "#c2410c"), ("state $h_k(t-1)$", MUTED)]
    for j, (nm, cc) in enumerate(ins):
        yy = 2.76 - j * 0.125; C.t(5.38, yy, nm, 5.2, cc, ha="left"); C.arrow((6.12, yy), (6.30, 2.52), col="#b0b6bf", lw=0.45, hw=0.05)
    C.t(6.36, 2.52, "$\\oplus$", 9)
    C.box(5.98, 2.08, 0.36, 0.22, "#e0f7fa", "#14a3b8", r=0.03, z=3); C.t(6.16, 2.19, "GRU cell", 5.6)
    C.box(6.44, 2.08, 0.44, 0.22, "white", "#9aa3af", r=0.03, z=3); C.t(6.66, 2.19, "slot attn.", 5.6)
    C.arrow((6.33, 2.44), (6.20, 2.31), lw=0.6, hw=0.06); C.arrow((6.34, 2.19), (6.44, 2.19), lw=0.6, hw=0.06)
    C.arrow((6.66, 2.08), (6.40, 1.97), lw=0.6, hw=0.06)
    C.t(6.13, 1.90, "$\\pi_k(t)=\\pi^{sim}_k(t)+\\Delta\\pi_k(t)$", 6.0, INK)
    C.t(6.13, 1.80, "Gaussians move rigidly with their slot", 5.0, MUTED, va="top")
    C.fig.savefig("figs/fig_method.pdf"); C.fig.savefig("figs/fig_method.png", dpi=220); plt.close(C.fig)


# ================================================================== FIG: interventions (decodable is not used)
def fig_interv(q=0.7):
    sys.argv = [sys.argv[0], "0"]; import atlas2
    from model2 import phy_norm, PHY_MEAN, PHY_STD
    Dt = np.load("data/test_id.npz"); Si = np.load("data/test_id_sim_amort.npz"); Am = np.load("data/test_id_amort.npz")["phy"]
    shift = np.linalg.norm(Dt["pose_c_mu"][:, -1, :, :2] - Dt["pose_c"][:, -1, :, :2], axis=-1).max(-1); cand = np.where(Dt["hit_c"])[0]
    i = int(cand[np.argsort(shift[cand])[int(q * (len(cand) - 1))]]); print("interv scene", i, "mu", Dt["phy"][i][0], "->", Dt["new_mu"][i], flush=True)
    m = model("E7"); tr = Data("data/train.npz", dev, "data/train_sim_amort.npz"); va = Data("data/val.npz", dev, "data/val_sim_amort.npz")
    te = Data("data/test_id.npz", dev, "data/test_id_sim_amort.npz"); ntr = min(8000, tr.n)
    Ztr = predict(m, tr, torch.arange(ntr, device=dev))["glob"]; Zva = predict(m, va, torch.arange(va.n, device=dev))["glob"]
    idx = torch.tensor([i], device=dev); Zte = predict(m, te, idx)["glob"]
    pmu, w, _ = atlas2.ridge(Ztr, np.log(tr.raw["phy"][:ntr, 0]), Zva, np.log(va.raw["phy"][:, 0]), Zte)
    steer = torch.tensor((np.log(Dt["new_mu"][[i]]) - pmu)[:, None] * w[None] / (w @ w), dtype=torch.float32, device=dev)
    ph = phy_norm(np.concatenate([Am[[i]], np.ones((1, 1))], 1)); ph[:, 0] = (np.log(Dt["new_mu"][[i]]) - PHY_MEAN[0]) / PHY_STD[0]
    te_new = Data("data/test_id.npz", dev); te_new.sim = torch.tensor(Si["pose_c_mu"][:, TI], device=dev)
    P = {"before": predict(m, te, idx)["g"][0], "steer": predict(m, te, idx, steer=steer)["g"][0],
         "path": predict(m, te_new, idx, phy_override=torch.tensor(ph, dtype=torch.float32, device=dev))["g"][0]}
    mu, half, zb = local_gaussians(te.geo[idx]); half = half[0]
    W_ = lambda pose: [x[0] for x in world(mu, zb, torch.tensor(pose[None], device=dev, dtype=torch.float32))]
    T_old, Q_old = W_(Dt["pose_c"][i]); T_new, Q_new = W_(Dt["pose_c_mu"][i]); tip = Dt["tip_c"][i]
    Tn = T_new[TI].cpu().numpy(); E = {k: float(np.linalg.norm(v - Tn[..., :2], axis=-1).mean() * 1000) for k, v in P.items()}; print("interv errors", E, flush=True)
    at = T_new[TI[-1]].mean(0).cpu().numpy() * 0.5 + T_old[0].mean(0).cpu().numpy() * 0.5; at[2] = 0.03; cam = Cam(at + np.array([0.05, -0.42, 0.62]), at, 420, 420, 40)

    def rend(M, Q, ghost=None):
        ex = [tip_extra(tip[TI[-1]])]
        if ghost is not None:
            ex.append((ghost, torch.full((len(ghost), 3), 0.006, device=dev) * torch.tensor([1, 1, 0.3], device=dev), torch.full((len(ghost), 3), 0.12, device=dev), torch.full((len(ghost),), 0.55, device=dev)))
        return gs_img(cam, M, Q, half, GCOL, extra=ex)
    tr_ = lambda X: np.stack([cam.px(X[:, b * NG:(b + 1) * NG].mean(1)) for b in range(3)], 1)
    full = lambda g: np.concatenate([g, Tn[..., 2:]], -1); trN = tr_(Tn); trO = tr_(T_old[TI].cpu().numpy())
    tt = lambda g: torch.tensor(np.concatenate([g, Tn[-1][..., 2:]], -1), device=dev, dtype=torch.float32)
    panels = [("Truth at $\\mu=%.2f$" % Dt["phy"][i][0], rend(T_old[TI[-1]], Q_old[TI[-1]]), trO, None, None),
              ("Truth after the edit, $\\mu'=%.2f$" % Dt["new_mu"][i], rend(T_new[TI[-1]], Q_new[TI[-1]]), trN, None, None),
              ("Steer the latent along the $\\mu$ probe", rend(tt(P["steer"][-1]), Q_new[TI[-1]], T_new[TI[-1]]), tr_(full(P["steer"])), E["steer"], False),
              ("Edit $\\hat\\mu$ in the physics pathway", rend(tt(P["path"][-1]), Q_new[TI[-1]], T_new[TI[-1]]), tr_(full(P["path"])), E["path"], True)]
    fig = plt.figure(figsize=(7.0, 2.2)); G = fig.add_gridspec(1, 4, wspace=0.05, left=0.005, right=0.995, top=0.80, bottom=0.02)
    for j, (nm, im, trk, err, ok) in enumerate(panels):
        a = fig.add_subplot(G[0, j]); a.imshow(im); clean(a)
        if ok is not None:
            for b in range(3):
                a.plot(trN[:, b, 0], trN[:, b, 1], color="black", ls=(0, (2, 1.5)), lw=0.7, alpha=0.5)
        for b in range(3):
            a.plot(trk[:, b, 0], trk[:, b, 1], color=BODY[b], lw=1.1)
        a.set_title(nm, fontsize=7, color=INK, pad=2)
        if ok is not None:
            col = TEAL if ok else "#dc2626"; badge(a, 0.80, 0.08, f"{err:.1f} mm", col, fs=6.3)
            a.text(0.09, 0.90, "✓" if ok else "✗", transform=a.transAxes, fontsize=17, color=col, family="DejaVu Sans", fontweight="bold", va="center", ha="center")
            for s_ in a.spines.values():
                s_.set_visible(True); s_.set_edgecolor(col); s_.set_linewidth(1.0)
    fig.text(0.25, 0.93, "What should happen (MuJoCo re-simulation)", ha="center", fontsize=8, color=INK, fontweight="bold")
    fig.text(0.75, 0.93, "Two ways to tell MOSAIC that friction changed", ha="center", fontsize=8, color=INK, fontweight="bold")
    fig.add_artist(plt.Line2D([0.5, 0.5], [0.02, 0.97], color="#9aa3af", lw=0.8, ls=(0, (4, 3))))
    fig.savefig("figs/fig_interv.pdf"); fig.savefig("figs/fig_interv.png", dpi=220); plt.close(fig)
    json.dump(dict(scene=i, mu=float(Dt["phy"][i][0]), new_mu=float(Dt["new_mu"][i]), err_mm=E), open("figs/fig_interv.json", "w"))


# ================================================================== FIG 3: qualitative results per split
def fig_qual():
    rows = (("test_id", "In distribution"), ("test_mu_lo", "Low friction"), ("test_heavy", "Heavy objects"), ("test_g", "Low gravity"))
    cols = ((None, "Ground truth", TRUTH), ("E4", "4DGS field", VIOLET), ("E8", "No physics", ORANGE), ("E7", "MOSAIC", TEAL))
    fig = plt.figure(figsize=(7.0, 6.55)); G = fig.add_gridspec(len(rows), 5, width_ratios=[0.8, 1, 1, 1, 1], wspace=0.03, hspace=0.10, left=0.035, right=0.995, top=0.965, bottom=0.01)
    sel = {}
    for r, (sp, rn) in enumerate(rows):
        i = pick(sp); S = Scene(sp, i, ks=("E4", "E8", "E7")); sel[sp] = (i, S.err); print("qual", sp, i, S.err, flush=True)
        camF = S.cam(400, 460, fov=44, d=(0.0, -0.40, 0.62)); ax = fig.add_subplot(G[r, 0]); ax.imshow(S.render(camF, f=-1, factual=True)); clean(ax)
        draw_tracks(ax, np.stack([camF.px(S.Fm[TI].cpu().numpy()[:, b * NG:(b + 1) * NG].mean(1)) for b in range(3)], 1), lambda b: dict(color=BODY[b], alpha=0.9), lw=1.0)
        ax.set_ylabel(rn, fontsize=7.5, color=INK, labelpad=3)
        if r == 0:
            ax.set_title("Observed strike", fontsize=7.5, color=MUTED, pad=3)
        cam = S.cam(460, 460, fov=40); trT = S.tracks(cam); fB = trT[-1, 2]
        for c, (k, nm, col) in enumerate(cols):
            ax = fig.add_subplot(G[r, c + 1]); im = S.render(cam, k, ghost=k is not None); ax.imshow(im); clean(ax)
            draw_tracks(ax, trT, lambda b: dict(color="black", ls=(0, (2, 1.5)), alpha=0.5), lw=0.7)
            if k is not None:
                tk = S.tracks(cam, k); draw_tracks(ax, tk, lambda b: dict(color=BODY[b]), lw=1.1); badge(ax, 0.86, 0.08, f"{S.err[k]:.0f} mm", col, fs=6.3)
                lc = ("upper " if fB[1] > im.shape[0] / 2 else "lower ") + ("left" if fB[0] > im.shape[1] / 2 else "right")
                ins = inset_axes(ax, width="34%", height="34%", loc=lc, borderpad=0.35); ins.imshow(im)
                ins.plot(trT[:, 2, 0], trT[:, 2, 1], color="black", ls=(0, (2, 1.5)), lw=0.6, alpha=0.6); ins.plot(tk[:, 2, 0], tk[:, 2, 1], color=BODY[2], lw=0.9)
                hw = 46; ins.set_xlim(fB[0] - hw, fB[0] + hw); ins.set_ylim(fB[1] + hw, fB[1] - hw); clean(ins)
                for s_ in ins.spines.values():
                    s_.set_visible(True); s_.set_edgecolor(col); s_.set_linewidth(0.8)
                mark_inset(ax, ins, loc1=(1 if lc in ("upper left", "lower right") else 2), loc2=(3 if lc in ("upper left", "lower right") else 4), fc="none", ec=col, lw=0.5, alpha=0.8)
            if k == "E7":
                for s_ in ax.spines.values():
                    s_.set_visible(True); s_.set_edgecolor(TEAL); s_.set_linewidth(1.1)
            if r == 0:
                ax.set_title(nm, fontsize=7.5, color=col, pad=3, fontweight="bold" if k == "E7" else "normal")
    fig.savefig("figs/fig_qual.pdf"); fig.savefig("figs/fig_qual.png", dpi=200); plt.close(fig); json.dump(sel, open("figs/fig_qual_scenes.json", "w"))


if __name__ == "__main__":
    for f in sys.argv[1:] or ("teaser", "method", "qual", "interv"):
        globals()["fig_" + f](); print("ok", f, flush=True)
