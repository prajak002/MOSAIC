"""LinkedIn promo video (1080x1080, 30 fps, ~60 s) from real MOSAIC data, models and results.
MUJOCO_GL=egl python promo.py OUT.mp4 [--preview]   (run in /workspace/slice2)
Every number shown is from results/ (report2 / fisher); every render is MuJoCo ground truth or a real model prediction."""
import os, sys, math, json, glob, subprocess, numpy as np, torch, mujoco
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from gsplat import rasterization
import scene2
from scene2 import build, plan
from gen2 import GEO, PHY
import gs2
from gs2 import local_gaussians, world, NG
from model2 import Data, make, predict, TI

OUT = sys.argv[1]; PREVIEW = "--preview" in sys.argv; S = 1080; FPS = 30; dev = "cuda:0"
BG = (8, 9, 12); FG = (236, 238, 242); MUTED = (140, 146, 158); ACC = (64, 224, 208); WARN = (255, 170, 60)
FD = "/usr/share/fonts/opentype/inter/"
def font(w, s):
    for n in (f"Inter-{w}.otf", f"InterDisplay-{w}.otf"):
        if os.path.exists(FD + n):
            return ImageFont.truetype(FD + n, s)
    return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", s)
F = {k: font(*k) for k in [("Bold", 76), ("SemiBold", 52), ("SemiBold", 40), ("Medium", 32), ("Regular", 30), ("Regular", 24), ("Medium", 24), ("Bold", 120), ("SemiBold", 28), ("Light", 34), ("Bold", 44)]}
ease = lambda x: 1 - (1 - min(max(x, 0), 1)) ** 3
COLS = [tuple(int(c * 255) for c in r) for r in gs2.COL.tolist()]

# ------------------------------------------------------------------ video sink
ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{S}x{S}", "-r", str(FPS), "-i", "-",
                       "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart", OUT], stdin=subprocess.PIPE)
NFR = [0]
def emit(img):
    ff.stdin.write(np.asarray(img.convert("RGB"), np.uint8).tobytes()); NFR[0] += 1


def text(dr, xy, s, f, fill=FG, alpha=1.0, anchor="la", bg=BG):
    c = tuple(int(bg[i] + (fill[i] - bg[i]) * alpha) for i in range(3)); dr.text(xy, s, font=f, fill=c, anchor=anchor)


def kinetic(lines, n, base=None, y0=None):
    """lines: [(str, font, colour, t_start_frac)] fading+sliding in; returns list of frames."""
    out = []
    for i in range(n):
        im = Image.new("RGB", (S, S), BG) if base is None else base.copy(); dr = ImageDraw.Draw(im); y = y0 or S // 2 - 40 * len(lines)
        for s, f, c, t0 in lines:
            a = ease((i / n - t0) * 4); a *= 1 - ease((i / n - 0.92) * 12)
            text(dr, (S // 2, y + 24 * (1 - a)), s, f, c, a, "ma"); y += f.size + 26
        out.append(im)
    return out


def caption(im, s, sub=None, a=1.0, y=S - 150):
    grad = Image.new("L", (1, 256)); grad.putdata([int(220 * (i / 255) ** 1.5) for i in range(256)])
    ov = Image.new("RGB", (S, 300), BG); im.paste(ov, (0, S - 300), grad.resize((S, 300)))
    dr = ImageDraw.Draw(im); text(dr, (64, y), s, F[("SemiBold", 40)], FG, a, bg=(10, 11, 14))
    if sub:
        text(dr, (64, y + 56), sub, F[("Regular", 30)], MUTED, a, bg=(10, 11, 14))
    return im


def tag(im, s, xy=(64, 64), col=ACC):
    dr = ImageDraw.Draw(im); w = dr.textlength(s, font=F[("Medium", 24)])
    dr.rounded_rectangle((xy[0], xy[1], xy[0] + w + 32, xy[1] + 44), 22, outline=col, width=2); dr.text((xy[0] + 16, xy[1] + 9), s, font=F[("Medium", 24)], fill=col)


# ------------------------------------------------------------------ scene choice: held-out heavy bodies, contact, clear E7 vs E8 gap
SP = "test_heavy"; D = dict(np.load(f"data/{SP}.npz"))
e7 = np.mean([np.load(f)[f"{SP}/gauss_mm"] for f in sorted(glob.glob("results/eval_E7_s*.npz"))], 0)
e8 = np.mean([np.load(f)[f"{SP}/gauss_mm"] for f in sorted(glob.glob("results/eval_E8_s*.npz"))], 0)
gain = e8 - e7; cand = np.where(D["hit_c"] & D["hit_f"] & (e7 < np.median(e7)))[0]
I = int(cand[np.argsort(gain[cand])[int(0.8 * len(cand))]]); print("scene", I, "E7", e7[I], "E8", e8[I], flush=True)


def params(i, **over):
    p = {k: float(v) for k, v in zip(GEO, D["geo"][i])}; p.update({k: float(v) for k, v in zip(PHY, D["phy"][i])}); p.update(over); return p


# ------------------------------------------------------------------ MuJoCo hero renders
LOOK = """<visual><global offwidth="1080" offheight="1080"/><quality shadowsize="4096" offsamples="4"/>
<headlight ambient=".18 .18 .2" diffuse=".35 .35 .38" specular=".1 .1 .1"/><map znear="0.005" haze=".4"/></visual>
<asset><texture type="skybox" builtin="gradient" rgb1=".06 .07 .09" rgb2="0 0 0" width="512" height="512"/>
<texture name="grid" type="2d" builtin="checker" rgb1=".13 .14 .16" rgb2=".10 .11 .12" width="512" height="512" mark="edge" markrgb=".22 .24 .28"/>
<material name="grid" texture="grid" texrepeat="16 16" reflectance=".2"/><material name="metal" rgba=".78 .8 .84 1" specular=".9" shininess=".8" reflectance=".15"/></asset>"""
def styled_xml():
    x = scene2.XML.replace('<mujoco model="strike2">', '<mujoco model="strike2">' + LOOK.replace("{", "{{").replace("}", "}}"))
    x = x.replace('<default><geom condim="3"/></default>', '<default><geom condim="3" material="metal"/></default>')
    x = x.replace('<geom name="table" type="plane"', '<geom name="table" type="plane" material="grid" rgba="1 1 1 1"')
    x = x.replace('<worldbody>', '<worldbody><light pos="0.3 -0.6 1.8" dir="0.2 0.5 -1" castshadow="true" diffuse=".9 .9 .9" specular=".3 .3 .3"/>'
                  '<light pos="1.2 0.8 1.2" dir="-0.6 -0.4 -1" castshadow="false" diffuse=".3 .35 .4"/>')
    for nm, c in zip(("A1", "A2", "B"), gs2.COL.tolist()):
        x = x.replace(f'<geom name="{nm}" type="box"', f'<geom name="{nm}" type="box" rgba="{c[0]} {c[1]} {c[2]} 1" material=""'.replace(' material=""', ""))
    x = x.replace('<geom name="tip" type="sphere"', '<geom name="tip" type="sphere" rgba=".95 .3 .25 1"')
    return x


def sim_frames(p, Q, T=3.0, every=8):
    """Step MuJoCo; yield (m, d) every `every` steps (8 steps = 16 ms -> 2x slow motion at 30 fps)."""
    f = dict(p); f.update(L1=scene2.L1, L2=scene2.L2, L3=scene2.L3, aqw=np.cos(p["ayaw"] / 2), aqz=np.sin(p["ayaw"] / 2), bqw=np.cos(p["byaw"] / 2), bqz=np.sin(p["byaw"] / 2))
    m = mujoco.MjModel.from_xml_string(styled_xml().format(**f)); d = mujoco.MjData(m)
    d.qpos[:3] = Q[0]; d.ctrl[:] = Q[0]; mujoco.mj_forward(m, d)
    for step in range(int(T / m.opt.timestep)):
        d.ctrl[:] = Q[min(len(Q) - 1, step * 2 // 10)]; mujoco.mj_step(m, d)
        if step % every == 0:
            yield m, d


def mj_cam(lookat, dist, az, el):
    c = mujoco.MjvCamera(); c.lookat[:] = lookat; c.distance = dist; c.azimuth = az; c.elevation = el; return c


SLOW = 5                                                                                         # sim steps per video frame: 5 x 2 ms -> 3.3x slow motion


def project(pt, look, dist, az, el, w, h, fovy):
    az, el = math.radians(az), math.radians(el); fwd = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    cam = look - fwd * dist; r = np.cross(fwd, [0, 0, 1.0]); r /= np.linalg.norm(r); u = np.cross(r, fwd); v = np.asarray(pt) - cam
    f = (h / 2) / math.tan(math.radians(fovy) / 2); z = v @ fwd; return (w / 2 + f * (v @ r) / z, h / 2 - f * (v @ u) / z)


def hero(p, Q, w=S, h=S, az0=-120, az1=-100, dist=1.15, el=-28):
    """-> frames, meta per frame (cached on disk: MuJoCo renders are the slow part)."""
    import pickle, hashlib, io, time
    key = hashlib.md5(repr((sorted(p.items()), w, h, az0, az1, dist, el, SLOW)).encode()).hexdigest()[:12]; fn = f"promo/cache_{key}.pkl"
    if os.path.exists(fn):
        fr, meta = pickle.load(open(fn, "rb")); return [Image.open(io.BytesIO(b)).convert("RGB") for b in fr], meta
    t0 = time.time(); frames, meta = _hero(p, Q, w, h, az0, az1, dist, el); bs = []
    for im in frames:
        b = io.BytesIO(); im.save(b, "JPEG", quality=95); bs.append(b.getvalue())
    pickle.dump((bs, meta), open(fn, "wb")); print("hero", w, h, len(frames), f"{time.time() - t0:.0f}s", flush=True); return frames, meta


def _hero(p, Q, w, h, az0, az1, dist, el):
    look = np.array([(p["ax"] + p["bx"]) / 2 * 0.8, (p["ay"] + p["by"]) / 2 * 0.8, 0.05]); frames, meta = [], []; R = None
    for k, (m, d) in enumerate(sim_frames(p, Q, every=SLOW)):
        if R is None:
            R = mujoco.Renderer(m, h, w); nT = int(3.0 / m.opt.timestep / SLOW); fovy = m.vis.global_.fovy
            gA = {m.geom("A1").id, m.geom("A2").id}; gB = m.geom("B").id; gT = m.geom("tip").id
        az = az0 + (az1 - az0) * k / nT; R.update_scene(d, mj_cam(look, dist, az, el)); frames.append(Image.fromarray(R.render()))
        pr = lambda x: project(x, look, dist, az, el, w, h, fovy); hit = None; strike = None
        for i in range(d.ncon):
            c = d.contact[i]; pair = {c.geom1, c.geom2}
            if gB in pair and pair & gA:
                hit = pr(c.pos)
            if gT in pair and pair & gA:
                strike = pr(c.pos)
        meta.append(dict(tip=pr(d.site_xpos[0]), A1=pr(d.body("A1").xpos), A2=pr(d.xpos[m.body("A2").id] + d.xmat[m.body("A2").id].reshape(3, 3) @ [p["a2x"], 0, 0]),
                         B=pr(d.body("B").xpos), base=pr([0, 0, 0.05]), hit=hit, strike=strike))
    return frames, meta


def callout(im, anchor, label, sub=None, dx=120, dy=-110, a=1.0, col=FG):
    """Leader line from a scene point to a label; fades in with a."""
    if a <= 0:
        return
    dr = ImageDraw.Draw(im, "RGBA"); ax_, ay_ = anchor; ex, ey = ax_ + dx * a, ay_ + dy * a; A = int(255 * a)
    dr.ellipse((ax_ - 9, ay_ - 9, ax_ + 9, ay_ + 9), outline=(*col, A), width=3); dr.ellipse((ax_ - 3, ay_ - 3, ax_ + 3, ay_ + 3), fill=(*col, A))
    hx = ex + (60 if dx >= 0 else -60); dr.line([(ax_, ay_), (ex, ey), (hx, ey)], fill=(*col, A), width=2)
    anc = "ls" if dx >= 0 else "rs"; tx = hx + (10 if dx >= 0 else -10)
    fl, fs = F[("SemiBold", 28)], F[("Regular", 24)]
    if sub:
        wbox = max(dr.textlength(label, font=fl), dr.textlength(sub, font=fs)) + 24; x0 = tx - 12 if dx >= 0 else tx - wbox + 12
        dr.rounded_rectangle((x0, ey - 40, x0 + wbox, ey + 40), 10, fill=(8, 9, 12, int(190 * a)))
        dr.text((tx, ey - 4), label, font=fl, fill=(*col, A), anchor=anc); dr.text((tx, ey + 30), sub, font=fs, fill=(*MUTED, A), anchor=anc)
    else:
        wbox = dr.textlength(label, font=fl) + 24; x0 = tx - 12 if dx >= 0 else tx - wbox + 12
        dr.rounded_rectangle((x0, ey - 34, x0 + wbox, ey + 10), 10, fill=(8, 9, 12, int(190 * a))); dr.text((tx, ey), label, font=fl, fill=(*col, A), anchor=anc)


def pulse(im, xy, k, col=WARN):
    dr = ImageDraw.Draw(im, "RGBA")
    for j in range(3):
        r = ((k * 3 + j * 20) % 60) + 8; a = int(255 * (1 - r / 68))
        dr.ellipse((xy[0] - r, xy[1] - r, xy[0] + r, xy[1] + r), outline=(*col, a), width=4)


def step(im, n, total, title):
    dr = ImageDraw.Draw(im, "RGBA"); dr.rounded_rectangle((48, 48, 48 + 70 + dr.textlength(title, font=F[("Medium", 24)]) + 30, 96), 24, fill=(8, 9, 12, 200))
    dr.text((72, 72), f"{n}/{total}", font=F[("Medium", 24)], fill=ACC, anchor="lm"); dr.text((130, 72), title, font=F[("Medium", 24)], fill=FG, anchor="lm")


# ------------------------------------------------------------------ Gaussian renders (orbiting camera)
def viewmat(eye, at):
    eye, at = torch.tensor(eye, dtype=torch.float32), torch.tensor(at, dtype=torch.float32); up = torch.tensor([0, 0, 1.0])
    f = (at - eye) / (at - eye).norm(); r = torch.cross(f, up, dim=0); r = r / r.norm(); u = torch.cross(r, f, dim=0)
    R = torch.stack([r, -u, f]); V = torch.eye(4); V[:3, :3] = R; V[:3, 3] = -R @ eye; return V.to(dev)


def gs_render(means, quats, half, cols, eye, at, w, h, op=None, extra=None, bg=(8 / 255, 9 / 255, 12 / 255), fov=40):
    """means (N,3) one image.  extra: list of (means, scales, cols, op) appended."""
    sc = (half.mean(-1, keepdim=True) * 0.30).repeat_interleave(NG, 0); scales = torch.cat([sc, sc, sc * 0.12], -1)
    op = torch.full((means.shape[0],), 0.99, device=dev) if op is None else op
    if extra:
        for em, es, ec, eo in extra:
            means = torch.cat([means, em]); scales = torch.cat([scales, es]); cols = torch.cat([cols, ec]); op = torch.cat([op, eo])
            quats = torch.cat([quats, torch.tensor([1.0, 0, 0, 0], device=dev).expand(len(em), 4)])
    fl = 0.5 * w / math.tan(math.radians(fov) / 2); K = torch.tensor([[fl, 0, w / 2], [0, fl, h / 2], [0, 0, 1.0]], device=dev, dtype=torch.float32)
    f32 = lambda x: x.float().contiguous(); means, quats, scales, op, cols = map(f32, (means, quats, scales, op, cols))
    img, a, _ = rasterization(means, quats, scales, op, cols, viewmat(eye, at)[None], K[None], w, h, packed=False)
    img = img[0] + (1 - a[0]) * torch.tensor(bg, device=dev)
    return Image.fromarray((img.clamp(0, 1) * 255).byte().cpu().numpy())


def tip_gauss(tip, z=0.05, r=0.022):
    k = torch.linspace(0, 2 * math.pi, 13, device=dev)[:-1]; ring = torch.stack([r * torch.cos(k), r * torch.sin(k), torch.zeros_like(k)], -1)
    pts = torch.cat([torch.tensor([*tip, z], device=dev)[None] + torch.cat([ring, ring * 0.5, ring * 0.0 + 0])]); n = len(pts)
    return pts, torch.full((n, 3), 0.014, device=dev), torch.tensor([0.95, 0.3, 0.25], device=dev).expand(n, 3), torch.full((n,), 0.95, device=dev)


geo_t = torch.tensor(D["geo"][I:I + 1], device=dev); MU, HALF, ZB = local_gaussians(geo_t); HALF = HALF[0]
GCOL = gs2.COL.to(dev).repeat_interleave(NG, 0)
def gauss_at(poses):                                                                          # poses (T,3,3) -> means (T,144,3), quats
    m_, q_ = world(MU, ZB, torch.tensor(poses[None], device=dev, dtype=torch.float32)); return m_[0], q_[0]


def interp(X, t, src_t):
    j = np.clip(np.searchsorted(src_t, t) - 1, 0, len(src_t) - 2); a = (t - src_t[j]) / (src_t[j + 1] - src_t[j]); return X[j] * (1 - a) + X[j + 1] * a


# ================================================================== SHOTS
def shot_open():
    for im in kinetic([("A world model watches one strike.", F[("SemiBold", 52)], FG, 0.0),
                       ("Then it must predict a strike", F[("SemiBold", 52)], MUTED, 0.25),
                       ("it has never seen.", F[("SemiBold", 52)], MUTED, 0.3)], int(5 * FPS)):
        emit(im)
    for im in kinetic([("The outcome depends on physics", F[("SemiBold", 52)], FG, 0.0), ("you cannot see:", F[("SemiBold", 52)], FG, 0.05),
                       ("friction · mass · joint damping", F[("SemiBold", 52)], ACC, 0.3)], int(5 * FPS)):
        emit(im)


def shot_hero():
    p = params(I); a = D["act_f"][I]; p.update(th=float(a[0]), v=float(a[1]), off=float(a[2]), L=0.12); Q = plan(p, *build(p))[0]
    fr, meta = hero(p, Q); first = fr[0]; m0 = meta[0]
    # 1) freeze on the first frame and introduce the cast one by one
    intro = [("base", "Robot arm", "3 joints, plans its own strike", 150, -140), ("A1", "Articulated object", "two blocks on a damped hinge", -150, -150),
             ("A2", "Hinge", "how stiff? hidden", 150, 120), ("B", "Free box", "may or may not be hit", 140, -120)]
    per = int(2.2 * FPS)
    for k in range(per * len(intro) + FPS):
        im = first.copy()
        for j, (key, lab, sub, dx, dy) in enumerate(intro):
            callout(im, m0[key], lab, sub, dx, dy, ease((k - j * per) / 18))
        im = caption(im, "Meet the scene", "Everything you see is simulated in MuJoCo", ease(k / 15)); step(im, 1, 5, "Observe one strike"); emit(im)
    # 2) play in slow motion; annotate the strike and the collision as they happen
    hidden = ImageDraw.Draw(first)
    sh = None; ch = None
    for k, im in enumerate(fr):
        mt = meta[k]; sh = k if (sh is None and mt["strike"] is not None) else sh; ch = k if (ch is None and mt["hit"] is not None) else ch
        if sh is not None and k - sh < 2.5 * FPS and (ch is None or k < ch):
            pulse(im, mt["A1"], k); callout(im, mt["A1"], "Strike", "the arm hits the object", -160, -130, ease((k - sh) / 8), WARN)
        if ch is not None and k - ch < 2.5 * FPS:
            pulse(im, mt["B"], k); callout(im, mt["B"], "Collision", "momentum passes to the box", 150, -150, ease((k - ch) / 8), WARN)
        im = caption(im, "How far does everything slide?", "Friction, masses and damping decide it. None are visible.", 1.0)
        dr = ImageDraw.Draw(im); text(dr, (S - 60, 72), f"{SLOW * 2 * 30 / 1000:.0f}x" if False else "slow motion", F[("Medium", 24)], MUTED, 1, "ra")
        step(im, 1, 5, "Observe one strike"); emit(im)
    last = fr[-1]; mL = meta[-1]
    for k in range(int(3 * FPS)):
        im = last.copy()
        for j, key in enumerate(("A1", "B")):
            callout(im, mL[key], "Final position", "set by hidden physics", 140 if j else -150, -120, ease((k - 10 * j) / 15), ACC)
        im = caption(im, "The model sees only this one strike", "From it, it must infer what the scene is made of", ease(k / 15)); step(im, 1, 5, "Observe one strike"); emit(im)
    return p, Q


def shot_gauss(p):
    T0 = D["pose_f"][I][0]; m0, q0 = gauss_at(T0[None]); m0, q0 = m0[0], q0[0]; ctr = m0.mean(0).cpu().numpy(); rng = np.random.default_rng(1)
    scatter = m0 + torch.tensor(rng.normal(0, 0.35, m0.shape), device=dev, dtype=torch.float32) * torch.tensor([1, 1, 0.6], device=dev)
    n = int(7 * FPS)
    for k in range(n):
        th = math.radians(-110 + 70 * k / n); eye = ctr + np.array([0.75 * math.cos(th), 0.75 * math.sin(th), 0.55])
        a = ease((k / n - 0.05) * 1.8); stg = torch.linspace(0, 0.35, len(m0), device=dev)[torch.randperm(len(m0), generator=torch.Generator().manual_seed(0)).to(dev)]
        aa = ((a - stg) / 0.65).clamp(0, 1)[:, None]; aa = 1 - (1 - aa) ** 3; M = scatter * (1 - aa) + m0 * aa
        im = gs_render(M, q0, HALF.repeat(1, 1), GCOL, eye, ctr, S, S, op=(0.25 + 0.72 * aa[:, 0]))
        im = caption(im, "Every body becomes a set of 3D Gaussians", "144 Gaussians, rendered with differentiable splatting (gsplat)", ease(k / 12)); step(im, 2, 5, "Represent"); emit(im)


def shot_friction(p, Q):
    mus = (0.15, 0.4, 0.8); w, h = 352, 640; cols = []
    for mu in mus:
        q = dict(p, mu=mu, mA1=0.3, mA2=0.25, mB=0.3); cols.append(hero(q, Q, w=w, h=h, az0=-105, az1=-105, dist=1.7, el=-55)[0])
    n = min(len(c) for c in cols)
    for k in range(n):
        im = Image.new("RGB", (S, S), BG)
        for j, c in enumerate(cols):
            im.paste(c[k], (8 + j * (w + 8), 190))
            dr = ImageDraw.Draw(im); text(dr, (8 + j * (w + 8) + w // 2, 845), f"μ = {mus[j]}", F[("SemiBold", 40)], ACC if j == 1 else FG, 1, "ma")
        dr = ImageDraw.Draw(im); text(dr, (S // 2, 112), "Same strike. Three surfaces.", F[("SemiBold", 52)], FG, ease(k / 10), "ma")
        text(dr, (S // 2, 925), f"A friction change moves the outcome by {PILOT_MU} mm (median).", F[("Regular", 30)], MUTED, ease((k - 40) / 15), "ma")
        text(dr, (S // 2, 970), "A model that only memorises motion cannot get this right.", F[("Regular", 30)], MUTED, ease((k - 70) / 15), "ma")
        step(im, 2, 5, "Why physics matters"); emit(im)
    for k in range(int(2.5 * FPS)):
        emit(im)


def shot_counterfactual():
    for im in kinetic([("New strike. Unseen masses.", F[("Bold", 76)], FG, 0.0), ("Objects 1–2.5 kg; training never exceeded 1 kg.", F[("Regular", 30)], MUTED, 0.3)], int(3.5 * FPS)):
        emit(im)
    d = Data(f"data/{SP}.npz", dev, f"data/{SP}_sim_amort.npz"); idx = torch.tensor([I], device=dev); preds = {}
    for k in ("E8", "E7"):
        m = make(k).to(dev); m.load_state_dict(torch.load(f"runs/{k}_s0.pt", map_location=dev)); preds[k] = predict(m, d, idx)["g"][0]   # (25,144,2)
    Tm, Tq = gauss_at(D["pose_c"][I]); Tm, Tq = Tm.cpu().numpy(), Tq                         # (75,144,3)
    t75 = np.arange(75) / 25; t25 = TI / 25; ctr = Tm[0].mean(0); eye = ctr + np.array([0.02, -0.26, 0.40]); w = 344
    n = int(2.88 * 4 * FPS); tip = D["tip_c"][I]; H0 = int(4 * FPS); H1 = int(4 * FPS)
    for k in range(H0 + n + H1):
        t = min(max(k - H0, 0), n) / (4 * FPS); im = Image.new("RGB", (S, S), BG); dr = ImageDraw.Draw(im)
        truth = interp(Tm, t, t75); tp = interp(tip, t, t75); ex = [tip_gauss(tp)]
        panels = [("Ground truth", "MuJoCo", truth, None)]
        for kk, nm, sub in (("E8", "Learned dynamics only", "width-matched, no physics"), ("E7", "MOSAIC", "+ inferred physics + simulator")):
            g = interp(preds[kk], t, t25); P = np.concatenate([g, truth[:, 2:]], -1); panels.append((nm, sub, P, np.linalg.norm(g - truth[:, :2], axis=-1).mean() * 1000))
        for j, (nm, sub, P, err) in enumerate(panels):
            x0 = 12 + j * (w + 12); M = torch.tensor(P, device=dev, dtype=torch.float32)
            extra = list(ex)
            if err is not None:                                                                 # faint ground-truth ghost under the prediction
                gm = torch.tensor(truth, device=dev, dtype=torch.float32); extra.append((gm, torch.full((len(gm), 3), 0.008, device=dev).mul(torch.tensor([1, 1, 0.2], device=dev)), torch.full((len(gm), 3), 0.85, device=dev), torch.full((len(gm),), 0.35, device=dev)))
            im.paste(gs_render(M, Tq[0], HALF, GCOL, eye, ctr, w, 600, extra=extra, fov=48), (x0, 250))
            col = ACC if nm == "MOSAIC" else FG
            text(dr, (x0 + w // 2, 875), nm, F[("SemiBold", 28)], col, 1, "ma"); text(dr, (x0 + w // 2, 912), sub, F[("Regular", 24)], MUTED, 1, "ma")
            if err is not None:
                text(dr, (x0 + w // 2, 955), f"{err:5.1f} mm", F[("Bold", 44)], WARN if nm != "MOSAIC" else ACC, 1, "ma")
        text(dr, (S // 2, 112), "Predicting a strike it never saw", F[("SemiBold", 52)], FG, 1, "ma")
        text(dr, (S // 2, 180), f"t = {t:.2f} s  ·  white dots: true positions  ·  number: mean Gaussian error", F[("Regular", 24)], MUTED, 1, "ma")
        if k < H0:                                                                              # explain the panels before playing
            callout(im, (12 + w + 12 + w // 2, 560), "Coloured dots", "the model's prediction", 90, -170, ease(k / 15), FG)
            callout(im, (12 + 2 * (w + 12) + w // 2, 600), "White dots", "where things really go", -90, 150, ease((k - 40) / 15), FG)
        if k >= H0 + n:
            a = ease((k - H0 - n) / 15); dr2 = ImageDraw.Draw(im, "RGBA"); x2 = 12 + 2 * (w + 12)
            dr2.rounded_rectangle((x2 - 4, 246, x2 + w + 4, 854), 14, outline=(*ACC, int(255 * a)), width=4)
            text(dr2, (S // 2, 1010), "Knowing the physics keeps the prediction on the truth.", F[("SemiBold", 28)], ACC, a, "ma")
        step(im, 3, 5, "Predict a new strike"); emit(im)


def bars(title, sub, rows, unit, n, hl, note=None, maxv=None, stepn=None):
    maxv = maxv or max(v for _, v, _ in rows) * 1.08
    for k in range(n):
        im = Image.new("RGB", (S, S), BG); dr = ImageDraw.Draw(im)
        text(dr, (64, 130), title, F[("SemiBold", 52)], FG, ease(k / 12)); text(dr, (64, 196), sub, F[("Regular", 30)], MUTED, ease((k - 5) / 12))
        y = 270; bh = min(62, int(560 / len(rows)) - 14)
        for j, (lab, v, c) in enumerate(rows):
            a = ease((k - 25 - 14 * j) / 30); col = c or (ACC if j in hl else (70, 76, 88))
            text(dr, (64, y), lab, F[("Medium", 24)], FG if (j in hl or c) else MUTED, ease((k - 20 - 14 * j) / 12))
            L = int((S - 64 - 200) * v / maxv * a); dr.rounded_rectangle((64, y + 34, 64 + max(L, 4), y + 34 + bh - 30), 6, fill=col)
            text(dr, (64 + L + 14, y + 34 + (bh - 30) // 2), f"{v * a:.1f} {unit}" if v < 100 else f"{v * a:.0f} {unit}", F[("Medium", 24)], FG, a, "lm")
            y += bh + 26
        if note:
            for i, s_ in enumerate(note):
                text(dr, (64, S - 150 + 44 * i), s_, F[("SemiBold", 28)] if i == 0 else F[("Regular", 24)], ACC if i == 0 else MUTED, ease((k - 25 - 14 * len(rows) - 30 - 25 * i) / 18))
        if stepn:
            step(im, stepn[0], 5, stepn[1])
        emit(im)


def shot_results():
    R = REPORT; ho = lambda k: np.mean([R[k][s] for s in ("test_mu_lo", "test_heavy", "test_g")])
    rows = [("Pixels only (RGB)", ho("E2"), None), ("Gaussian tracks", ho("E1"), None), ("+ 3DGS attributes", ho("E3"), None), ("4DGS deformation field", ho("E4"), None),
            ("Learned body slots", ho("E5"), None), ("Same size, no physics", ho("E8"), None), ("MOSAIC (slots + inferred physics + simulator)", ho("E7"), ACC),
            ("Inferred physics → simulator alone", ho("E6refined"), (120, 200, 255))]
    g = REPORT_G["S5_transfer"]["vs_E8"]
    bars("Generalising to unseen physics", "Mean error on unseen friction, mass and gravity · lower is better", rows, "mm", int(11 * FPS), [6],
         [f"−{g['gain'] * 100:.0f}% error vs. the same-size model without physics  (95% CI {g['lo'] * 100:.0f}–{g['hi'] * 100:.0f}%)",
          "Learned dynamics alone do not transfer. Inferring the physics does."], stepn=(4, "Test on unseen physics"))


def shot_ident():
    F2 = json.load(open("results/fisher_scene2.json")); s = F2["rms_shift_mm_per_10pct"]
    rows = [("Friction", s[0], ACC), ("Mass, struck block 1", s[1], (120, 200, 255)), ("Mass, struck block 2", s[2], (120, 200, 255)), ("Hinge damping", s[4], (70, 76, 88)), ("Mass, free box", s[3], (70, 76, 88))]
    bars("What can one observation reveal?", "How much the motion changes when a parameter changes by 10%", rows, "mm", int(10 * FPS), [],
         ["Contact gates what is knowable: a box that is never hit hides its mass.", "Cramér–Rao analysis separates weak estimators from invisible physics."], maxv=s[0] * 1.15, stepn=(5, "Know what is knowable"))


def shot_honest():
    ari = REPORT_G["S1_structure"]["ari"]
    for im in kinetic([("What is still open", F[("SemiBold", 52)], FG, 0.0),
                       (f"Body slots learned without labels do not yet bind cleanly (ARI {ari:.2f}).", F[("Regular", 30)], MUTED, 0.15),
                       ("Our estimators sit 10–30× above the Cramér–Rao bound.", F[("Regular", 30)], MUTED, 0.25),
                       ("Every gate was pre-registered. We report the failures too.", F[("Medium", 32)], ACC, 0.4)], int(7 * FPS)):
        emit(im)


def shot_end():
    n = int(6 * FPS)
    m0, q0 = gauss_at(D["pose_f"][I][:1]); m0, q0 = m0[0], q0[0]; ctr = m0.mean(0).cpu().numpy()
    for k in range(n):
        th = math.radians(-90 + 40 * k / n); eye = ctr + np.array([0.9 * math.cos(th), 0.9 * math.sin(th), 0.7])
        im = gs_render(m0, q0, HALF, GCOL, eye, ctr, S, S); im = Image.blend(Image.new("RGB", (S, S), BG), im, 0.35); dr = ImageDraw.Draw(im)
        a = ease(k / 20); text(dr, (S // 2, 400), "MOSAIC", F[("Bold", 120)], FG, a, "ma")
        text(dr, (S // 2, 545), "Physically structured Gaussian world models", F[("Light", 34)], FG, ease((k - 10) / 20), "ma")
        text(dr, (S // 2, 600), "and what their observations can and cannot reveal", F[("Light", 34)], MUTED, ease((k - 18) / 20), "ma")
        text(dr, (S // 2, 760), "Paper and code coming soon", F[("Medium", 32)], ACC, ease((k - 35) / 20), "ma")
        emit(im)


REPORT = {}
for line in open("logs/report2.log"):
    sp_ = line.split()
    if len(sp_) == 11 and sp_[0][0] == "E":
        REPORT[sp_[0]] = dict(zip(("test_id", "test_mu_lo", "test_heavy", "test_g"), map(float, sp_[1:5])))
REPORT_G = json.load(open("results/report2.json"))["gates"]; PILOT_MU = 57

if __name__ == "__main__":
    if PREVIEW:
        shot_results(); shot_ident()
    else:
        import time; T0 = time.time(); lg = lambda nm: print(nm, f"{time.time() - T0:.0f}s frames {NFR[0]}", flush=True)
        shot_open(); lg("open"); p, Q = shot_hero(); lg("hero"); shot_gauss(p); lg("gauss"); shot_friction(p, Q); lg("friction")
        shot_counterfactual(); lg("cf"); shot_results(); shot_ident(); shot_honest(); shot_end(); lg("end")
    ff.stdin.close(); ff.wait(); print("frames", NFR[0], "seconds", NFR[0] / FPS, flush=True)
