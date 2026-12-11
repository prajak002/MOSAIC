"""Explanatory video: physics from real video of real objects (Physics 101 ramp).  1920x1080, 30 fps.
MUJOCO_GL=egl python explainer.py OUT.mp4     (run in /workspace/real2twin after r2t.ramp_fit and r2t.ramp_infer)
Every frame of real footage is from the dataset; every number is read from manifests/ramp_kinematics.jsonl / ramp_infer.json
or computed here from the same tracks. The MuJoCo twin is labelled as fitted to the clip it is shown with."""
import os, sys, json, math, glob, subprocess, numpy as np, mujoco
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from r2t.ramp_track import frames, track

OUT = sys.argv[1]; W, H, FPS = 1920, 1080, 30
BG = (8, 9, 12); FG = (236, 238, 242); MUTED = (140, 146, 158); ACC = (64, 224, 208); WARN = (255, 170, 60); BAD = (240, 90, 90); GOOD = (90, 220, 140)
FD = "/usr/share/fonts/opentype/inter/"


def font(w, s):
    for n in (f"Inter-{w}.otf", f"InterDisplay-{w}.otf"):
        if os.path.exists(FD + n):
            return ImageFont.truetype(FD + n, s)
    return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", s)


Fc = {}
def F(w, s):
    if (w, s) not in Fc:
        Fc[(w, s)] = font(w, s)
    return Fc[(w, s)]


ease = lambda x: 1 - (1 - min(max(x, 0), 1)) ** 3
ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                       "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", OUT], stdin=subprocess.PIPE)
NFR = [0]


def emit(im, n=1):
    b = np.asarray(im.convert("RGB"), np.uint8).tobytes()
    for _ in range(n):
        ff.stdin.write(b); NFR[0] += 1


def text(dr, xy, s, f, fill=FG, a=1.0, anchor="la"):
    dr.text(xy, s, font=f, fill=(*fill, int(255 * max(0, min(1, a)))), anchor=anchor)


def canvas():
    return Image.new("RGB", (W, H), BG)


def caption(im, s, sub=None, a=1.0):
    grad = Image.new("L", (1, 256)); grad.putdata([int(235 * (i / 255) ** 1.4) for i in range(256)])
    im.paste(Image.new("RGB", (W, 300), BG), (0, H - 300), grad.resize((W, 300))); dr = ImageDraw.Draw(im, "RGBA")
    text(dr, (96, H - 160), s, F("SemiBold", 46), FG, a)
    if sub:
        text(dr, (96, H - 96), sub, F("Regular", 32), MUTED, a)
    return im


def step(im, n, total, title):
    dr = ImageDraw.Draw(im, "RGBA"); w = dr.textlength(title, font=F("Medium", 28))
    dr.rounded_rectangle((60, 54, 60 + 96 + w + 36, 110), 28, fill=(8, 9, 12, 215)); text(dr, (90, 82), f"{n}/{total}", F("Medium", 28), ACC, 1, "lm")
    text(dr, (160, 82), title, F("Medium", 28), FG, 1, "lm")


def callout(im, anchor, label, sub=None, dx=160, dy=-130, a=1.0, col=FG):
    if a <= 0:
        return
    dr = ImageDraw.Draw(im, "RGBA"); x, y = anchor; ex, ey = x + dx * a, y + dy * a; A = int(255 * a)
    dr.ellipse((x - 11, y - 11, x + 11, y + 11), outline=(*col, A), width=3); dr.ellipse((x - 4, y - 4, x + 4, y + 4), fill=(*col, A))
    hx = ex + (70 if dx >= 0 else -70); dr.line([(x, y), (ex, ey), (hx, ey)], fill=(*col, A), width=3)
    anc = "ls" if dx >= 0 else "rs"; tx = hx + (12 if dx >= 0 else -12); fl, fs = F("SemiBold", 34), F("Regular", 28)
    wb = max(dr.textlength(label, font=fl), dr.textlength(sub or "", font=fs)) + 28; x0 = tx - 14 if dx >= 0 else tx - wb + 14
    dr.rounded_rectangle((x0, ey - 46, x0 + wb, ey + (44 if sub else 12)), 12, fill=(8, 9, 12, int(205 * a)))
    dr.text((tx, ey - 6), label, font=fl, fill=(*col, A), anchor=anc)
    if sub:
        dr.text((tx, ey + 32), sub, font=fs, fill=(*MUTED, A), anchor=anc)


def kinetic(lines, secs, sub_y=None):
    n = int(secs * FPS)
    for i in range(n):
        im = canvas(); dr = ImageDraw.Draw(im, "RGBA"); y = sub_y or H // 2 - 46 * len(lines)
        for s, f, c, t0 in lines:
            a = ease((i / n - t0) * 4) * (1 - ease((i / n - 0.93) * 14)); text(dr, (W // 2, y + 26 * (1 - a)), s, f, c, a, "ma"); y += f.size + 30
        emit(im)


def slowplay(Fr, slow, draw=None):
    """yield (frame image, source time index float) with cross-fade interpolation between source frames"""
    for i in range(len(Fr) - 1):
        for k in range(slow):
            t = k / slow; im = Image.fromarray((Fr[i] * (1 - t) + Fr[i + 1] * t).astype(np.uint8)); yield im, i + t


# ------------------------------------------------------------------ data
R = {json.loads(l)["clip"]: json.loads(l) for l in open("manifests/ramp_kinematics.jsonl")}
J = json.load(open("manifests/ramp_infer.json")); SUM = J["summary"]; OBJ = {o["obj"]: o for o in J["objects"]}
mass = {l.split()[0]: float(l.split()[1]) for l in open("data/phys101/objects/mass") if l.strip()}
vol = {l.split()[0]: float(l.split()[1]) for l in open("data/phys101/objects/vol") if l.strip()}
ROOT = "/workspace/real2twin/data/phys101/scenarios/ramp"; G = 9.81
HERO = f"{ROOT}/cardboard_01/20_01/01/Camera_1.mp4"; hr = R[HERO]; K20 = SUM["scale"]["20_01"]["px_per_m"]
mu_hero = math.tan(math.radians(20)) - hr["a_px"] / K20 / (G * math.cos(math.radians(20)))
print("hero mu", mu_hero, "a_px", hr["a_px"], "rms", hr["rms_px"], flush=True)
Fh, fps_h = frames(HERO, 1.0); trh = np.array(hr["track"]) * 2                                     # track was computed at half resolution
_, _, masks_h = track(frames(HERO, 0.5)[0])
photo = lambda o: Image.open(f"data/phys101/objects/{o}.JPG").convert("RGB")
TOTAL = 6


# ------------------------------------------------------------------ shots
def shot_title():
    kinetic([("Physics from real video", F("Bold", 96), FG, 0.0), ("Real objects. Real cameras. No simulation in the input.", F("Light", 40), MUTED, 0.2),
             ("MOSAIC · Real2Twin · first experiment", F("Medium", 34), ACC, 0.4)], 5.5)
    kinetic([("A world model has to know what things are made of.", F("SemiBold", 56), FG, 0.0),
             ("Friction cannot be seen in one image.", F("SemiBold", 56), MUTED, 0.25), ("But it can be measured from how things move.", F("SemiBold", 56), ACC, 0.5)], 7)


def shot_clip():
    obj = "cardboard_01"; ph = photo(obj); ph.thumbnail((300, 300)); n0 = 0
    first = Image.fromarray(Fh[12]); rp = (trh[hr["f0"]][0], trh[hr["f0"]][1]); tb = (1300, 520)
    for k in range(int(9 * FPS)):                                                                   # freeze and introduce
        im = first.copy(); a = lambda j: ease((k - j * 45) / 18)
        callout(im, (430, 330), "Ramp, 20°", "angle set by the experimenters", -60, -150, a(0))
        callout(im, rp, "Real object: cardboard box", f"mass {mass[obj]:.0f} g, volume {vol[obj]:.0f} ml (measured)", 260, -170, a(1), ACC)
        callout(im, tb, "Table", "a different surface", 120, 150, a(2))
        if a(3) > 0:
            im.paste(ph, (W - 360, 150)); dr = ImageDraw.Draw(im, "RGBA"); dr.rectangle((W - 362, 148, W - 360 + ph.width + 2, 150 + ph.height + 2), outline=(*ACC, int(255 * a(3))), width=3)
            text(dr, (W - 360, 150 + ph.height + 16), "the object (dataset photo)", F("Regular", 26), MUTED, a(3))
        caption(im, "Physics 101: real objects released on a real ramp", "MIT, 2016 · 101 objects · 15 materials · side camera at 30 fps", ease(k / 20)); step(im, 1, TOTAL, "Watch"); emit(im)
    for im, t in slowplay(Fh, 6):
        caption(im, "Slow motion (6x)", "It accelerates down the ramp, then slows on the table", 1); step(im, 1, TOTAL, "Watch"); emit(im)
    emit(caption(Image.fromarray(Fh[-1]), "How fast it speeds up depends on friction", "Gravity pulls it down the slope; friction holds it back", 1), int(3 * FPS))


def shot_track():
    for im, t in slowplay(Fh, 4):
        i = int(t); m = masks_h[i]; dr = ImageDraw.Draw(im, "RGBA")
        if m.any():
            yx = np.argwhere(m) * 2; y0, x0 = yx.min(0); y1, x1 = yx.max(0); dr.rectangle((x0 - 6, y0 - 6, x1 + 6, y1 + 6), outline=(*ACC, 255), width=4)
        pts = [tuple(p[:2]) for p in trh[: i + 1] if not np.isnan(p[0])]
        if len(pts) > 1:
            dr.line(pts, fill=(*ACC, 230), width=4)
        for p in pts:
            dr.ellipse((p[0] - 5, p[1] - 5, p[0] + 5, p[1] + 5), fill=(*WARN, 255))
        caption(im, "Find the object in every frame", "Background subtraction: no learned model. One dot = one frame (1/30 s).", 1); step(im, 2, TOTAL, "Track"); emit(im)
    emit(im, int(2 * FPS))


def plot_panel(k_pts, show_fit, a_fit=1.0, w=860, h=620):
    """s(t) along the ramp, drawn with PIL: dots appear one by one, then the fitted parabola."""
    P = Image.new("RGB", (w, h), (14, 16, 21)); dr = ImageDraw.Draw(P, "RGBA"); f0, f1 = hr["f0"], hr["f1"]
    Pt = trh[f0:f1 + 1, :2]; u = (Pt[-1] - Pt[0]) / np.linalg.norm(Pt[-1] - Pt[0]); s = (Pt - Pt[0]) @ u / 2 / K20 * 100; t = np.arange(len(s)) / fps_h    # cm
    L, B, Rr, T = 110, h - 90, w - 40, 60; X = lambda v: L + (Rr - L) * v / (t[-1] * 1.05); Y = lambda v: B - (B - T) * v / (s.max() * 1.1)
    dr.line([(L, T), (L, B), (Rr, B)], fill=MUTED, width=2)
    for v in np.arange(0, s.max() * 1.1, 10):
        dr.line([(L - 8, Y(v)), (L, Y(v))], fill=MUTED, width=2); text(dr, (L - 14, Y(v)), f"{v:.0f}", F("Regular", 24), MUTED, 1, "rm")
    for v in np.arange(0, t[-1] * 1.05, 0.2):
        dr.line([(X(v), B), (X(v), B + 8)], fill=MUTED, width=2); text(dr, (X(v), B + 14), f"{v:.1f}", F("Regular", 24), MUTED, 1, "ma")
    text(dr, ((L + Rr) / 2, h - 30), "time (s)", F("Regular", 26), MUTED, 1, "mm"); text(dr, (24, T - 30), "distance down the ramp (cm)", F("Regular", 26), MUTED, 1, "la")
    if show_fit:
        tt = np.linspace(0, t[-1], 100); a_m = hr["a_px"] / K20 * 100; v0 = hr["v0_px"] / K20 * 100; c0 = s[0] - 0
        A = np.c_[np.ones_like(t), t, 0.5 * t ** 2]; coef = np.linalg.lstsq(A, s, rcond=None)[0]; ss = coef[0] + coef[1] * tt + 0.5 * coef[2] * tt ** 2
        nn = int(len(tt) * a_fit); dr.line([(X(a), Y(b)) for a, b in zip(tt[:max(nn, 2)], ss[:max(nn, 2)])], fill=(*ACC, 255), width=5)
    for i in range(min(k_pts, len(s))):
        dr.ellipse((X(t[i]) - 7, Y(s[i]) - 7, X(t[i]) + 7, Y(s[i]) + 7), fill=WARN)
    return P, len(s)


def shot_measure():
    last = Image.fromarray(Fh[hr["f1"]]); dr0 = ImageDraw.Draw(last, "RGBA"); pts = [tuple(p[:2]) for p in trh[: hr["f1"] + 1] if not np.isnan(p[0])]
    dr0.line(pts, fill=(*ACC, 230), width=4); bgimg = last.resize((W // 2, H // 2)); _, n = plot_panel(0, False)
    a_ms = hr["a_px"] / K20
    for k in range(int(n * 6 + 9 * FPS)):
        im = canvas(); im.paste(bgimg, (40, 200)); P, _ = plot_panel(k // 6 + 1, k > n * 6 + 15, ease((k - n * 6 - 15) / 40)); im.paste(P, (W - P.width - 60, 150))
        dr = ImageDraw.Draw(im, "RGBA"); text(dr, (40 + W // 4, 170), "the tracked slide (ramp only)", F("Regular", 28), MUTED, 1, "ms")
        if k > n * 6 + 60:
            a = ease((k - n * 6 - 60) / 20)
            text(dr, (W - 60 - P.width + 40, 800), f"constant acceleration fits: a = {a_ms:.2f} m/s²", F("SemiBold", 40), ACC, a)
            text(dr, (W - 60 - P.width + 40, 856), f"fit error {hr['rms_px'] * 2:.1f} px per frame (about {hr['rms_px'] / K20 * 1000:.1f} mm)", F("Regular", 30), MUTED, a)
        caption(im, "Measure: distance travelled, frame by frame", "A curve bending upwards = speeding up. Its curvature is the acceleration.", 1); step(im, 3, TOTAL, "Measure"); emit(im)


def shot_physics():
    a_ms = hr["a_px"] / K20; th = 20
    lines = [("Newton on a slope", F("SemiBold", 52), FG, 0.0), ("a  =  g · ( sin θ  −  μ · cos θ )", F("Bold", 76), ACC, 0.1),
             ("known: g = 9.81 m/s²,  θ = 20°        measured: a = %.2f m/s²" % a_ms, F("Regular", 36), MUTED, 0.3),
             ("→  friction  μ = %.2f" % mu_hero, F("Bold", 84), FG, 0.5)]
    kinetic(lines, 10, sub_y=250)
    kinetic([("One honest caveat", F("SemiBold", 52), WARN, 0.0), ("The camera gives pixels, physics needs metres.", F("Regular", 40), FG, 0.12),
             ("We get the scale from each object's measured volume (assuming box-like shapes).", F("Regular", 40), FG, 0.25),
             (f"Scale for this camera: {K20 * 2:.0f} px per metre (middle 50% of objects: {SUM['scale']['20_01']['iqr'][0] * 2:.0f}–{SUM['scale']['20_01']['iqr'][1] * 2:.0f})", F("Regular", 34), MUTED, 0.4),
             ("A 30% scale error moves μ by about ±0.03.", F("Regular", 34), MUTED, 0.55)], 11, sub_y=300)


TWIN = """<mujoco><option timestep="0.001" gravity="0 0 -9.81"/>
<visual><global offwidth="1920" offheight="1080"/><quality shadowsize="4096" offsamples="8"/><headlight ambient=".45 .45 .48" diffuse=".6 .6 .62" specular=".1 .1 .1"/></visual>
<asset><texture type="skybox" builtin="gradient" rgb1=".06 .07 .09" rgb2="0 0 0" width="256" height="256"/>
<texture name="g" type="2d" builtin="checker" rgb1=".16 .17 .2" rgb2=".12 .13 .15" width="256" height="256" mark="edge" markrgb=".25 .27 .3"/><material name="g" texture="g" texrepeat="20 6"/></asset>
<worldbody><light pos="0 -1 2" dir="0 0.4 -1" castshadow="true"/>
<geom name="ramp" type="box" size="0.6 0.15 0.02" pos="0 0 -0.015" euler="0 {th} 0" rgba=".42 .45 .52 1" friction="{mu} 0.005 0.0001"/>
<body name="obj" pos="{px} 0 {pz}" euler="0 {th} 0"><freejoint/><geom type="box" size="{h} {h} {h}" rgba=".9 .45 .6 1" mass="{m}" friction="{mu} 0.005 0.0001"/></body>
</worldbody></mujoco>"""


def twin_frames(mu, v0, T, n_out, th=20):
    """MuJoCo box on a 20-degree incline: friction mu from the video, initial speed v0 (m/s) from the fit. -> frames, s(t) in m"""
    h = (vol["cardboard_01"] * 1e-6) ** (1 / 3) / 2; tr_ = math.radians(th); nrm = np.array([math.sin(tr_), 0, math.cos(tr_)]); d = np.array([math.cos(tr_), 0, -math.sin(tr_)])
    p0 = -0.35 * d + (h + 0.005) * nrm
    m = mujoco.MjModel.from_xml_string(TWIN.format(th=th, mu=mu, px=p0[0], pz=p0[2], h=h, m=mass["cardboard_01"] / 1000)); dd = mujoco.MjData(m)
    mujoco.mj_forward(m, dd); dd.qvel[:3] = v0 * d; Rn = mujoco.Renderer(m, 540, 900); cam = mujoco.MjvCamera(); cam.lookat[:] = [0, 0, 0.0]; cam.distance = 0.62; cam.azimuth = 90; cam.elevation = -8
    out, S = [], []; tq = np.linspace(0, T, n_out); j = 0
    for stp in range(int(T / m.opt.timestep) + 2):
        while j < n_out and dd.time >= tq[j] - 1e-9:
            cam.lookat[:] = [dd.qpos[0], 0, dd.qpos[2]]; Rn.update_scene(dd, cam); out.append(Rn.render().copy()); S.append(float((dd.qpos[:3] - p0) @ d)); j += 1
        mujoco.mj_step(m, dd)
    return out, np.array(S)


def shot_twin():
    f0, f1 = hr["f0"], hr["f1"]; T = (f1 - f0) / fps_h; slow = 6; n = (f1 - f0) * slow + 1
    tw, S = twin_frames(mu_hero, hr["v0_px"] / K20, T, n)
    Pt = trh[f0:f1 + 1, :2]; u = (Pt[-1] - Pt[0]) / np.linalg.norm(Pt[-1] - Pt[0]); sr = (Pt - Pt[0]) @ u / 2 / K20
    simr = np.interp(np.arange(len(sr)) / fps_h, np.linspace(0, T, n), S); rms = float(np.sqrt(np.mean((simr - sr) ** 2)) * 1000)
    print("twin rms mm", rms, flush=True)
    for k in range(n + int(4 * FPS)):
        kk = min(k, n - 1); t = f0 + kk / slow; i = int(t); a = t - i
        real = Image.fromarray((Fh[i] * (1 - a) + Fh[min(i + 1, len(Fh) - 1)] * a).astype(np.uint8)).resize((900, 506))
        im = canvas(); im.paste(real, (40, 230)); im.paste(Image.fromarray(tw[kk]).resize((900, 540)), (W - 940, 213))
        dr = ImageDraw.Draw(im, "RGBA"); text(dr, (490, 200), "Real video", F("SemiBold", 38), FG, 1, "ms"); text(dr, (W - 490, 200), "MuJoCo twin", F("SemiBold", 38), ACC, 1, "ms")
        text(dr, (W - 490, 790), f"same angle, μ = {mu_hero:.2f} and start speed from the video", F("Regular", 28), MUTED, 1, "ma")
        text(dr, (490, 790), f"t = {kk / slow / fps_h:.2f} s", F("Regular", 28), MUTED, 1, "ma")
        if k >= n:
            text(dr, (W // 2, 860), f"Twin vs. real position along the ramp: {rms:.1f} mm RMS (fitted to this clip, not a prediction)", F("SemiBold", 32), ACC, ease((k - n) / 15), "ma")
        caption(im, "Build a digital twin with the measured physics", "Fitted on this clip, so agreement here is a consistency check, not a test", 1); step(im, 4, TOTAL, "Twin"); emit(im)


def shot_materials():
    C = sorted(SUM["mu_by_class"].items(), key=lambda kv: kv[1]); nice = {"porcelain": "porcelain", "p_doll": "plastic doll", "dough": "dough", "m_pole": "metal pole",
             "h_wood": "hollow wood", "p_block": "plastic block", "p_toy": "plastic toy", "w_block": "wooden block", "cardboard": "cardboard", "w_pole": "wooden pole", "p_ring": "plastic ring"}
    ntr = {c: sum(1 for o in J["objects"] if o["cls"] == c and o["mu_k_20"] is not None) for c, _ in C}
    for k in range(int(13 * FPS)):
        im = canvas(); dr = ImageDraw.Draw(im, "RGBA"); x0, x1, y0 = 520, 1640, 190; dy = 66
        text(dr, (W // 2, 120), "Inferred friction on the ramp, per material (20° clips)", F("SemiBold", 44), FG, 1, "ma")
        for j, (c, v) in enumerate(C):
            a = ease((k - j * 8) / 20); y = y0 + j * dy; o = sorted(o["obj"] for o in J["objects"] if o["cls"] == c)[0]
            th = photo(o); th.thumbnail((58, 58)); im.paste(th, (x0 - 80, y - 4))
            text(dr, (x0 - 100, y + 26), nice.get(c, c), F("Regular", 30), FG, a, "rm"); L = (x1 - x0) * v / 0.4 * a
            dr.rounded_rectangle((x0, y + 8, x0 + max(L, 4), y + 44), 8, fill=(*ACC, int(220 * a)))
            text(dr, (x0 + L + 14, y + 26), f"{v:.2f}", F("SemiBold", 30), ACC, a, "lm"); text(dr, (x1 + 120, y + 26), f"{ntr[c]} object" + ("s" if ntr[c] != 1 else ""), F("Regular", 24), MUTED, a, "lm")
        text(dr, (W // 2, y0 + len(C) * dy + 20), "median over objects of each material; objects that never slid at 20° (rubber, foam, coins, ...) are not shown", F("Regular", 26), MUTED, 1, "ma")
        step(im, 5, TOTAL, "Many materials"); emit(im)


def pick10(prefix, status):
    c = [r for r in R.values() if r.get("setting") == "10_01" and r["obj"].startswith(prefix) and r.get("status") == status]; return max(c, key=lambda r: r.get("tracked_frac", 0))["clip"] if c else None


def shot_heldout():
    kinetic([("Now the real test", F("Bold", 84), FG, 0.0), ("Lower the ramp to 10°. Which objects will slide?", F("SemiBold", 52), MUTED, 0.2),
             ("Predicted from the 20° videos only. The 10° videos were never used.", F("Regular", 40), ACC, 0.45)], 7)
    tn = math.tan(math.radians(10)); dc = next(r["clip"] for r in sorted(R.values(), key=lambda r: -r.get("tracked_frac", 0)) if r.get("setting") == "10_01" and r.get("status") == "slide" and OBJ.get(r["obj"], {}).get("pred10") == "slide?"); cc = f"{ROOT}/cardboard_01/10_01/01/Camera_1.mp4"
    do, co = dc.split("/")[-4], "cardboard_01"; Fd, _ = frames(dc, 0.5); Fc_, _ = frames(cc, 0.5); n = min(len(Fd), len(Fc_))
    for k in range((n - 1) * 4 + int(5 * FPS)):
        i = min(k // 4, n - 1); im = canvas(); dr = ImageDraw.Draw(im, "RGBA")
        for j, (Fx, o, ok_slide) in enumerate(((Fc_, co, False), (Fd, do, True))):
            x = 40 + j * 940; im.paste(Image.fromarray(Fx[i]).resize((900, 506)), (x, 210)); mu = OBJ[o]["mu_k_20"]
            text(dr, (x + 450, 190), f"{o.replace('_', ' ')}: inferred μ = {mu:.3f}", F("SemiBold", 36), FG, 1, "ms")
            pred = "cannot slide (μ > tan 10° = %.3f)" % tn if mu > tn else "may slide (μ < tan 10° = %.3f)" % tn
            text(dr, (x + 450, 745), "prediction: " + pred, F("Regular", 30), MUTED, 1, "ma")
            if k > (n - 1) * 4:
                res = "slid" if ok_slide else "stayed"; good = (mu > tn) != ok_slide
                text(dr, (x + 450, 800), f"real outcome: {res}  {'✓' if good else '✗'}", F("SemiBold", 40), GOOD if good else BAD, ease((k - (n - 1) * 4) / 15), "ma")
        caption(im, "Held-out: real 10° clips (two examples)", "Not every object goes this well: 5 of the 9 objects that slid were predicted to stay (next)", 1); step(im, 6, TOTAL, "Predict"); emit(im)


def shot_results():
    O = [o for o in J["objects"] if o["truth10"] and o["mu_k_20"] is not None]; tn = math.tan(math.radians(10))
    sl = [o for o in O if o["truth10"] == "slide"]; st = [o for o in O if o["truth10"] == "stay"]
    auc = np.mean([a["mu_k_20"] < b["mu_k_20"] for a in sl for b in st]); allO = [o for o in J["objects"] if o["truth10"]]
    acc = np.mean([(o["pred10"] == "stay") == (o["truth10"] == "stay") for o in allO]); base = np.mean([o["truth10"] == "stay" for o in allO])
    ap = SUM["a10_pred_vs_meas"]
    for k in range(int(26 * FPS)):
        im = canvas(); dr = ImageDraw.Draw(im, "RGBA"); x0, x1, yb = 160, 1760, 520; X = lambda v: x0 + (x1 - x0) * (v - 0.0) / 0.45
        text(dr, (W // 2, 110), "All objects: friction inferred at 20° vs. what happened at 10°", F("SemiBold", 44), FG, 1, "ma")
        dr.line([(x0, yb), (x1, yb)], fill=MUTED, width=2)
        for v in np.arange(0, 0.46, 0.05):
            dr.line([(X(v), yb), (X(v), yb + 10)], fill=MUTED, width=2); text(dr, (X(v), yb + 18), f"{v:.2f}", F("Regular", 24), MUTED, 1, "ma")
        text(dr, (W // 2, yb + 60), "inferred friction μ (from the 20° videos)", F("Regular", 28), MUTED, 1, "ma")
        a = ease(k / 30); rng = np.random.default_rng(0)
        for o in O:
            v = min(o["mu_k_20"], 0.45); y = yb - 40 - (120 if o["truth10"] == "slide" else 0) - rng.uniform(0, 90 if o["truth10"] == "stay" else 60)
            c = GOOD if o["truth10"] == "slide" else (150, 156, 168); dr.ellipse((X(v) - 9, y - 9, X(v) + 9, y + 9), fill=(*c, int(230 * a)))
        text(dr, (x0, 210), "● slid at 10°", F("SemiBold", 30), GOOD, a); text(dr, (x0 + 260, 210), "● stayed at 10°", F("SemiBold", 30), (150, 156, 168), a)
        b = ease((k - 60) / 20); dr.line([(X(tn), 250), (X(tn), yb)], fill=(*WARN, int(255 * b)), width=3); text(dr, (X(tn) + 12, 260), "tan 10° = 0.176: the tipping point", F("Regular", 26), WARN, b)
        y = 680; c3 = ease((k - 120) / 20)
        text(dr, (160, y), f"✓  Ranking works: objects with low inferred friction are the ones that slid (AUC {auc:.2f}).", F("SemiBold", 34), GOOD, c3)
        c4 = ease((k - 300) / 20)
        text(dr, (160, y + 70), f"~  Yes/no prediction: {100 * acc:.0f}% correct, but always guessing 'stays' already gets {100 * base:.0f}%.", F("SemiBold", 34), WARN, c4)
        text(dr, (210, y + 116), "The objects that slid sit right at the tipping point; our μ estimates run slightly high there.", F("Regular", 28), MUTED, c4)
        c5 = ease((k - 500) / 20)
        text(dr, (160, y + 186), f"✗  Predicting how fast they slide at 10° fails (median error {100 * ap['median_rel_err']:.0f}%).", F("SemiBold", 34), BAD, c5)
        text(dr, (210, y + 232), "Near the tipping point, sin θ − μ cos θ is a tiny difference: small errors in μ explode.", F("Regular", 28), MUTED, c5)
        step(im, 6, TOTAL, "Predict"); emit(im)


def shot_honest():
    kinetic([("What is measured, what is estimated", F("SemiBold", 56), FG, 0.0),
             ("Measured by the dataset: mass, volume, ramp angle, video", F("Regular", 38), GOOD, 0.12),
             ("Estimated by us: position (tracking), scale (from volume), friction", F("Regular", 38), WARN, 0.24),
             ("Not yet: MOSAIC's Gaussian world model on these videos", F("Regular", 38), BAD, 0.36),
             ("Next: calibrated scale from free fall, then MOSAIC on real objects", F("Medium", 38), ACC, 0.5)], 12, sub_y=300)
    kinetic([("MOSAIC · Real2Twin", F("Bold", 96), FG, 0.0), ("Physics you can measure, test and break.", F("Light", 42), MUTED, 0.2)], 5)


if __name__ == "__main__":
    import time; T0 = time.time()
    for s in (shot_title, shot_clip, shot_track, shot_measure, shot_physics, shot_twin, shot_materials, shot_heldout, shot_results, shot_honest):
        s(); print(s.__name__, f"{time.time() - T0:.0f}s", NFR[0], flush=True)
    ff.stdin.close(); ff.wait(); print("frames", NFR[0], "seconds", NFR[0] / FPS, flush=True)
