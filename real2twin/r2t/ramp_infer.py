"""Physics 101 ramp: infer kinetic friction from the 20-degree clips, predict the held-out 10-degree clips.
Assumptions (stated, not hidden):
  * metric scale: one px/m factor per setting (the camera is fixed within a setting: table edge row varies by a few px), estimated
    as the median over box-like objects (cardboard, wooden/plastic blocks) of sqrt(blob area at rest) / cube-root(measured volume);
  * the object slides without rolling; a = g (sin(th) - mu cos(th)) along the ramp, th = nominal ramp angle;
  * static friction >= kinetic friction, so mu_k(20) > tan(10 deg) implies the object cannot slide at 10 degrees.
Ground truth at 10 degrees: 'slide' = tracked moving down the ramp; 'stay' = no moving object other than the hand ('lost' with zero
tracked frames, or 'no_slide'). Output: manifests/ramp_infer.json"""
import json, numpy as np, collections

G = 9.81; BOXLIKE = ("cardboard", "w_block", "p_block", "h_wood")
R = [json.loads(l) for l in open("manifests/ramp_kinematics.jsonl")]; R = [r for r in R if "setting" in r]
vol = {l.split()[0]: float(l.split()[1]) for l in open("data/phys101/objects/vol") if l.strip()}
mass = {l.split()[0]: float(l.split()[1]) for l in open("data/phys101/objects/mass") if l.strip()}
cls = lambda o: o.rsplit("_", 1)[0]

# ---- scale per setting
K = {}
for st in ("20_01", "20_02"):
    ks = [np.sqrt(r["blob_px_rest"]) / (vol[r["obj"]] * 1e-6) ** (1 / 3) for r in R if r["setting"] == st and r["status"] == "slide" and cls(r["obj"]) in BOXLIKE and r["obj"] in vol]
    K[st] = dict(px_per_m=float(np.median(ks)), iqr=[float(x) for x in np.percentile(ks, [25, 75])], n=len(ks), method="box-like objects: sqrt(area)/cbrt(volume)")
for st10, st20 in (("10_01", "20_01"), ("10_02", "20_02")):            # same object at both angles: shape cancels in the size ratio
    s10 = collections.defaultdict(list); s20 = collections.defaultdict(list)
    for r in R:
        if r["status"] == "slide":
            (s10 if r["setting"] == st10 else s20 if r["setting"] == st20 else {}).setdefault(r["obj"], []).append(np.sqrt(r["blob_px_rest"])) if r["setting"] in (st10, st20) else None
    rat = [np.median(s10[o]) / np.median(s20[o]) for o in s10 if o in s20]
    K[st10] = dict(px_per_m=float(K[st20]["px_per_m"] * np.median(rat)), ratio_to_20=float(np.median(rat)), ratio_iqr=[float(x) for x in np.percentile(rat, [25, 75])], n=len(rat),
                   method=f"scale of {st20} x median size ratio of the same objects")

# ---- friction from 20-degree slides
th20, th10 = np.radians(20), np.radians(10)
mu = collections.defaultdict(list)
for r in R:
    if r["angle_nominal"] == 20 and r["status"] == "slide":
        a = r["a_px"] / K[r["setting"]]["px_per_m"]; mu[r["obj"]].append(np.tan(th20) - a / (G * np.cos(th20)))
stay20 = collections.Counter(r["obj"] for r in R if r["angle_nominal"] == 20 and r["status"] in ("no_slide",) or (r["angle_nominal"] == 20 and r["status"] == "lost" and r["tracked_frac"] == 0))
n20 = collections.Counter(r["obj"] for r in R if r["angle_nominal"] == 20)

# ---- held-out 10-degree outcome per object
out10 = collections.defaultdict(lambda: [0, 0]); acc10 = collections.defaultdict(list)
for r in R:
    if r["angle_nominal"] != 10:
        continue
    slid = r["status"] == "slide"; out10[r["obj"]][0 if slid else 1] += 1
    if slid:
        acc10[r["obj"]].append((r["a_px"], r["setting"]))

rows = []
for o in sorted(set(n20) | set(out10)):
    m = float(np.median(mu[o])) if mu[o] else None; frac_slide20 = len(mu[o]) / max(1, n20[o])
    if m is None or frac_slide20 < 0.5:
        pred = "stay"; why = "stays at 20 deg in most trials, so mu_s > tan 20"
    elif m > np.tan(th10):
        pred = "stay"; why = "mu_k(20) > tan 10, and mu_s >= mu_k"
    else:
        pred = "slide?"; why = "mu_k(20) < tan 10: sliding possible, depends on unobserved mu_s"
    s, st = out10[o]; truth = None if s + st == 0 else ("slide" if s > st else "stay")
    a_pred = None
    if m is not None and acc10[o]:
        a_pred = [float(K[sett]["px_per_m"] * G * (np.sin(th10) - m * np.cos(th10))) for _, sett in acc10[o]]
    rows.append(dict(obj=o, cls=cls(o), mass_g=mass.get(o), mu_k_20=m, mu_k_20_iqr=([float(x) for x in np.percentile(mu[o], [25, 75])] if mu[o] else None),
                     n20=n20[o], slide_frac_20=frac_slide20, pred10=pred, why=why, n10_slide=s, n10_stay=st, truth10=truth,
                     a10_px_meas=[a for a, _ in acc10[o]], a10_px_pred=a_pred))

ev = [r for r in rows if r["truth10"] and r["pred10"] == "stay"]
ev2 = [r for r in rows if r["truth10"] and r["pred10"] == "slide?"]
summ = dict(scale=K, n_objects=len(rows), stay_predictions=len(ev), stay_correct=sum(r["truth10"] == "stay" for r in ev),
            slide_possible=len(ev2), slide_possible_that_slid=sum(r["truth10"] == "slide" for r in ev2),
            mu_by_class={c: float(np.median([r["mu_k_20"] for r in rows if r["cls"] == c and r["mu_k_20"] is not None])) for c in sorted({r["cls"] for r in rows}) if any(r["cls"] == c and r["mu_k_20"] is not None for r in rows)})
ap = [(np.mean(r["a10_px_pred"]), np.mean(r["a10_px_meas"])) for r in rows if r["a10_px_pred"] and r["truth10"] == "slide"]
if ap:
    ap = np.array(ap); summ["a10_pred_vs_meas"] = dict(n=len(ap), corr=float(np.corrcoef(ap[:, 0], ap[:, 1])[0, 1]) if len(ap) > 2 else None,
                                                        median_rel_err=float(np.median(np.abs(ap[:, 0] - ap[:, 1]) / np.abs(ap[:, 1]))), pairs=ap.tolist())
json.dump(dict(summary=summ, objects=rows), open("manifests/ramp_infer.json", "w"), indent=1)
print(json.dumps(summ, indent=1))
