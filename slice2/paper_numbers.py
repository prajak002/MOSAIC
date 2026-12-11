"""All numbers and tables quoted in the paper, computed from results/ (run in /workspace/slice2).
-> paper_out/numbers.tex, paper_out/tab_main.tex, paper_out/tab_scene3.tex, paper_out/tab_pathway.tex, paper_out/summary.json"""
import os, json, glob, numpy as np
os.makedirs("paper_out", exist_ok=True); rng = np.random.default_rng(0)
SPL = ("test_id", "test_mu_lo", "test_heavy", "test_g"); HO = SPL[1:]


def per_scene(root, k, sp, key="gauss_mm"):
    fs = sorted(glob.glob(f"{root}/results/eval_{k}_s*.npz")) or sorted(glob.glob(f"{root}/results/eval_{k}.npz"))
    try:
        return np.mean([np.load(f)[f"{sp}/{key}"] for f in fs], 0) if fs else None
    except KeyError:
        return None


def boot_gain(a, b, n=4000):
    """relative improvement of a over b (1 - mean a / mean b) with paired bootstrap 95% CI"""
    idx = rng.integers(0, len(a), (n, len(a))); g = 1 - a[idx].mean(1) / b[idx].mean(1); return 1 - a.mean() / b.mean(), *np.percentile(g, [2.5, 97.5])


def heldout(root, k):
    xs = [per_scene(root, k, sp) for sp in HO]; return None if any(x is None for x in xs) else np.concatenate(xs)


N = {}; S = {}
def put(name, v, fmt="{:.1f}"):
    N[name] = fmt.format(v) if isinstance(v, (float, np.floating, int)) else str(v)


for root, tag, models in (("/workspace/slice2", "Two", ("E1", "E2", "E3", "E4", "E5", "E8", "E7", "E6amort", "E6refined", "E6dfo44")),
                          ("/workspace/scene3", "Three", ("E1", "E4", "E5", "E8", "E7", "E6amort"))):
    T = {}
    for k in models:
        r = {sp: per_scene(root, k, sp) for sp in SPL}
        if any(v is None for v in r.values()):
            continue
        T[k] = {sp: float(v.mean()) for sp, v in r.items()}; T[k]["heldout"] = float(np.mean([T[k][s] for s in HO]))
        for m in ("coll_ok", "psnr", "lpips"):
            v = per_scene(root, k, "test_id", m); T[k][m] = None if v is None else float(np.nanmean(v))
    S[tag] = T
    g = boot_gain(heldout(root, "E7"), heldout(root, "E8")); put(f"Gain{tag}EsevenEeight", 100 * g[0], "{:.0f}"); put(f"Gain{tag}EsevenEeightLo", 100 * g[1], "{:.0f}"); put(f"Gain{tag}EsevenEeightHi", 100 * g[2], "{:.0f}")
    best = min((k for k in T if k in ("E1", "E2", "E3", "E4", "E5")), key=lambda k: T[k]["heldout"])
    g = boot_gain(heldout(root, "E7"), heldout(root, best)); put(f"Gain{tag}EsevenBest", 100 * g[0], "{:.0f}"); put(f"Best{tag}", best, "{}")
    g = boot_gain(heldout(root, "E6amort"), heldout(root, "E7")); put(f"Gain{tag}SixOverSeven", 100 * g[0], "{:.0f}"); put(f"Gain{tag}SixOverSevenLo", 100 * g[1], "{:.0f}"); put(f"Gain{tag}SixOverSevenHi", 100 * g[2], "{:.0f}")
    g = boot_gain(per_scene(root, "E5", "test_id"), per_scene(root, "E4", "test_id")); put(f"Gain{tag}FiveFour", 100 * g[0], "{:.1f}"); put(f"Gain{tag}FiveFourLo", 100 * g[1], "{:.1f}"); put(f"Gain{tag}FiveFourHi", 100 * g[2], "{:.1f}")
    for k in T:
        put(f"Err{tag}{k.replace('E', 'E').replace('1','one').replace('2','two').replace('3','three').replace('4','four').replace('5','five').replace('6','six').replace('7','seven').replace('8','eight')}Id", T[k]["test_id"])

# ---------- main table (Strike-2) and scene-3 table
def table(T, cap, label, cols=("test_id", "test_mu_lo", "test_heavy", "test_g", "heldout", "coll_ok", "psnr", "lpips")):
    name = {"E1": "E1 positions", "E2": "E2 RGB", "E3": "E3 3DGS attr.", "E4": "E4 4DGS field", "E5": "E5 learned slots", "E8": "E8 no physics (matched)",
            "E7": "E7 MOSAIC", "E6amort": "E6 simulator, amortized $\\hat\\theta$", "E6refined": "E6 simulator, MJX-refined", "E6dfo44": "E6 simulator, random search (44 evals)"}
    best = {c: (min if c not in ("coll_ok", "psnr") else max)(T[k][c] for k in T if T[k].get(c) is not None) for c in cols}
    L = ["\\begin{table*}[t]", f"\\caption{{{cap}}}", f"\\label{{{label}}}", "\\footnotesize", "\\begin{tabular}{@{}lrrrrrrrr@{}}", "\\toprule",
         " & \\multicolumn{5}{c}{Gaussian error (mm) $\\downarrow$} & Coll. $\\uparrow$ & PSNR $\\uparrow$ & LPIPS $\\downarrow$ \\\\", "\\cmidrule(lr){2-6}",
         "Model & ID & low $\\mu$ & heavy & low $g$ & held-out & ID & ID & ID \\\\", "\\midrule"]
    for k in T:
        cells = []
        for c in cols:
            v = T[k].get(c); s = "--" if v is None else (f"{v:.3f}" if c in ("coll_ok", "lpips") else f"{v:.1f}")
            cells.append(f"\\textbf{{{s}}}" if v is not None and abs(v - best[c]) < 1e-9 else s)
        if k.startswith("E6") and not any(r.startswith("E6") for r in L[-1:]):
            pass
        L.append(name.get(k, k) + " & " + " & ".join(cells) + " \\\\")
        if k == "E7":
            L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]; return "\n".join(L)


open("paper_out/tab_main.tex", "w").write(table(S["Two"], "Strike-2 (three bodies), counterfactual prediction. Mean over test scenes of the seed-averaged per-Gaussian error; held-out is the mean of the three shifted splits. Coll.: collision consistency. Image metrics are of gsplat renders and are not evidence of physical accuracy. Rows below the line use no learned dynamics; the MJX-refined and random-search rows are evaluated on the scenes they were run on (200 ID, 100 per shifted split), not on the full splits.", "tab:main"))
open("paper_out/tab_scene3.tex", "w").write(table(S["Three"], "Strike-3 (five bodies, three-link chain and two free boxes), same protocol. RGB models (E2, E3) and MJX refinement were not run on this scene.", "tab:scene3"))

# ---------- physics pathway (experiment B) from extra_bce.json, Strike-2
X = json.load(open("/workspace/slice2/results/extra_bce.json"))
B = {}
for f, r in X["B"].items():
    for sp, rr in r.items():
        for k, v in rr.items():
            B.setdefault(sp, {}).setdefault(k, []).append(v)
rows = [("sim_amort", "E7, simulator input from amortized $\\hat\\theta$ (default)"), ("sim_true", "E7, simulator input from true $\\theta$ (oracle)"),
        ("sim_shuf", "E7, simulator input from another scene's $\\hat\\theta$"), ("no_param_embedding", "E7, parameter embedding removed"),
        ("no_sim_input", "E7, simulator input removed"), ("simulator_alone_amort", "Simulator alone, amortized $\\hat\\theta$ (E6)"), ("simulator_alone_true_params", "Simulator alone, true $\\theta$")]
sps = [s for s in ("test_id", "test_mu_lo", "test_heavy", "test_g", "test_geo") if s in B]
L = ["\\begin{table}[t]", "\\caption{Where E7's accuracy comes from (Strike-2, per-Gaussian error in mm, mean of 3 seeds). Each row changes only the physics pathway's input at test time.}",
     "\\label{tab:pathway}", "\\footnotesize", "\\resizebox{\\columnwidth}{!}{", "\\begin{tabular}{@{}l" + "r" * len(sps) + "@{}}", "\\toprule",
     "Condition & " + " & ".join({"test_id": "ID", "test_mu_lo": "low $\\mu$", "test_heavy": "heavy", "test_g": "low $g$", "test_geo": "big geo."}[s] for s in sps) + " \\\\", "\\midrule"]
for k, lab in rows:
    L.append(lab + " & " + " & ".join(f"{np.mean(B[s][k]):.1f}" if k in B[s] else "--" for s in sps) + " \\\\")
L += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]; open("paper_out/tab_pathway.tex", "w").write("\n".join(L))
for k, nm in (("sim_amort", "PathAmort"), ("sim_true", "PathTrue"), ("sim_shuf", "PathShuf"), ("no_sim_input", "PathNoSim"), ("no_param_embedding", "PathNoEmb"),
              ("simulator_alone_true_params", "PathSimAloneTrue"), ("simulator_alone_amort", "PathSimAloneAmort")):
    put(nm, np.mean(B["test_id"][k]), "{:.2f}" if "Alone" in nm else "{:.1f}")

# ---------- binding (experiment C)
C = {}
for f, r in X["C"].items():
    kind = os.path.basename(f).split("_")[0]
    for sp, rr in r.items():
        for k in ("ari", "A1_A2_separated", "A_B_separated", "gauss_mm"):
            if k in rr:
                C.setdefault(kind, {}).setdefault(sp, {}).setdefault(k, []).append(rr[k])
for kind in ("E5", "E7", "E8"):
    put(f"Ari{kind.replace('5','five').replace('7','seven').replace('8','eight')}", np.mean(C[kind]["test_id"]["ari"]), "{:.2f}")
    put(f"SepAA{kind.replace('5','five').replace('7','seven').replace('8','eight')}", 100 * np.mean(C[kind]["test_id"]["A1_A2_separated"]), "{:.0f}")
    put(f"SepAB{kind.replace('5','five').replace('7','seven').replace('8','eight')}", 100 * np.mean(C[kind]["test_id"]["A_B_separated"]), "{:.0f}")
geo = {kind: np.mean(C[kind]["test_geo"]["gauss_mm"]) for kind in C if "test_geo" in C[kind]}; S["geo"] = geo
for kind, v in geo.items():
    put("Geo" + kind.replace("1", "one").replace("2", "two").replace("3", "three").replace("4", "four").replace("5", "five").replace("7", "seven").replace("8", "eight"), v)

# ---------- atlas (experiment E) and S6/S7
E = X["E"]; ev = lambda k: [v[k] for f, v in E.items() if "/E7_" in f]
put("SteerContact", np.mean([abs(v["collision_rate_under_steering"]["contact_dir_+3"] - v["collision_rate_under_steering"]["base"]) for v in E.values()]) * 100, "{:.1f}")
put("DoseCorrSeven", np.mean(ev("friction_dose_response_corr")), "{:.2f}"); put("DoseShiftPred", np.mean([v["friction_pred_vs_true_shift_mm"][0] for v in E.values()]), "{:.2f}")
put("DoseShiftTrue", np.mean([v["friction_pred_vs_true_shift_mm"][1] for v in E.values()]), "{:.0f}")
G = json.load(open("/workspace/slice2/results/report2.json"))["gates"]
put("CutMu", 100 * G["S6_intervention"]["mu_cut"], "{:.0f}"); put("CutMass", 100 * G["S6_intervention"]["mA1_cut"], "{:.0f}")
put("ProbeRaw", G["S7_atlas"]["raw_r2"], "{:.2f}")
put("ProbeFive", np.mean([v["r2"] for k, v in G["S7_atlas"]["per_run"].items() if "E5" in k]), "{:.2f}"); put("ProbeSeven", np.mean([v["r2"] for k, v in G["S7_atlas"]["per_run"].items() if "E7" in k]), "{:.2f}")
put("RankOneMax", 100 * max(abs(v["rank1_cut"]) for v in G["S7_atlas"]["per_run"].values()), "{:.2f}"); put("PatchMax", 100 * max(abs(v["patch_cut"]) for v in G["S7_atlas"]["per_run"].values()), "{:.1f}")
put("ARIgate", G["S1_structure"]["ari"], "{:.2f}")
put("VisGain", 100 * G["S3_visual"]["gain"], "{:.1f}"); put("VisLo", 100 * G["S3_visual"]["lo"], "{:.1f}"); put("VisHi", 100 * G["S3_visual"]["hi"], "{:.1f}")
put("MuAmortErr", G["S4_inference"]["mu_err_amort"], "{:.3f}"); put("MuRefErr", G["S4_inference"]["mu_err_refined"], "{:.3f}")

# ---------- simulator gradients (experiment D)
D = json.load(open("/workspace/slice2/results/gradcheck.json"))
for sp, nm in (("test_id", "Id"), ("test_mu_lo", "Mu"), ("test_heavy", "Heavy"), ("test_g", "G")):
    put("Gap" + nm, D["gap_rms_mm"][sp], "{:.1f}"); put("GapPninety" + nm, D["gap_p90_mm"][sp], "{:.0f}"); put("GapFive" + nm, 100 * D["gap_frac_under_5mm"][sp], "{:.0f}")
put("UsableFrames", D["usable_frames_mean"], "{:.1f}")
put("ADFDmedianMu", D["ad_vs_fd_rel_err_median"][0], "{:.0e}")
dfo = {}
for line in open("/workspace/slice2/logs/dfo.log"):
    if " dfo " in line and "CPU fit" in line:
        p = line.split(); dfo[(p[0], p[2])] = float(p[5])
S["dfo"] = {f"{a}/{b}": v for (a, b), v in dfo.items()}

# ---------- identifiability, both scenes
for sc, tag in (("2", "Two"), ("3", "Three")):
    fn = f"/workspace/slice2/results/fisher_scene{sc}.json"
    if os.path.exists(fn):
        F = json.load(open(fn)); S[f"fisher{sc}"] = F
    fn = f"/workspace/slice2/results/profile_scene{sc}.json"
    if os.path.exists(fn):
        S[f"profile{sc}"] = json.load(open(fn))
F3 = S.get("fisher3")
if F3:
    for i, n in enumerate(F3["names"]):
        put(f"FishThreeShift{n.replace('mu','Mu').replace('mA','Ma').replace('mB','Mb').replace('mC','Mc').replace('dh','D')}", F3["rms_shift_mm_per_10pct"][i], "{:.2f}")
    put("FishThreeMCnohit", F3["crb_median_nohit"][3], "{:.2f}"); put("FishThreeMChit", F3["crb_median_hit"][3], "{:.3f}")
P3 = S.get("profile3")
if P3:
    put("ProfThreeFlatMC", 100 * P3["flat_frac"][3], "{:.0f}"); put("ProfThreeFlatMB", 100 * P3["flat_frac"][2], "{:.0f}")

if os.path.exists("figs/fig_interv.json"):                                                  # numbers shown in the interventions figure
    J = json.load(open("figs/fig_interv.json")); put("IntervMu", J["mu"], "{:.2f}"); put("IntervNewMu", J["new_mu"], "{:.2f}")
    for k, nm in (("before", "IntervBefore"), ("steer", "IntervSteer"), ("path", "IntervPath")):
        put(nm, J["err_mm"][k], "{:.1f}")
with open("paper_out/numbers_auto.tex", "w") as f:
    f.write("% generated by paper_numbers.py from results/ -- do not edit\n")
    for k, v in sorted(N.items()):
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
json.dump(S, open("paper_out/summary.json", "w"), indent=1, default=float)
print(json.dumps(N, indent=0))
