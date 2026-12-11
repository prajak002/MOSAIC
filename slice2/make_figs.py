"""Paper figures from results/ (run on the GPU box in /workspace/slice2).  -> figs/*.pdf|png
  teaser.png       gsplat renders: truth vs E4 (4DGS) / E5 (slots) / E8 (no physics) / E7 (MOSAIC) on held-out scenes
  errors.pdf       per-Gaussian error per model and split (Strike-2), bootstrap CIs over scenes
  ident.pdf        Cramer-Rao bound per parameter vs observation length, with amortized / refined errors
  atlas.pdf        intervention error cuts and probe R^2"""
import os, json, glob, numpy as np, torch, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import gs2
from model2 import Data, make, predict, TI
from gs2 import local_gaussians, world, render, NG
os.makedirs("figs", exist_ok=True); dev = "cuda:0"; rng = np.random.default_rng(0)
plt.rcParams.update({"font.size": 7.5, "font.family": "serif", "font.serif": ["Linux Libertine O", "DejaVu Serif"], "mathtext.fontset": "stix",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#6b7280", "axes.linewidth": 0.6,
                     "xtick.color": "#6b7280", "ytick.color": "#6b7280", "axes.labelcolor": "#1d2430", "axes.titleweight": "bold",
                     "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#eceef1", "grid.linewidth": 0.6, "axes.axisbelow": True, "pdf.fonttype": 42})
ORDER = ("E1", "E2", "E3", "E4", "E5", "E8", "E7"); SPL = ("test_id", "test_mu_lo", "test_heavy", "test_g"); SPN = ("ID", "low $\\mu$", "heavy", "low $g$")
COLS = {"E1": "#c3c8d0", "E2": "#aab1bb", "E3": "#9099a5", "E4": "#8b6fc9", "E5": "#b9a7df", "E8": "#e07b39", "E7": "#0f9d8a", "E6amort": "#1d4ed8", "E6refined": "#1e3a8a"}


def teaser(sp="test_heavy", n=3, frames=(0, 8, 16, 24)):
    d = Data(f"data/{sp}.npz", dev, f"data/{sp}_sim_amort.npz"); Dr = d.raw; cand = np.where(Dr["hit_c"])[0][:n]; idx = torch.tensor(cand, device=dev)
    mu, half, zb = local_gaussians(d.geo[idx]); Tg, Tq = world(mu, zb, d.pc[idx]); rows = [("truth", Tg)]
    for k in ("E4", "E5", "E8", "E7"):
        m = make(k).to(dev); m.load_state_dict(torch.load(f"runs/{k}_s0.pt", map_location=dev)); P = predict(m, d, idx)
        g = torch.tensor(P["g"], device=dev); rows.append((k, torch.cat([g, Tg[..., 2:]], -1)))
    gs2.W = gs2.H = 160                                                                       # high-res renders only after the models ran at 64 px
    T = len(TI); hh = half[:, None].expand(-1, T, -1, -1).flatten(0, 1); tip = d.tc[idx].flatten(0, 1)
    fig, ax = plt.subplots(len(rows), n * len(frames), figsize=(7.0, 7.0 / (n * len(frames)) * len(rows) * 1.05))
    q0 = world(mu, zb, d.pc[idx][:, :1].expand(-1, T, -1, -1))[1]
    for r, (name, G) in enumerate(rows):
        q = Tq if name == "truth" else q0
        with torch.no_grad():
            img = render(G.flatten(0, 1), q.flatten(0, 1), hh, tip).clamp(0, 1); img = img.view(n, T, *img.shape[1:]).cpu().numpy()
        for s in range(n):
            for j, f in enumerate(frames):
                a = ax[r, s * len(frames) + j]; a.imshow(img[s, f]); a.set_xticks([]); a.set_yticks([])
                for sp_ in a.spines.values():
                    sp_.set_visible(False)
                if r == 0:
                    a.set_title(f"t={f / 25 * 3:.1f}s", fontsize=6)
                if s == 0 and j == 0:
                    a.set_ylabel({"truth": "truth", "E4": "4DGS", "E5": "slots", "E8": "no physics", "E7": "MOSAIC"}[name], fontsize=7)
    plt.subplots_adjust(wspace=0.02, hspace=0.04); plt.savefig("figs/teaser.png", dpi=300, bbox_inches="tight"); plt.close(); gs2.W = gs2.H = 64


def per_scene(k, sp):
    fs = sorted(glob.glob(f"results/eval_{k}_s*.npz")); return np.mean([np.load(f)[f"{sp}/gauss_mm"] for f in fs], 0)


def errors():
    fig, ax = plt.subplots(1, 4, figsize=(7.0, 1.7), sharey=False)
    for i, sp in enumerate(SPL):
        ks = [k for k in ORDER if glob.glob(f"results/eval_{k}_s*.npz")]; vals = [per_scene(k, sp) for k in ks]
        if os.path.exists("results/eval_E6amort.npz"):
            ks.append("E6amort"); vals.append(np.load("results/eval_E6amort.npz")[f"{sp}/gauss_mm"])
        mu_ = [v.mean() for v in vals]; ci = [np.percentile(v[rng.integers(0, len(v), (2000, len(v)))].mean(1), [2.5, 97.5]) for v in vals]
        ax[i].bar(range(len(ks)), mu_, color=[COLS[k] for k in ks], yerr=np.abs(np.array(ci).T - np.array(mu_)), capsize=1.5, linewidth=0)
        ax[i].set_xticks(range(len(ks))); ax[i].set_xticklabels([k.replace("amort", "") for k in ks], rotation=90, fontsize=6); ax[i].set_title(SPN[i])
    ax[0].set_ylabel("per-Gaussian error (mm)"); plt.tight_layout(); plt.savefig("figs/errors.pdf"); plt.close()


def ident():
    if not os.path.exists("results/fisher_scene2.json"):
        return
    F = json.load(open("results/fisher_scene2.json")); names = ["$\\mu$", "$m_{A1}$", "$m_{A2}$", "$m_B$", "$d$"]
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 1.8))
    for d, c in zip(("1.0", "1.5", "2.0", "3.0"), plt.cm.Blues(np.linspace(0.4, 1, 4))):
        ax[0].plot(range(5), F["crb_median_by_duration"][d], "o-", color=c, ms=3, label=f"{d}s observed")
    ax[0].plot(range(5), F["prior_sd"], "k--", lw=0.8, label="prior")
    ax[0].set_xticks(range(5)); ax[0].set_xticklabels(names); ax[0].set_ylabel("bound on log-error (sd)"); ax[0].legend(fontsize=6, frameon=False); ax[0].set_yscale("log")
    w = 0.25; x = np.arange(5)
    ax[1].bar(x - w, np.array(F["crb_median_by_duration"]["3.0"]) * np.sqrt(2 / np.pi), w, label="CRB (as median |err|)", color="#34495e")
    for j, (k, c) in enumerate((("amortized", "#8e44ad"), ("refined", "#5e2d79"))):
        if f"{k}_median_abs_log_err" in F:
            ax[1].bar(x + w * j, F[f"{k}_median_abs_log_err"], w, label=k, color=c)
    ax[1].set_xticks(x); ax[1].set_xticklabels(names); ax[1].set_ylabel("median $|\\log$ error$|$"); ax[1].legend(fontsize=6, frameon=False)
    plt.tight_layout(); plt.savefig("figs/ident.pdf"); plt.close()


def atlas():
    if not os.path.exists("results/atlas.json"):
        return
    A = json.load(open("results/atlas.json")); runs = {k: v for k, v in A.items() if k.startswith("runs/")}
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 1.8)); names = ["log_mu", "log_mA1", "log_mA2", "log_mB", "log_dh", "contact"]
    x = np.arange(len(names)); ax[0].bar(x - 0.3, [A["raw_probe_r2"][n] for n in names], 0.2, color="#7f8c8d", label="raw input")
    for j, kind in enumerate(("E5", "E7")):
        rs = [v for k, v in runs.items() if f"/{kind}_" in k]
        if rs:
            ax[0].bar(x - 0.1 + 0.2 * j, [np.mean([r["probe_r2"][n] for r in rs]) for n in names], 0.2, color=COLS[kind], label=kind)
    ax[0].set_xticks(x); ax[0].set_xticklabels(["$\\mu$", "$m_{A1}$", "$m_{A2}$", "$m_B$", "$d$", "contact"]); ax[0].set_ylabel("linear probe $R^2$"); ax[0].legend(fontsize=6, frameon=False)
    labs, vals, cols = [], [], []
    for kind in ("E5", "E7"):
        rs = [v for k, v in runs.items() if f"/{kind}_" in k]
        if rs:
            labs += [f"{kind} rank-1", f"{kind} patch"]; vals += [np.mean([r["rank1_cut"] for r in rs]), np.mean([r["patch_cut"] for r in rs])]; cols += [COLS[kind]] * 2
    rs = [v for k, v in runs.items() if "/E7_" in k]
    if rs:
        labs += ["E7 params+sim ($\\mu$)", "E7 params+sim ($m$)"]; vals += [np.mean([r["physics_intervention_mu_mm"]["cut"] for r in rs]), np.mean([r["physics_intervention_mA1_mm"]["cut"] for r in rs])]; cols += ["#c0392b"] * 2
    ax[1].barh(range(len(labs)), vals, color=cols); ax[1].set_yticks(range(len(labs))); ax[1].set_yticklabels(labs, fontsize=6); ax[1].axvline(0.3, color="k", lw=0.6, ls="--")
    ax[1].set_xlabel("error cut vs. no intervention"); plt.tight_layout(); plt.savefig("figs/atlas.pdf"); plt.close()


if __name__ == "__main__":
    for f in (errors, ident, atlas, teaser):
        try:
            f(); print("ok", f.__name__, flush=True)
        except Exception as e:
            import traceback; traceback.print_exc(); print("FAILED", f.__name__, e, flush=True)
