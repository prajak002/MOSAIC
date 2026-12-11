"""Fig. 2 (motivation) from REAL RBO Gate 0 diagnostics. Reads only existing result files; no new experiment."""
import json, sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = sys.argv[1]  # path to mosaic3d/results
fk = json.load(open(f"{R}/diag_fk.json")); lag = json.load(open(f"{R}/diag_lag.json"))
fk = [f for f in fk if f.get("dataset_q") and f.get("refit_q")]
a = np.array([f["dataset_q"]["pos_mm"] for f in fk]); b = np.array([f["refit_q"]["pos_mm"] for f in fk])
v = [x for x in lag.values() if isinstance(x, dict) and "b_0" in x and "r2_0" in x]
bv = np.array([x["b_0"] for x in v]); r2 = np.array([x["r2_0"] for x in v])
ink, mute, c = "#222222", "#8a8a8a", "#2a6fb0"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": mute, "axes.labelcolor": ink, "xtick.color": mute, "ytick.color": mute})
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
m = max(a.max(), b.max()) * 1.05
ax[0].plot([0, m], [0, m], color=mute, lw=1, ls="--", zorder=1)
ax[0].scatter(a, b, s=12, color=c, edgecolor="white", lw=0.6, zorder=2)
ax[0].set(xlabel="FK marker error, dataset joint q (mm)", ylabel="FK marker error, per-frame refit q (mm)",
          title=f"(a) Refitting q does not remove error (n={len(a)})", xlim=(0, m), ylim=(0, m))
ax[1].axvline(0, color=mute, lw=1, ls="--", zorder=1)
ax[1].scatter(bv, r2, s=12, color=c, edgecolor="white", lw=0.6, zorder=2)
ax[1].set(xlabel="identified viscous coefficient b (N·s/m or N·m·s/rad)", ylabel="fit R²",
          title=f"(b) b < 0 in {int((bv<0).sum())}/{len(bv)} joint fits")
for x_ in ax: x_.spines[["top", "right"]].set_visible(False); x_.title.set_color(ink)
fig.text(0.5, -0.02, "Real RBO data, Gate 0 diagnostics (diagnostic only; pre-registered criteria unchanged).", ha="center", color=mute, fontsize=7)
fig.tight_layout(); fig.savefig("figs/fig_motivation.pdf", bbox_inches="tight"); fig.savefig("figs/fig_motivation.png", dpi=200, bbox_inches="tight")
json.dump({"n_fk": len(a), "median_dataset_mm": float(np.median(a)), "median_refit_mm": float(np.median(b)),
           "n_lag_fits": len(bv), "n_b_negative": int((bv < 0).sum()), "median_r2": float(np.median(r2))},
          open("figs/fig_motivation_numbers.json", "w"), indent=1)
print(open("figs/fig_motivation_numbers.json").read())
