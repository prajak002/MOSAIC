"""Diagnostic (not a gate): does a force-vs-motion clock lag explain the Gate 0 sign failures?
For each saved joint npz, shift tau by L in [-0.4, 0.4] s and refit tau = I qdd + b qd + fc tanh(qd/0.02) + c on tool-driven
samples; report R^2 and (I, b) at lag 0 and at the best lag."""
import glob, json, os, numpy as np
OUT = os.environ.get("GATE0_OUT", "/workspace/mosaic3d/gate0")
res = {}
for f in sorted(glob.glob(f"{OUT}/*_j_*.npz")):
    z = np.load(f); td = z["cls"] == "tool_driven"; dt = np.median(np.diff(z["t"]))
    if td.sum() < 20: continue
    rows = []
    for L in range(-40, 41, 2):
        tau = np.roll(z["tau"], -L); m = td.copy()
        if L > 0: m[-L:] = False
        if L < 0: m[:-L] = False
        X = np.c_[z["qdd"][m], z["qd"][m], np.tanh(z["qd"][m] / 0.02), np.ones(m.sum())]; cf = np.linalg.lstsq(X, tau[m], rcond=None)[0]
        r2 = 1 - ((tau[m] - X @ cf) ** 2).sum() / ((tau[m] - tau[m].mean()) ** 2).sum(); rows.append((L * dt, r2, cf[0], cf[1]))
    rows = np.array(rows); b = rows[rows[:, 1].argmax()]; z0 = rows[len(rows) // 2]
    k = os.path.basename(f)[:-4]; res[k] = dict(r2_0=z0[1], I_0=z0[2], b_0=z0[3], lag_best=b[0], r2_best=b[1], I_best=b[2], b_best=b[3])
    print(f"{k:22s} lag0: r2={z0[1]:.2f} I={z0[2]:+.4f} b={z0[3]:+.3f} | best lag {b[0]:+.2f}s r2={b[1]:.2f} I={b[2]:+.4f} b={b[3]:+.3f}")
json.dump(res, open(f"{OUT}/../diag_lag.json", "w"), indent=1)
