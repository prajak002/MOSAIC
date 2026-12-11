"""Amortized parameter estimates from E6net.  Train scenes use the cross-fitted fold models (each scene is scored by the model
that did not train on it); val/test use the full model.  -> data/{split}_amort.npz with phy (N,5) real values and idx."""
import sys, numpy as np, torch
from model2 import Data, make, predict, phy_denorm
dev = f"cuda:{sys.argv[1]}"; seed = 0
def load(tag):
    m = make("E6net").to(dev); m.load_state_dict(torch.load(f"runs/E6net_s{seed}{tag}.pt", map_location=dev)); return m
for sp in ("train", "val", "test_id", "test_mu_lo", "test_heavy", "test_g"):
    d = Data(f"data/{sp}.npz", dev); idx = torch.arange(d.n, device=dev)
    if sp == "train":
        z = np.zeros((d.n, 5), np.float32)
        for f in (0, 1):
            sel = idx[idx % 2 == f]; z[sel.cpu().numpy()] = predict(load(f"_f{f}"), d, sel)["phy"]
    else:
        z = predict(load(""), d, idx)["phy"]
    P = phy_denorm(z); np.savez(f"data/{sp}_amort.npz", phy=P, idx=np.arange(d.n))
    err = np.abs(np.log(P) - np.log(d.raw["phy"][:, :5])).mean(0); print(sp, "mean |log err| mu mA1 mA2 mB dh:", np.round(err, 3), flush=True)
