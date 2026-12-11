"""Inputs for extra_bce.py: amortized estimates on test_geo, parameter files for oracle (true) and shuffled simulator inputs."""
import sys, numpy as np, torch
from model2 import Data, make, predict, phy_denorm
dev = f"cuda:{sys.argv[1]}"; m = make("E6net").to(dev); m.load_state_dict(torch.load("runs/E6net_s0.pt", map_location=dev))
d = Data("data/test_geo.npz", dev); np.savez("data/test_geo_amort.npz", phy=phy_denorm(predict(m, d, torch.arange(d.n, device=dev))["phy"]), idx=np.arange(d.n))
for sp in ("test_id", "test_mu_lo", "test_heavy", "test_g", "test_geo"):
    D = np.load(f"data/{sp}.npz"); A = np.load(f"data/{sp}_amort.npz")["phy"]; n = len(A)
    np.savez(f"data/{sp}_true.npz", phy=D["phy"][:, :5], idx=np.arange(n))
    np.savez(f"data/{sp}_shuf.npz", phy=A[np.random.default_rng(0).permutation(n)], idx=np.arange(n))
print("ok")
