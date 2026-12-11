import time, numpy as np, torch, imageio
from gs2 import local_gaussians, world, render
import gsplat; print("gsplat", gsplat.__version__)
D = np.load("data/val.npz"); dev = "cuda:0"; B = 8
geo = torch.tensor(D["geo"][:B], device=dev); pose = torch.tensor(D["pose_f"][:B], device=dev); tip = torch.tensor(D["tip_f"][:B], device=dev)
mu, half, zb = local_gaussians(geo); m, q = world(mu, zb, pose)
T = pose.shape[1]; hh = half[:, None].expand(-1, T, -1, -1).flatten(0, 1)
t = time.time(); img = render(m.flatten(0, 1), q.flatten(0, 1), hh, tip.flatten(0, 1)); torch.cuda.synchronize(); print("render", img.shape, round(time.time() - t, 3), "s")
t = time.time(); img = render(m.flatten(0, 1), q.flatten(0, 1), hh, tip.flatten(0, 1)); torch.cuda.synchronize(); print("render 2nd", round(time.time() - t, 4), "s for", B * T, "images")
# gradient check: d image / d pose
p2 = pose.clone().requires_grad_(True); m2, q2 = world(mu, zb, p2); im2 = render(m2.flatten(0, 1), q2.flatten(0, 1), hh, tip.flatten(0, 1)); im2.mean().backward(); print("pose grad norm", float(p2.grad.norm()))
fr = (img.view(B, T, 64, 64, 3)[:, ::6].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
grid = np.concatenate([np.concatenate(list(f), 1) for f in fr[:4]], 0); imageio.imwrite("gs_check.png", np.kron(grid, np.ones((3, 3, 1), np.uint8)))
