"""P1: hand-written push-and-slide model (no rotation).  The box moves along the push direction when the tip's front
reaches the box's back face; afterwards it slides with constant deceleration a = mu*g.  a is fitted per scene to the
factual track by grid search, then reused for the counterfactual action.  Vectorised over scenes x grid."""
import numpy as np

AS = np.exp(np.linspace(np.log(0.2), np.log(30.0), 160)); R_TIP = 0.035; DT = 0.004; T = 3.0


def push_slide(par, act, a):
    """par (N,9), act (N,3), a (N,K) -> displacement along push dir u(t) at 25 Hz: (N,K,75)."""
    bx, by, yaw, sx, sy = par[:, 0], par[:, 1], par[:, 2], par[:, 3], par[:, 4]; th, v, off = act[:, 0], act[:, 1], act[:, 2]
    rel = th - yaw; e = np.abs(sx * np.cos(rel)) + np.abs(sy * np.sin(rel))          # half extent of box along push dir
    s0 = -(np.maximum(sx, sy) * 1.5 + 0.06)                                           # tip start (along dir, from box centre)
    N, K = a.shape; u = np.zeros((N, K)); w = np.zeros((N, K)); out = []; n = int(T / DT); every = int(round(0.04 / DT))
    for k in range(n):
        t = k * DT; s = s0 + np.clip((t - 0.6) * v, 0, 0.10); vt = np.where((t > 0.6) & ((t - 0.6) * v < 0.10), v, 0.0)
        front = (s + R_TIP)[:, None]
        w_free = np.maximum(w - a * DT, 0.0); u_free = u + w_free * DT               # box sliding on its own
        push = front + e[:, None] > u_free                                             # tip would overlap the box: it pushes
        w = np.where(push, np.broadcast_to(vt[:, None], w.shape), w_free)
        u = np.where(push, front + e[:, None], u_free)
        if k % every == 0:
            out.append(u.copy())
    return np.stack(out, -1)[..., :75]


def to_pose(par, act, u):
    th = act[:, 0]; d = np.stack([np.cos(th), np.sin(th)], -1)
    xy = par[:, None, :2] + u[:, :, None] * d[:, None]; yaw = np.broadcast_to(par[:, None, 2:3], xy.shape[:2] + (1,))
    return np.concatenate([xy, yaw], -1).astype(np.float32)


def fit_and_predict(D):
    par, af, ac, box_f = D["par"], D["act_f"], D["act_c"], D["box_f"]; N = len(par)
    U = push_slide(par, af, np.tile(AS, (N, 1)))                                          # (N,K,75)
    d = np.stack([np.cos(af[:, 0]), np.sin(af[:, 0])], -1)
    pred = par[:, None, None, :2] + U[..., None] * d[:, None, None]                     # (N,K,75,2)
    err = ((pred - box_f[:, None, :, :2]) ** 2).mean((2, 3)); a_hat = AS[err.argmin(1)]
    u_c = push_slide(par, ac, a_hat[:, None])[:, 0]
    return to_pose(par, ac, u_c), a_hat
