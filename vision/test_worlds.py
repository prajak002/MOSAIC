import sys, numpy as np, time
from PIL import Image
import worlds, core
W, H = 640, 360; out = []
cases = [("driving", lambda: worlds.driving(0.9)), ("driving_wet", lambda: worlds.driving(0.35)), ("manip", lambda: worlds.manipulation(0.4)), ("manip_lo", lambda: worlds.manipulation(0.1)),
         ("everyday", lambda: worlds.everyday(0.25)), ("everyday_hi", lambda: worlds.everyday(0.8)), ("door", lambda: worlds.door(0.4)), ("door_hi", lambda: worlds.door(4.0)), ("h1", lambda: worlds.humanoid(180)), ("h1_big", lambda: worlds.humanoid(450))]
only = sys.argv[1:] 
for name, f in cases:
    if only and name not in only: continue
    t0 = time.time()
    try:
        w = f(); fr = core.simulate(w, W, H, ("rgb", "seg", "gauss"))
    except Exception as e:
        import traceback; traceback.print_exc(); print("FAIL", name, e); continue
    idx = [0, len(fr) // 2, len(fr) - 1]; rows = [np.concatenate([fr[i][k] for i in idx], 1) for k in ("rgb", "seg", "gauss")]
    Image.fromarray(np.concatenate(rows, 0)).resize((960, 540)).save(f"test_{name}.jpg", quality=88)
    fw = {k: np.round(v, 3).tolist() for k, v in fr[-1]["world"].items()}; nc = max(len(x["contacts"]) for x in fr)
    print(name, f"{time.time() - t0:.1f}s frames {len(fr)} final {fw} max contacts {nc}", flush=True)
