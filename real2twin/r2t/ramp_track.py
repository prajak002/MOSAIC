"""Track a sliding object in a Physics 101 ramp clip (Camera_1, side view) by background subtraction.
No learned model: background = per-pixel median of the clip; the object is the largest non-skin foreground blob below the
ramp line / on the table. Output: per-frame centroid (px) or NaN, the clip fps, and a debug mask.
python -m r2t.ramp_track CLIP.mp4  -> prints the track"""
import sys, json, subprocess, numpy as np
from scipy import ndimage as ndi


def frames(path, scale=0.5):
    p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,r_frame_rate", "-of", "json", path], capture_output=True, text=True)
    st = json.loads(p.stdout)["streams"][0]; W, H = int(st["width"] * scale), int(st["height"] * scale); a, b = st["r_frame_rate"].split("/")
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", f"scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3), float(a) / float(b)


def skin(rgb):
    r, g, b = [rgb[..., k].astype(np.float32) for k in range(3)]
    return (r > 95) & (g > 40) & (b > 20) & (r - np.minimum(g, b) > 15) & (r > g) & (r > b) & (np.abs(r - g) > 15)


def track(F, thr=28, min_px=40):
    """object = largest compact foreground blob not touching the image border (the hand always enters from the border)."""
    bg = np.median(F, 0).astype(np.float32); out = []; masks = []; H, W = F.shape[1:3]
    for f in F:
        m = np.abs(f.astype(np.float32) - bg).max(-1) > thr; m = ndi.binary_opening(m, iterations=1); lab, n = ndi.label(m); best = None
        for k, sl in enumerate(ndi.find_objects(lab), 1):
            ys, xs = sl; h, w = ys.stop - ys.start, xs.stop - xs.start; px = int((lab[sl] == k).sum())
            if px < min_px or ys.start <= 1 or xs.start <= 1 or ys.stop >= H - 1 or xs.stop >= W - 1 or px / (h * w) < 0.45 or max(h, w) > 0.12 * W:
                continue
            if best is None or px > best[0]:
                best = (px, k)
        if best is None:
            out.append((np.nan, np.nan, 0)); masks.append(np.zeros_like(m)); continue
        yx = np.argwhere(lab == best[1]); out.append((yx[:, 1].mean(), yx[:, 0].mean(), best[0])); masks.append(lab == best[1])
    return np.array(out), bg, masks

if __name__ == "__main__":
    F, fps = frames(sys.argv[1]); tr, bg, _ = track(F)
    print("fps", fps, "frames", len(F), F.shape)
    for i, (x, y, n) in enumerate(tr):
        print(i, f"{x:7.1f} {y:7.1f} {n:5.0f}")
