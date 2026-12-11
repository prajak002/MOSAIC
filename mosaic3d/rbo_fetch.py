"""Stream RBO archives without storing them; depth text maps (6 MB each, metres, 'nan' = missing) become uint16 PNG in mm
(0 = missing; lossless at 1 mm, Xtion depth resolution is coarser). Also converts already-extracted sequences in place.
  python -m mosaic3d.rbo_fetch convert            # existing seq/*/camera_depth_registered/*.txt -> camera_depth_mm/*.png
  python -m mosaic3d.rbo_fetch fetch name.tar.gz  # stream one archive from Zenodo (stdin=curl) into seq/ or objects/
"""
import os, sys, io, glob, tarfile, numpy as np
from PIL import Image
from multiprocessing import Pool
ROOT = os.environ.get("RBO_ROOT", "/workspace/rbo")


def to_png(txt_bytes, out):
    a = np.array(txt_bytes.split(), dtype=np.float32).reshape(480, 640)
    mm = np.where(np.isfinite(a) & (a > 0), np.round(a * 1000), 0).clip(0, 65535).astype(np.uint16)
    os.makedirs(os.path.dirname(out), exist_ok=True); Image.fromarray(mm).save(out)


def conv_file(f):
    out = f.replace("/camera_depth_registered/", "/camera_depth_mm/")[:-4] + ".png"
    try:
        to_png(open(f, "rb").read(), out); os.remove(f); return 1
    except Exception as e:
        return f"{f}: {e}"


def convert():
    fs = sorted(glob.glob(f"{ROOT}/seq/*/camera_depth_registered/*.txt"))
    with Pool(32) as p:
        r = p.map(conv_file, fs, chunksize=16)
    bad = [x for x in r if x != 1]; print("converted", len(fs) - len(bad), "failed", len(bad), bad[:5])
    for d in glob.glob(f"{ROOT}/seq/*/camera_depth_registered"):
        if not os.listdir(d):
            os.rmdir(d)


def fetch(name):
    dest = f"{ROOT}/seq" if name.endswith("_o.tar.gz") else f"{ROOT}/objects"
    mode = "r|*"                                                                   # auto-detect: Zenodo's tripod.tar is actually gzip
    n = nd = 0
    with tarfile.open(fileobj=sys.stdin.buffer, mode=mode) as T:
        for m in T:
            if not m.isfile():
                if m.isdir():
                    os.makedirs(os.path.join(dest, m.name), exist_ok=True)
                continue
            data = T.extractfile(m).read(); out = os.path.join(dest, m.name)
            if "/camera_depth_registered/" in m.name and m.name.endswith(".txt"):
                to_png(data, out.replace("/camera_depth_registered/", "/camera_depth_mm/")[:-4] + ".png"); nd += 1
            else:
                os.makedirs(os.path.dirname(out), exist_ok=True); open(out, "wb").write(data); n += 1
    print(name, "files", n, "depth", nd)


if __name__ == "__main__":
    convert() if sys.argv[1] == "convert" else fetch(sys.argv[2])
