"""Extract downloaded Zenodo RBO archives into an RBO_ROOT layout on the laptop (no depth: RGB + CSV + object models only).
  python -I extract_rbo_local.py <zenodo_raw_dir> <rbo_root>
Safe extraction (absolute/.. paths and links rejected); original archives are left untouched."""
import os, sys, glob, shutil, tarfile

raw, root = sys.argv[1], sys.argv[2]
for a in sorted(glob.glob(os.path.join(raw, "*.tar.gz"))):
    dest = os.path.join(root, "seq" if a.endswith("_o.tar.gz") else "objects"); os.makedirs(dest, exist_ok=True)
    n = 0
    with tarfile.open(a, "r:*") as T:
        for m in T:
            if "/camera_depth_registered/" in m.name or "/camera_depth" in m.name:
                continue
            p = os.path.normpath(m.name)
            if os.path.isabs(p) or p.startswith("..") or not (m.isfile() or m.isdir()):
                print("skipped unsafe member", m.name); continue
            T.extract(m, dest); n += m.isfile()
    print(os.path.basename(a), "->", dest, n, "files")
shutil.copy(os.path.join(raw, "interactions_index.csv"), os.path.join(root, "interactions_index.csv"))
