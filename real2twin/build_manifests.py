"""P0: build versioned per-trial manifests and run the P0 gate checks.   python build_manifests.py  (on the GPU box)
Outputs: manifests/{physics101,idpp_friction_real}.jsonl, manifests/physion_probe.json, manifests/P0_report.json"""
import os, sys, json, glob, hashlib, tarfile, zipfile, platform, subprocess, urllib.request as u, multiprocessing as mp
import numpy as np
from r2t import physics101, idpp, physion, schema

ROOT = "/workspace/real2twin"; DATA = f"{ROOT}/data"; MAN = f"{ROOT}/manifests"; os.makedirs(MAN, exist_ok=True); os.makedirs(DATA, exist_ok=True)
SEED = 20261210


def code_hash():
    h = hashlib.sha256()
    for f in sorted(glob.glob(f"{ROOT}/r2t/*.py")) + [__file__]:
        h.update(open(f, "rb").read())
    return h.hexdigest()[:16]


def env():
    import h5py, mujoco
    return dict(python=platform.python_version(), numpy=np.__version__, h5py=h5py.__version__, mujoco=mujoco.__version__, code_sha=code_hash(), seed=SEED,
                ffmpeg=subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True).stdout.split("\n")[0])


def ser(t):
    v = lambda x: None if x is None else {"value": x.value, "source": x.source, "note": x.note}
    return dict(dataset=t.dataset, trial_id=t.trial_id, split=t.split, real=t.real, fps=t.fps, n_frames=t.n_frames, views=t.views, files=t.files,
                settings={k: v(x) for k, x in t.settings.items()}, provenance=t.provenance, has_calibration=t.K is not None, has_3d_state=t.positions is not None,
                objects=[dict(oid=o.oid, name=o.name, role=o.role, **{k: v(getattr(o, k)) for k in ("mass", "volume", "static_friction", "dynamic_friction", "restitution")}) for o in t.objects])


def split_by_object(objs, seed=SEED):
    """Held-out objects: per material class, ~20% test, ~10% val, rest train.  Deterministic."""
    rng = np.random.default_rng(seed); out = {}
    by = {}
    for o in sorted(objs):
        by.setdefault(o.rsplit("_", 1)[0], []).append(o)
    for c, L in sorted(by.items()):
        L = list(rng.permutation(L)); n = len(L); nt = max(1, round(0.2 * n)); nv = 1 if n >= 4 else 0
        for i, o in enumerate(L):
            out[o] = "test" if i < nt else "val" if i < nt + nv else "train"
    return out


def _load101(e):
    return ser(physics101.load(e, P101, MASS, VOL))


def do_physics101(rep):
    global P101, MASS, VOL
    tar = f"{ROOT}/audit/phys101_v1.0.tar"; P101 = f"{DATA}/phys101"
    if not os.path.exists(P101):
        with tarfile.open(tar) as tf:
            tf.extractall(DATA)
    MASS, VOL = physics101.read_table(f"{P101}/objects/mass"), physics101.read_table(f"{P101}/objects/vol")
    E = physics101.index(P101)
    with mp.Pool(48) as pool:
        rows = pool.map(_load101, E, chunksize=8)
    sp = split_by_object(sorted({r["objects"][0]["name"] for r in rows}))
    for r in rows:
        r["split"] = sp[r["objects"][0]["name"]]; r["split_rule"] = "held-out objects per material class (seeded)"
    with open(f"{MAN}/physics101.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    nf = {}
    for r in rows:
        m = json.loads(r["provenance"]["video_meta"]); nf[r["trial_id"]] = {v: x[2] for v, x in m.items() if x} or {"none": 0}
    spread = np.array([max(d.values()) - min(d.values()) for d in nf.values()])
    by_s = {}
    for r in rows:
        by_s[r["trial_id"].split("/")[0]] = by_s.get(r["trial_id"].split("/")[0], 0) + 1
    objs_missing = sorted({r["objects"][0]["name"] for r in rows} - set(MASS)); table_unused = sorted(set(MASS) - {r["objects"][0]["name"] for r in rows})
    rep["physics101"] = dict(trials=len(rows), per_scenario=by_s, five_views=int(sum(len(r["views"]) == 5 for r in rows)),
                             trials_with_missing_or_unreadable_views=[r["trial_id"] + " " + r["provenance"]["missing_views"] for r in rows if len(r["views"]) < 5][:50], objects=len(sp),
                             objects_without_mass=objs_missing, mass_table_entries_without_videos=table_unused,
                             trials_without_mass=int(sum(r["objects"][0]["mass"] is None for r in rows)), split_counts={s: sum(r["split"] == s for r in rows) for s in ("train", "val", "test")},
                             frame_count_spread_across_views=dict(median=float(np.median(spread)), p95=float(np.percentile(spread, 95)), max=int(spread.max())),
                             gate=dict(all_trials_found=len(rows) == 3038, all_have_mass=not objs_missing, note="objects without a mass entry keep mass=None; name mismatches are reported, not remapped"))


def do_idpp(rep):
    rows = []
    for sp in ("train", "test"):
        z = glob.glob(f"{ROOT}/audit/idpp/video_zips/friction_absolute/*abs_{sp}.zip")[0]; d = f"{DATA}/idpp/{sp}"
        if not os.path.exists(d):
            zipfile.ZipFile(z).extractall(d)
        sub = glob.glob(f"{d}/*/bounce_analysis_results.json")[0]
        rows += [ser(t) for t in idpp.load_split(os.path.dirname(sub), sp)]
    with open(f"{MAN}/idpp_friction_real.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    obj = {s: sorted({r["objects"][0]["name"] for r in rows if r["split"] == s}) for s in ("train", "test")}
    mu = [r["objects"][0]["dynamic_friction"]["value"] for r in rows]
    rep["idpp"] = dict(clips=len(rows), per_split={s: sum(r["split"] == s for r in rows) for s in ("train", "test")}, objects=obj, mu_range=[min(mu), max(mu)],
                       gate=dict(no_object_overlap=not set(obj["train"]) & set(obj["test"]), mu_in_paper_range=0.1 <= min(mu) and max(mu) <= 0.55))


def do_physion(rep):
    """Verify the object/physics mapping rule and the camera convention on the first trial of every scenario (streamed)."""
    B = "https://physics-benchmarking-neurips2021-dataset.s3.amazonaws.com/"; out = {}; os.makedirs(f"{DATA}/physion_probe", exist_ok=True)
    for sc in ("Dominoes", "Support", "Collide", "Contain", "Drop", "Roll", "Link", "Drape"):
        fn = f"{DATA}/physion_probe/{sc}.hdf5"
        try:
            if not os.path.exists(fn):
                r = u.urlopen(u.Request(B + f"{sc}_testing_HDF5s.tar.gz", headers={"User-Agent": "research"}), timeout=600); tf = tarfile.open(fileobj=r, mode="r|gz")
                for m in tf:
                    if m.name.endswith(".hdf5"):
                        open(fn, "wb").write(tf.extractfile(m).read()); break
            t = physion.load(fn)
            out[sc] = dict(trial=t.trial_id, n_frames=t.n_frames, n_objects=len(t.objects), with_physics=sum(o.mass is not None for o in t.objects),
                           roles=[o.role for o in t.objects], mapping_rule="ok", reproj_px_by_object=physion.reproj_by_object(fn))
        except AssertionError as e:
            out[sc] = f"MAPPING RULE VIOLATED {e}"
        except Exception as e:
            import traceback; out[sc] = f"ERR {type(e).__name__} {e} @ {traceback.format_exc().splitlines()[-3].strip()}"
        print("physion", sc, out[sc], flush=True)
    rep["physion_probe"] = out
    rep["physion_probe_gate"] = all(isinstance(v, dict) for v in out.values())


if __name__ == "__main__":
    rep = {"env": env()}
    for f in (do_physics101, do_idpp, do_physion):
        try:
            f(rep); print(f.__name__, "done", flush=True)
        except Exception as e:
            import traceback; traceback.print_exc(); rep[f.__name__] = f"FAILED {e}"
    json.dump(rep, open(f"{MAN}/P0_report.json", "w"), indent=1, default=str)
