"""Optional Gaussian splat preview for the demo sets (prototype, NOT part of the evaluation).

Three steps, run in this order on a GPU machine (Kaggle T4). They are separate because gsplat's example
trainer installs an old 'pycolmap' that replaces the one `prepare` needs.

  python splat/train_splat.py pack    --only SET1,SET2   # laptop: splat_upload.zip for a Kaggle dataset
  python splat/train_splat.py prepare --only SET1,SET2   # pycolmap 4.x: COLMAP dataset per demo set
  python splat/train_splat.py train   --gsplat-dir gsplat # gsplat v1.5.3 examples/simple_trainer.py
  python splat/train_splat.py export                      # compressed .ply files, sizes, splats.zip

prepare  copies the demo photos unchanged into <work>/<set>/images/ and reconstructs them with the SAME
         settings as src/sfm_triage/recon.py (SIFT, 2000 features, exhaustive matching, incremental
         mapping, CPU), but keeps the COLMAP model in <work>/<set>/sparse/0 (recon.py deletes it).
         The poses therefore belong to exactly these images. It also writes <set>.json: the
         centre / scale / rotation that makes the scene upright and unit-sized, computed like the
         point-cloud viewer's tidy_cloud, so the splat is shown the same way up as the point cloud.
train    runs gsplat's own trainer once per set. Flag spellings are read from its --help first and the
         run stops if one is missing: nothing is guessed. World normalisation is OFF so <set>.json
         stays valid in the trained splat's coordinates.
export   reads the final point_cloud_*.ply (only if training finished) and writes it twice with gsplat's
         own compressed .ply writer (the SuperSplat format, which Spark reads), with no coordinate change:
         <set>.ply with base colour only (~16 bytes per gaussian: the file the app loads and git keeps)
         and <set>.sh3.ply with view-dependent colour (~61 bytes per gaussian, not committed).
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WORK = Path("/kaggle/working/splat_work") if Path("/kaggle/working").exists() else ROOT / "splat_work"
DEFAULT_OUT = Path("/kaggle/working/splats") if Path("/kaggle/working").exists() else ROOT / "demo" / "splats"
MAX_FEATURES = 2000           # same as recon.run_reconstruction's default
SIZE_LIMIT_MB = 20


def _sets(demo_dir: Path, only: str) -> list[tuple[str, Path]]:
    manifest = json.loads((demo_dir / "manifest.json").read_text(encoding="utf-8"))
    wanted = [s for s in only.split(",") if s] if only else [e["id"] for e in manifest]
    by_id = {e["id"]: e for e in manifest}
    missing = [s for s in wanted if s not in by_id]
    if missing:
        raise SystemExit(f"not in demo/manifest.json: {missing}")
    out = []
    for s in wanted:
        rel = Path(by_id[s]["folder"])
        folder = demo_dir.parent / rel if rel.parts[0].lower() == demo_dir.name.lower() else demo_dir / rel
        out.append((s, folder))
    return out


# ---------------- prepare ----------------
def display_transform(points_xyz, cam_rotations, keep: float = 0.95) -> dict:
    """Same maths as sfm_triage.recon.tidy_cloud, returned as a transform instead of moved points:
    viewer position = rotation @ (scale * (p - centre))."""
    import numpy as np
    sys.path.insert(0, str(ROOT / "src"))
    from sfm_triage.recon import _rotation_to_y

    pts = np.asarray(points_xyz, dtype=np.float64)
    centre = np.median(pts, axis=0)
    dist = np.linalg.norm(pts - centre, axis=1)
    pts = pts[dist <= np.quantile(dist, keep)]
    centre = np.median(pts, axis=0)
    radius = float(np.linalg.norm(pts - centre, axis=1).max())
    rot = np.eye(3)
    if len(cam_rotations):
        up = (-np.asarray(cam_rotations).transpose(0, 2, 1)[:, :, 1]).mean(axis=0)   # image 'up' in the world
        if np.linalg.norm(up) > 1e-6:
            rot = _rotation_to_y(up / np.linalg.norm(up))
    return {"centre": centre.round(6).tolist(), "scale": round(1.0 / radius, 6) if radius > 1e-9 else 1.0,
            "rotation": rot.round(6).tolist()}


def prepare(a):
    import numpy as np
    import pycolmap

    a.work.mkdir(parents=True, exist_ok=True)
    a.out.mkdir(parents=True, exist_ok=True)
    for set_id, folder in _sets(a.demo_dir, a.only):
        t0 = time.time()
        d = a.work / set_id
        if d.exists():
            shutil.rmtree(d)
        img_dir, sparse0, mapping = d / "images", d / "sparse" / "0", d / "mapping"
        img_dir.mkdir(parents=True)
        photos = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        for p in photos:
            shutil.copy2(p, img_dir / p.name)                    # the exact files the app shows, unchanged
        db = d / "database.db"
        opts = pycolmap.FeatureExtractionOptions()
        opts.use_gpu = False                                     # same as recon.py
        opts.sift.max_num_features = MAX_FEATURES
        pycolmap.extract_features(db, img_dir, extraction_options=opts)
        pycolmap.match_exhaustive(db)
        mapping.mkdir()
        maps = pycolmap.incremental_mapping(db, img_dir, mapping)
        if not maps:
            print(f"{set_id}: reconstruction failed, skipped")
            continue
        best = max(maps.values(), key=lambda r: r.num_reg_images())
        sparse0.mkdir(parents=True)
        best.write(str(sparse0))
        shutil.rmtree(mapping)

        rots = []
        for im in best.images.values():
            cfw = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
            rots.append(np.asarray(cfw.rotation.matrix()))
        xyz = np.array([p.xyz for p in best.points3D.values()])
        info = display_transform(xyz, np.array(rots))
        info.update(set_id=set_id, registered=int(best.num_reg_images()), total=len(photos),
                    points3D=int(best.num_points3D()), note="prototype, not evaluated")
        (a.out / f"{set_id}.json").write_text(json.dumps(info, indent=2))
        print(f"{set_id}: registered {info['registered']}/{len(photos)}, {info['points3D']} points, "
              f"{time.time() - t0:.0f}s -> {d}")


# ---------------- train ----------------
def _flags(help_text: str) -> dict:
    """Map each option we need to the exact spelling in this gsplat version's --help (tyro)."""
    def opt(name):
        for spelling in (f"--{name}", f"--{name.replace('_', '-')}"):
            if re.search(re.escape(spelling) + r"(?![\w-])", help_text):
                return spelling
        return None

    def boolean(name, value):
        on = opt(name)
        off = opt(f"no_{name}") or opt(f"no-{name}")
        if on is None:
            return None
        if off is not None:                                      # tyro style: --x / --no-x
            return [on] if value else [off]
        return [on, "True" if value else "False"]               # tyro style: --x {True,False}

    need = {n: opt(n) for n in ("data_dir", "data_factor", "result_dir", "steps_scaler")}
    optional = {"eval_steps": opt("eval_steps")}         # only used for sets with few placed photos
    bools = {"disable_viewer": boolean("disable_viewer", True), "save_ply": boolean("save_ply", True),
             "normalize_world_space": boolean("normalize_world_space", False)}
    missing = [k for k, v in {**need, **bools}.items() if v is None]
    if missing:
        raise SystemExit(f"simple_trainer.py --help has no option for {missing}; not guessing. "
                         f"Check the gsplat version (expected v1.5.3).")
    return {**need, **bools, **optional}


def train(a):
    examples = a.gsplat_dir / "examples"
    trainer = examples / "simple_trainer.py"
    if not trainer.exists():
        raise SystemExit(f"{trainer} not found: clone gsplat at tag v1.5.3 first")
    # examples/datasets has no __init__.py, so an installed package named 'datasets' (Hugging Face, preinstalled
    # on Kaggle) wins the import. An empty __init__.py makes the trainer's own folder win.
    (examples / "datasets" / "__init__.py").touch(exist_ok=True)
    # one GPU, as in gsplat's own example command (Kaggle can show two T4s; the trainer would split across them)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0")}
    help_run = subprocess.run([sys.executable, str(trainer), "default", "--help"], cwd=examples,
                              capture_output=True, text=True, env=env)
    help_text = help_run.stdout
    if help_run.returncode != 0:
        raise SystemExit("simple_trainer.py --help failed (an import is probably missing):\n"
                         + "\n".join(help_run.stderr.splitlines()[-15:]))
    f = _flags(help_text)
    print("flags found in --help:", f)
    if a.check_only:
        return
    sets = [s for s, _ in _sets(a.demo_dir, a.only)]
    for set_id in sets:
        data = a.work / set_id
        if not (data / "sparse" / "0").exists():
            print(f"{set_id}: no sparse/0 (run prepare first), skipped")
            continue
        result = data / "result"
        shutil.rmtree(result, ignore_errors=True)            # never mix files from an earlier, failed run
        cmd = [sys.executable, str(trainer), "default",
               f["data_dir"], str(data), f["data_factor"], "1", f["result_dir"], str(result),
               f["steps_scaler"], str(a.steps_scaler),
               *f["disable_viewer"], *f["save_ply"], *f["normalize_world_space"]]
        # gsplat's evaluation step also renders a preview video along cameras[5:-5]; with fewer than 12 placed
        # photos that leaves under 2 cameras and the curve fit crashes. Skip evaluation for those sets.
        meta = a.out / f"{set_id}.json"
        registered = json.loads(meta.read_text()).get("registered", 99) if meta.exists() else 99
        if registered < 12:
            if not f.get("eval_steps"):
                print(f"{set_id}: only {registered} placed photos and no eval option in --help, skipped")
                continue
            cmd += [f["eval_steps"], "999999"]
            print(f"{set_id}: {registered} placed photos -> evaluation and its preview video skipped")
        print(f"\n=== {set_id}\n{' '.join(cmd)}")
        t0 = time.time()
        log = data / "train.log"
        with open(log, "w") as fh:
            code = subprocess.run(cmd, cwd=examples, stdout=fh, stderr=subprocess.STDOUT, env=env).returncode
        if code == 0:
            (result / "TRAINED_OK").write_text(f"{(time.time() - t0) / 60:.1f} min\n")
        tail = log.read_text(errors="replace").splitlines()[-15:]
        print("\n".join(tail))
        print(f"{set_id}: {'OK' if code == 0 else f'FAILED (exit {code})'} in {(time.time() - t0) / 60:.1f} min; "
              f"full log {log}")


# ---------------- export ----------------
def read_gsplat_ply(path: Path) -> dict:
    """The plain .ply gsplat's trainer writes (x y z, f_dc_*, f_rest_*, opacity, scale_*, rot_*; float32),
    read back by property NAME into the tensors gsplat.export_splats takes."""
    import numpy as np
    import torch

    with open(path, "rb") as fh:
        header = []
        while True:
            line = fh.readline().decode("ascii").strip()
            header.append(line)
            if line == "end_header":
                break
        if "format binary_little_endian 1.0" not in header:
            raise SystemExit(f"{path}: not a binary little-endian .ply")
        n = next(int(h.split()[-1]) for h in header if h.startswith("element vertex"))
        props = [h.split()[-1] for h in header if h.startswith("property float")]
        if len(props) != sum(h.startswith("property") for h in header):
            raise SystemExit(f"{path}: expected float properties only")
        data = np.frombuffer(fh.read(n * len(props) * 4), dtype="<f4").reshape(n, len(props))
    col = {p: i for i, p in enumerate(props)}

    def cols(prefix):
        names = sorted((p for p in props if p.startswith(prefix)), key=lambda p: int(p.rsplit("_", 1)[1]))
        return torch.from_numpy(data[:, [col[p] for p in names]].copy())

    rest = cols("f_rest_")                                    # stored channel by channel: index c*K + k
    k = rest.shape[1] // 3
    return {"means": torch.from_numpy(data[:, [col["x"], col["y"], col["z"]]].copy()),
            "scales": cols("scale_"), "quats": cols("rot_"),
            "opacities": torch.from_numpy(data[:, col["opacity"]].copy()),
            "sh0": cols("f_dc_").unsqueeze(1),                # (N, 1, 3)
            "shN": rest.reshape(n, 3, k).permute(0, 2, 1).contiguous()}   # (N, K, 3)


def write_compressed(splats: dict, dst: Path, view_dependent: bool) -> None:
    """gsplat's own compressed .ply (SuperSplat format, read by Spark). Without view-dependent colour the
    empty 'element sh' line is left out of the header, as SuperSplat itself does (it has no data anyway)."""
    from gsplat import export_splats

    shN = splats["shN"] if view_dependent else splats["shN"][:, :0, :]
    data = export_splats(splats["means"], splats["scales"], splats["quats"], splats["opacities"],
                         splats["sh0"], shN, format="ply_compressed")
    if not view_dependent:
        head, _, body = data.partition(b"end_header\n")
        head = b"\n".join(line for line in head.split(b"\n") if not line.startswith(b"element sh "))
        data = head + b"end_header\n" + body
    dst.write_bytes(data)


def export(a):
    """Two compressed versions per set: <set>.ply (base colour, small: the one the app loads and git keeps)
    and <set>.sh3.ply (with view-dependent colour, bigger, not committed). The raw training .ply stays in
    <work> (about 250 MB, too big to download or commit)."""
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for set_id, _ in _sets(a.demo_dir, a.only):
        plys = list((a.work / set_id / "result" / "ply").glob("point_cloud_*.ply"))
        if not plys or not (a.work / set_id / "result" / "TRAINED_OK").exists():
            print(f"{set_id}: training did not finish, skipped (a half-trained .ply is never exported)")
            continue
        last = max(plys, key=lambda p: int(re.findall(r"\d+", p.stem)[-1]))
        splats = read_gsplat_ply(last)
        base, full = a.out / f"{set_id}.ply", a.out / f"{set_id}.sh3.ply"
        write_compressed(splats, base, view_dependent=False)
        write_compressed(splats, full, view_dependent=True)
        row = {"set": set_id, "gaussians": int(splats["means"].shape[0]), "raw_MB": last.stat().st_size / 2**20,
               "base_MB": base.stat().st_size / 2**20, "full_MB": full.stat().st_size / 2**20}
        stats = sorted((a.work / set_id / "result" / "stats").glob("val_step*.json"))
        if stats:
            row["val"] = json.loads(stats[-1].read_text())
        meta = a.out / f"{set_id}.json"
        if meta.exists():
            info = json.loads(meta.read_text())
            info.update(gaussians=row["gaussians"], trained_ply=last.name, val=row.get("val"),
                        files={"base_colour": base.name, "full_colour": full.name})
            meta.write_text(json.dumps(info, indent=2))
        rows.append(row)

    print(f"\n{'set':62s} {'gaussians':>10s} {'raw MB':>8s} {'base MB':>8s} {'full MB':>8s}")
    for r in rows:
        flag = "" if r["base_MB"] < SIZE_LIMIT_MB else f"  <-- base file over {SIZE_LIMIT_MB} MB"
        print(f"{r['set']:62s} {r['gaussians']:10d} {r['raw_MB']:8.1f} {r['base_MB']:8.1f} {r['full_MB']:8.1f}{flag}")
        if r.get("val"):
            print(f"{'':62s} held-out views: {r['val']}")
    zip_path = shutil.make_archive(str(a.out), "zip", root_dir=a.out)
    print(f"\nzipped -> {zip_path} ({Path(zip_path).stat().st_size / 2**20:.0f} MB). Unzip into demo/splats/; "
          f"git keeps <set>.ply and <set>.json, not <set>.sh3.ply")


def pack(a):
    """On your laptop: one zip with just what Kaggle needs (demo sets, manifest, src/sfm_triage, this script)."""
    import zipfile
    zip_path = ROOT / "splat_upload.zip"
    sets = _sets(a.demo_dir, a.only)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(a.demo_dir / "manifest.json", "demo/manifest.json")
        for set_id, folder in sets:
            for p in sorted(folder.iterdir()):
                if p.is_file():
                    z.write(p, f"demo/{folder.relative_to(a.demo_dir).as_posix()}/{p.name}")
        for p in sorted((ROOT / "src" / "sfm_triage").rglob("*.py")):
            z.write(p, p.relative_to(ROOT).as_posix())
        z.write(Path(__file__), "splat/train_splat.py")
    print(f"{zip_path}: {zip_path.stat().st_size / 2**20:.1f} MB, {len(sets)} demo sets -> upload as a Kaggle dataset")


def main():
    ap = argparse.ArgumentParser(prog="splat/train_splat.py")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("pack", "prepare", "train", "export"):
        s = sub.add_parser(name)
        s.add_argument("--demo-dir", type=Path, default=ROOT / "demo")
        s.add_argument("--work", type=Path, default=DEFAULT_WORK)
        s.add_argument("--out", type=Path, default=DEFAULT_OUT)
        s.add_argument("--only", default="", help="comma list of demo set ids (default: all demo sets)")
    t = sub.choices["train"]
    t.add_argument("--gsplat-dir", type=Path, default=Path("gsplat"))
    t.add_argument("--steps-scaler", type=float, default=0.25, help="0.25 = 7,500 of gsplat's 30,000 steps")
    t.add_argument("--check-only", action="store_true", help="only print the flags read from --help")
    a = ap.parse_args()
    {"pack": pack, "prepare": prepare, "train": train, "export": export}[a.cmd](a)


if __name__ == "__main__":
    main()
