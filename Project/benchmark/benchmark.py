"""Benchmark: damaged variants of real scenes, with ground truth.

  python -m sfm_triage.benchmark check   --data DATA     # verify the pose convention on clean scenes (do this first)
  python -m sfm_triage.benchmark build   --data DATA     # write benchmark/manifest.jsonl
  python -m sfm_triage.benchmark run     --data DATA     # run COLMAP on every variant, write benchmark/results.jsonl
  python -m sfm_triage.benchmark summary                 # table of outcomes per variant
  python -m sfm_triage.benchmark demo    --data DATA     # export a few demo sets + precomputed reconstructions

DATA is the folder that holds train_labels.csv and train/<dataset>/<image> (IMC 2025 training data).

Two different labels per set, and they are NOT the same thing:
  cause   = what we did to the photos (known from construction)
  outcome = what the reconstruction actually achieved (measured, good / borderline / failing)
A set can be damaged and still reconstruct, so the outcome is always measured, never assumed.

Scenes are split into dev and held_out BY SCENE. Tune thresholds and prompts on dev only.
"""
import argparse
import json
import math
import random
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from .imageio import Image
from .metrics import accuracy_report, angle_deg, detect_convention, load_gt, load_gt_centers
from .recon import load_poses, run_reconstruction

VARIANT_CAUSE = {"clean": "none", "blur": "blur", "blur_partial": "blur", "dark": "dark", "dark_partial": "dark",
                 "low_overlap": "low_overlap", "duplicates": "duplicates", "foreign": "low_overlap"}
GOOD_FRACTION, BORDERLINE_FRACTION = 0.8, 0.4    # placeholders: fix them on the dev scenes, then freeze


def outcome_label(accurate_fraction: float) -> str:
    return "good" if accurate_fraction >= GOOD_FRACTION else "borderline" if accurate_fraction >= BORDERLINE_FRACTION else "failing"


# ---------------- choosing images with ground-truth poses ----------------
def _distance_fn(R: dict, C: dict):
    names = list(C)
    extent = max(float(np.linalg.norm(np.ptp(np.array([C[n] for n in names]), axis=0))), 1e-6)

    def d(a, b):
        return angle_deg(R[a] @ R[b].T) / 45.0 + float(np.linalg.norm(C[a] - C[b])) / extent
    return d


def pick_contiguous(R, C, k, seed_name):
    """The seed image and its k-1 nearest neighbours in pose: a well-overlapping group."""
    d = _distance_fn(R, C)
    return sorted(R, key=lambda n: d(seed_name, n))[:k]


def pick_spread(R, C, k, seed_name):
    """Farthest-point sampling: k images as far apart as possible: very little overlap."""
    d = _distance_fn(R, C)
    chosen = [seed_name]
    while len(chosen) < k:
        chosen.append(max((n for n in R if n not in chosen), key=lambda n: min(d(n, c) for c in chosen)))
    return chosen


# ---------------- manifest ----------------
def build_manifest(labels_csv, k=16, bases_per_scene=1, max_scenes=12, held_out_frac=0.4, seed=0,
                   cam_from_world=True, variants=None) -> list[dict]:
    rng = random.Random(seed)
    gtR = load_gt(labels_csv)
    gtC = load_gt_centers(labels_csv, cam_from_world)
    eligible = defaultdict(list)
    for (ds, sc), imgs in sorted(gtR.items()):
        if sc != "outliers" and len(imgs) >= int(1.5 * k):
            eligible[ds].append((ds, sc))
    order, queues = sorted(eligible), {d: list(v) for d, v in eligible.items()}
    rng.shuffle(order)
    scenes = []
    while len(scenes) < max_scenes and any(queues.values()):      # round-robin over datasets
        for ds in order:
            if queues[ds] and len(scenes) < max_scenes:
                scenes.append(queues[ds].pop(0))
    shuffled = scenes[:]
    rng.shuffle(shuffled)
    held_out = set(shuffled[:math.ceil(held_out_frac * len(shuffled))])

    rows = []
    for key in scenes:
        ds, sc = key
        R, C = gtR[key], gtC[key]
        for b in range(bases_per_scene):
            seed_name = rng.choice(sorted(R))
            base = pick_contiguous(R, C, k, seed_name)
            spread = pick_spread(R, C, k, seed_name)
            other = [kk for kk in gtR if kk[0] != ds and kk[1] != "outliers"]
            fkey = rng.choice(other) if other else None
            n_foreign = max(1, k // 3)

            def spec(name, op="none", dup=False, src_key=key):
                nm = ("dup_" + name) if dup else name if src_key == key else f"{src_key[0]}__{name}"
                has_gt = src_key == key
                return {"name": nm, "src": [src_key[0], name], "gt": name if has_gt else None, "op": op}

            partial = rng.sample(base, max(1, int(0.35 * k)))
            sets = {
                "clean": [spec(n) for n in base],
                "blur": [spec(n, "blur") for n in base],
                "blur_partial": [spec(n, "blur" if n in partial else "none") for n in base],
                "dark": [spec(n, "dark") for n in base],
                "dark_partial": [spec(n, "dark" if n in partial else "none") for n in base],
                "low_overlap": [spec(n) for n in spread],
                "duplicates": [spec(n) for n in base[:k - k // 2]] + [spec(n, dup=True) for n in base[:k // 2]],
            }
            if fkey:
                strays = rng.sample(sorted(gtR[fkey]), n_foreign)
                sets["foreign"] = [spec(n) for n in base[:k - n_foreign]] + [spec(n, src_key=fkey) for n in strays]
            for variant, images in sets.items():
                if variants and variant not in variants:
                    continue
                rows.append({"id": f"{ds}__{sc}__b{b}__{variant}", "split": "held_out" if key in held_out else "dev",
                             "dataset": ds, "scene": sc, "variant": variant, "cause": VARIANT_CAUSE[variant],
                             "images": images})
    return rows


# ---------------- loading and damaging images ----------------
def _apply(im, op, name):
    if op == "blur":
        return cv2.GaussianBlur(im, (0, 0), sigmaX=max(2.0, 0.01 * max(im.shape[:2])))
    if op == "dark":
        noise = np.random.default_rng(zlib.crc32(name.encode())).normal(0, 1.5, im.shape)
        return np.clip(im.astype(np.float32) * 0.06 + noise, 0, 255).astype(np.uint8)
    return im


def materialize(row: dict, data_root, max_side=800) -> list[Image]:
    """Rebuild the exact image list of a manifest row (deterministic: same row, same pixels)."""
    out = []
    for s in row["images"]:
        im = cv2.imread(str(Path(data_root) / "train" / s["src"][0] / s["src"][1]))
        if im is None:
            raise FileNotFoundError(f"missing image {s['src']}")
        sc = max_side / max(im.shape[:2])
        if sc < 1:
            im = cv2.resize(im, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        out.append((s["name"], _apply(im, s["op"], s["name"])))
    return out


# ---------------- running ----------------
def run_row(row, data_root, gtR, cache_dir="cache/recon", work_dir="work", max_side=800, max_features=2000,
            cam_from_world=True) -> dict:
    images = materialize(row, data_root, max_side)
    rec = run_reconstruction(images, work_dir=work_dir, max_features=max_features, cache_dir=cache_dir)
    gt = {s["name"]: gtR[(row["dataset"], row["scene"])][s["gt"]] for s in row["images"] if s["gt"]}
    acc = {"rot_err_median": None, "accurate": 0, "accurate_fraction": 0.0}
    if rec.status == "ok" and rec.cloud_file:
        acc = accuracy_report(load_poses(rec.cloud_file), gt, len(images), gt_is_cam_from_world=cam_from_world)
    return {"id": row["id"], "split": row["split"], "variant": row["variant"], "cause": row["cause"],
            "n_images": len(images), "recon": rec.model_dump(exclude={"cloud_file"}), **acc,
            "outcome": outcome_label(acc["accurate_fraction"])}


def read_jsonl(path):
    p = Path(path)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def cmd_check(a):
    gtR = load_gt(Path(a.data) / "train_labels.csv")
    rows = build_manifest(Path(a.data) / "train_labels.csv", k=a.k, max_scenes=a.n_scenes, variants=["clean"])
    samples = []
    for row in rows:
        images = materialize(row, a.data, a.max_side)
        rec = run_reconstruction(images, work_dir=a.work, cache_dir=a.cache, max_features=a.max_features)
        if rec.status != "ok":
            print(f"{row['id']}: reconstruction {rec.status}")
            continue
        gt = {s["name"]: gtR[(row["dataset"], row["scene"])][s["gt"]] for s in row["images"] if s["gt"]}
        samples.append((load_poses(rec.cloud_file), gt))
        print(f"{row['id']}: registered {rec.registered}/{rec.total}")
    verdict = detect_convention(samples)
    print({True: "RESULT: labels behave as camera-from-world (default, nothing to change)",
           False: "RESULT: labels look like world-from-camera. Re-run build/run with --world-from-cam",
           None: "RESULT: no usable reconstructions, cannot decide"}[verdict])


def cmd_build(a):
    rows = build_manifest(Path(a.data) / "train_labels.csv", k=a.k, bases_per_scene=a.bases, max_scenes=a.max_scenes,
                          held_out_frac=a.held_out, seed=a.seed, cam_from_world=not a.world_from_cam,
                          variants=a.variants.split(",") if a.variants else None)
    Path(a.manifest).parent.mkdir(parents=True, exist_ok=True)
    Path(a.manifest).write_text("".join(json.dumps(r) + "\n" for r in rows))
    c = Counter((r["split"]) for r in rows)
    print(f"wrote {len(rows)} sets to {a.manifest}: {dict(c)}; scenes: {sorted({(r['dataset'], r['scene']) for r in rows})}")


def cmd_run(a):
    rows = read_jsonl(a.manifest)
    if a.split != "any":
        rows = [r for r in rows if r["split"] == a.split]
    done = {r["id"] for r in read_jsonl(a.out)}
    todo = [r for r in rows if r["id"] not in done][: a.limit or None]
    gtR = load_gt(Path(a.data) / "train_labels.csv")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    for n, row in enumerate(todo, 1):
        res = run_row(row, a.data, gtR, a.cache, a.work, a.max_side, a.max_features, not a.world_from_cam)
        with open(a.out, "a") as f:             # saved after every set: a crash loses one set, not all
            f.write(json.dumps(res) + "\n")
        print(f"[{n}/{len(todo)}] {res['id']}: outcome={res['outcome']} accurate={res['accurate']}/{res['n_images']} "
              f"registered={res['recon']['registered']} {res['recon']['seconds']}s")


def cmd_summary(a):
    res = read_jsonl(a.out)
    table = defaultdict(Counter)
    for r in res:
        table[r["variant"]][r["outcome"]] += 1
    print(f"{len(res)} results")
    bad = sorted({r["id"].rsplit("__", 1)[0] for r in res if r["variant"] == "clean"} - clean_ok_bases(res))
    if bad:
        print(f"scenes whose CLEAN set does not reconstruct well (leave out of the evaluation): {bad}")
    print(f"{'variant':14s} good borderline failing")
    for v in VARIANT_CAUSE:
        c = table.get(v, Counter())
        print(f"{v:14s} {c['good']:4d} {c['borderline']:10d} {c['failing']:7d}")


def clean_ok_bases(results) -> set:
    """Base sets (scene + seed) whose CLEAN variant reconstructs well. Only these can show what a damage does."""
    return {r["id"].rsplit("__", 1)[0] for r in results if r["variant"] == "clean" and r["outcome"] == "good"}


FRIENDLY = {"clean": "Good capture", "blur": "All photos blurry", "blur_partial": "Some photos blurry",
            "dark": "All photos too dark", "dark_partial": "Some photos too dark", "low_overlap": "Not enough overlap",
            "duplicates": "Many duplicate photos", "foreign": "Unrelated photos mixed in"}


def cmd_demo(a):
    """Write demo sets as ordinary image folders AND run the reconstruction on exactly those files.

    The reconstruction cache is keyed by the pixels and names of the images, so when the web app later loads
    the same folder it finds the saved result at once (a 'cached' reconstruction, no waiting).
    Copy the whole output folder into your repo: demo/sets/..., demo/cache/recon/..., demo/manifest.json
    """
    from .imageio import load_images
    rows = read_jsonl(a.manifest)
    results = {r["id"]: r for r in read_jsonl(a.out)}
    ok = clean_ok_bases(list(results.values()))
    wanted = a.variants.split(",")
    bases = []
    for r in rows:
        base = r["id"].rsplit("__", 1)[0]
        if base in ok and base not in bases:
            bases.append(base)
    bases = bases[: a.n_scenes]
    out = Path(a.demo_dir)
    entries = []
    for row in rows:
        if row["id"].rsplit("__", 1)[0] not in bases or row["variant"] not in wanted:
            continue
        folder = out / "sets" / row["id"]
        folder.mkdir(parents=True, exist_ok=True)
        for name, im in materialize(row, a.data, a.max_side):
            cv2.imwrite(str(folder / (Path(name).stem + ".jpg")), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
        imgs = load_images(folder, a.max_side)               # exactly what the web app will load
        rec = run_reconstruction(imgs, work_dir=a.work, max_features=a.max_features, cache_dir=str(out / "cache" / "recon"))
        measured = results.get(row["id"], {}).get("outcome")
        entries.append({"id": row["id"], "title": FRIENDLY[row["variant"]], "scene": f"{row['dataset']}/{row['scene']}",
                        "variant": row["variant"], "cause": row["cause"], "measured_outcome": measured,
                        "n_images": len(imgs), "recon_status": rec.status, "registered": rec.registered,
                        "folder": f"sets/{row['id']}"})
        print(f"{row['id']}: {rec.status} registered {rec.registered}/{len(imgs)} (benchmark outcome: {measured})")
    (out / "manifest.json").write_text(json.dumps(entries, indent=2))
    print(f"wrote {len(entries)} demo sets to {out}")


def main():
    ap = argparse.ArgumentParser(prog="sfm_triage.benchmark")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("check", "build", "run", "summary", "demo"):
        s = sub.add_parser(name)
        s.add_argument("--data", default=".")
        s.add_argument("--manifest", default="benchmark/manifest.jsonl")
        s.add_argument("--out", default="benchmark/results.jsonl")
        s.add_argument("--cache", default="cache/recon")
        s.add_argument("--work", default="work")
        s.add_argument("--k", type=int, default=16, help="images per set")
        s.add_argument("--max-side", type=int, default=800)
        s.add_argument("--max-features", type=int, default=2000)
        s.add_argument("--world-from-cam", action="store_true")
    sub.choices["check"].add_argument("--n-scenes", type=int, default=3)
    b = sub.choices["build"]
    b.add_argument("--bases", type=int, default=1, help="base sets per scene")
    b.add_argument("--max-scenes", type=int, default=12)
    b.add_argument("--held-out", type=float, default=0.4)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--variants", default="", help="comma list, default all")
    dm = sub.choices["demo"]
    dm.add_argument("--demo-dir", default="demo")
    dm.add_argument("--n-scenes", type=int, default=2)
    dm.add_argument("--variants", default="clean,blur_partial,low_overlap,foreign")
    r = sub.choices["run"]
    r.add_argument("--split", choices=["any", "dev", "held_out"], default="any")
    r.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    {"check": cmd_check, "build": cmd_build, "run": cmd_run, "summary": cmd_summary, "demo": cmd_demo}[a.cmd](a)


if __name__ == "__main__":
    main()
