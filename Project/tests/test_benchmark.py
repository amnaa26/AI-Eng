import csv

import cv2
import numpy as np
import pytest

from conftest import make_scene
from sfm_triage.benchmark import (VARIANT_CAUSE, build_manifest, materialize, outcome_label, pick_contiguous,
                                  pick_spread)
from sfm_triage.metrics import accuracy_report, angle_deg, detect_convention, load_gt, load_gt_centers
from sfm_triage.quality import blur_score, brightness


def rot_y(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


@pytest.fixture(scope="module")
def data_root(tmp_path_factory):
    """Mini dataset with the IMC layout: train/<dataset>/<image> + train_labels.csv with fake poses."""
    root = tmp_path_factory.mktemp("imc")
    rows = []
    for d, (ds, sc, seed) in enumerate([("dsA", "sceneA", 1), ("dsB", "sceneB", 2)]):
        (root / "train" / ds).mkdir(parents=True)
        for i, (_, im) in enumerate(make_scene(12, seed=seed, H=500, W=700)):
            name = f"{sc}_{i:02d}.png"
            cv2.imwrite(str(root / "train" / ds / name), im)
            R = rot_y(i * 6.0)
            t = -R @ np.array([i * 0.3, 0, 0])
            rows.append([ds, sc, name, ";".join(f"{x:.9f}" for x in R.flatten()), ";".join(f"{x:.9f}" for x in t)])
    rows.append(["dsA", "outliers", "o1.png", ";".join(["nan"] * 9), ";".join(["nan"] * 3)])
    with open(root / "train_labels.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "scene", "image", "rotation_matrix", "translation_vector"])
        w.writerows(rows)
    return root


def test_load_gt_skips_nan_rows(data_root):
    gt = load_gt(data_root / "train_labels.csv")
    assert ("dsA", "outliers") not in gt and len(gt[("dsA", "sceneA")]) == 12


def test_manifest_variants_split_and_labels(data_root):
    rows = build_manifest(data_root / "train_labels.csv", k=6, max_scenes=2, held_out_frac=0.5)
    assert len(rows) == 2 * len(VARIANT_CAUSE)
    assert {r["split"] for r in rows} == {"dev", "held_out"}
    for scene in ("sceneA", "sceneB"):          # all variants of one scene share one split
        assert len({r["split"] for r in rows if r["scene"] == scene}) == 1
    assert all(r["cause"] == VARIANT_CAUSE[r["variant"]] for r in rows)
    assert len({r["id"] for r in rows}) == len(rows)
    for r in rows:                               # every set has k images with unique names
        assert len(r["images"]) == 6 and len({s["name"] for s in r["images"]}) == 6


def test_foreign_and_duplicate_sets(data_root):
    rows = {r["variant"]: r for r in build_manifest(data_root / "train_labels.csv", k=6, max_scenes=1)}
    foreign = rows["foreign"]["images"]
    assert sum(s["gt"] is None for s in foreign) == 2 and all(s["src"][0] != rows["foreign"]["dataset"]
                                                             for s in foreign if s["gt"] is None)
    dup = rows["duplicates"]["images"]
    assert sum(s["name"].startswith("dup_") for s in dup) == 3


def test_spread_is_wider_than_contiguous(data_root):
    gt = load_gt(data_root / "train_labels.csv")[("dsA", "sceneA")]
    C = load_gt_centers(data_root / "train_labels.csv")[("dsA", "sceneA")]
    near, far = pick_contiguous(gt, C, 5, "sceneA_00.png"), pick_spread(gt, C, 5, "sceneA_00.png")
    span = lambda ns: max(angle_deg(gt[a] @ gt[b].T) for a in ns for b in ns)
    assert span(far) > span(near)


def test_materialize_damages_pixels_and_is_deterministic(data_root):
    rows = {r["variant"]: r for r in build_manifest(data_root / "train_labels.csv", k=6, max_scenes=1)}
    clean = materialize(rows["clean"], data_root)
    blurred = materialize(rows["blur"], data_root)
    dark = materialize(rows["dark"], data_root)
    assert blur_score(blurred[0][1]) < blur_score(clean[0][1]) / 10
    assert brightness(dark[0][1]) < 25
    assert np.array_equal(dark[0][1], materialize(rows["dark"], data_root)[0][1])


def test_pairwise_accuracy_ignores_global_rotation():
    gt = {f"i{k}": rot_y(k * 7.0) for k in range(6)}
    G = rot_y(40.0)
    pred = {n: R @ G for n, R in gt.items()}          # same geometry, different world frame
    rep = accuracy_report(pred, gt, 6)
    assert rep["rot_err_median"] < 1e-3 and rep["accurate_fraction"] == 1.0


def test_pairwise_accuracy_counts_bad_and_missing():
    gt = {f"i{k}": rot_y(k * 7.0) for k in range(6)}
    pred = {n: R for n, R in gt.items() if n != "i5"}      # one image not registered
    pred["i0"] = rot_y(90.0)                                 # one badly wrong
    rep = accuracy_report(pred, gt, 6)
    assert rep["accurate"] < 5 and rep["accurate_fraction"] < 1.0


def test_convention_detection():
    gt = {f"i{k}": rot_y(k * 7.0) @ rot_y(k * k * 1.3) for k in range(8)}   # non-trivial rotations
    assert detect_convention([(dict(gt), gt)]) is True
    assert detect_convention([({n: R.T for n, R in gt.items()}, gt)]) is False


def test_outcome_label_thresholds():
    assert [outcome_label(x) for x in (1.0, 0.8, 0.79, 0.4, 0.39, 0.0)] == \
        ["good", "good", "borderline", "borderline", "failing", "failing"]


@pytest.mark.slow
def test_run_row_end_to_end(data_root, tmp_path):
    from sfm_triage.benchmark import run_row
    row = [r for r in build_manifest(data_root / "train_labels.csv", k=6, max_scenes=1) if r["variant"] == "clean"][0]
    res = run_row(row, data_root, load_gt(data_root / "train_labels.csv"), cache_dir=str(tmp_path / "c"),
                  work_dir=str(tmp_path / "w"), max_side=600, max_features=1500)
    assert res["recon"]["status"] == "ok" and res["n_images"] == 6 and res["outcome"] in ("good", "borderline", "failing")


@pytest.mark.slow
def test_demo_export_then_cache_hit(data_root, tmp_path):
    """The demo reconstruction must be found in the cache when the app loads the demo folder."""
    import json
    from types import SimpleNamespace as NS
    from sfm_triage.benchmark import cmd_build, cmd_demo
    from sfm_triage.imageio import load_images
    from sfm_triage.recon import run_reconstruction
    man, res = tmp_path / "m.jsonl", tmp_path / "r.jsonl"
    cmd_build(NS(data=str(data_root), k=6, bases=1, max_scenes=1, held_out=0.5, seed=0, world_from_cam=False,
                 variants="clean,blur_partial", manifest=str(man)))
    rows = [json.loads(l) for l in man.read_text().splitlines()]
    res.write_text("".join(json.dumps({"id": r["id"], "variant": r["variant"], "outcome": "good"}) + "\n" for r in rows))
    demo = tmp_path / "demo"
    cmd_demo(NS(data=str(data_root), manifest=str(man), out=str(res), demo_dir=str(demo), n_scenes=1,
                variants="clean", max_side=600, max_features=1500, work=str(tmp_path / "w")))
    entries = json.loads((demo / "manifest.json").read_text())
    assert len(entries) == 1 and entries[0]["recon_status"] == "ok"
    again = run_reconstruction(load_images(demo / entries[0]["folder"], 600), work_dir=tmp_path / "w2",
                               max_features=1500, cache_dir=str(demo / "cache" / "recon"))
    assert again.cached
