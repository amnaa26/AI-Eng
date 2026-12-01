"""Ground truth and pose-accuracy metrics for the benchmark.

We compare PAIRWISE relative rotations (estimated vs ground truth). That needs no alignment between
COLMAP's arbitrary coordinate frame and the dataset's, which is what makes it simple and safe.

Convention: the IMC labels are assumed to be camera-from-world (like COLMAP). `detect_convention` checks
that assumption on real data instead of trusting it.
"""
import csv
from collections import defaultdict
from typing import Optional

import numpy as np


def load_gt(labels_csv) -> dict:
    """{(dataset, scene): {image: R (3x3)}} for rows with a valid pose."""
    out = defaultdict(dict)
    with open(labels_csv, newline="") as f:
        for row in csv.DictReader(f):
            r = row["rotation_matrix"].split(";")
            if any(x.strip().lower() == "nan" for x in r):
                continue
            out[(row["dataset"], row["scene"])][row["image"]] = np.array([float(x) for x in r]).reshape(3, 3)
    return out


def load_gt_centers(labels_csv, cam_from_world: bool = True) -> dict:
    """{(dataset, scene): {image: camera centre}}. For camera-from-world labels C = -R^T t, otherwise t itself."""
    out = defaultdict(dict)
    with open(labels_csv, newline="") as f:
        for row in csv.DictReader(f):
            r, t = row["rotation_matrix"].split(";"), row["translation_vector"].split(";")
            if any(x.strip().lower() == "nan" for x in r + t):
                continue
            R = np.array([float(x) for x in r]).reshape(3, 3)
            tv = np.array([float(x) for x in t])
            out[(row["dataset"], row["scene"])][row["image"]] = (-R.T @ tv) if cam_from_world else tv
    return out


def angle_deg(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def pairwise_errors(pred: dict, gt: dict, gt_is_cam_from_world: bool = True) -> dict:
    """For every image in both dicts: median over the other shared images of the relative-rotation error (deg)."""
    names = [n for n in pred if n in gt]
    G = {n: (gt[n] if gt_is_cam_from_world else gt[n].T) for n in names}
    errs = {}
    for i in names:
        e = []
        for j in names:
            if i == j:
                continue
            rp = pred[j] @ pred[i].T
            rg = G[j] @ G[i].T
            e.append(angle_deg(rp.T @ rg))
        if e:
            errs[i] = float(np.median(e))
    return errs


def accuracy_report(pred: dict, gt: dict, n_total: int, thr_deg: float = 5.0, gt_is_cam_from_world: bool = True) -> dict:
    """gt: {image name in the SET -> R}. Images without a GT pose can never count as accurate."""
    errs = pairwise_errors(pred, gt, gt_is_cam_from_world)
    accurate = sum(e <= thr_deg for e in errs.values())
    return {"rot_err_median": round(float(np.median(list(errs.values()))), 2) if errs else None,
            "accurate": int(accurate), "accurate_fraction": round(accurate / max(n_total, 1), 2)}


def detect_convention(samples: list[tuple[dict, dict]]) -> Optional[bool]:
    """samples: [(pred, gt)] from clean reconstructions. True if the labels behave as camera-from-world."""
    a, b = [], []
    for pred, gt in samples:
        a += list(pairwise_errors(pred, gt, True).values())
        b += list(pairwise_errors(pred, gt, False).values())
    if not a:
        return None
    return bool(np.median(a) <= np.median(b))
