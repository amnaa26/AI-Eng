"""Cheap image-quality checks. These are the agent's first tools: fast, free, no COLMAP."""
import os

import cv2
import numpy as np

from .imageio import Image
from .schemas import ImageStat, QualityReport

# Starting values. They get tuned on the development scenes, not on the held-out ones.
def _env(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


# Each can be overridden with an environment variable (SFM_BLUR_LOW, ...) so thresholds can be tuned on the dev
# scenes without editing code. evaluate.py saves the values used next to every report.
BLUR_LOW = _env("SFM_BLUR_LOW", 60.0)                    # Laplacian variance below this = blurry (~800-1000 px images)
DARK_LOW = _env("SFM_DARK_LOW", 50.0)                    # mean grey level below this = too dark
ISOLATED_MATCHES = int(_env("SFM_ISOLATED_MATCHES", 25))  # fewer good matches than this to every other image = isolated
DUP_MAX_BITS = int(_env("SFM_DUP_MAX_BITS", 4))          # perceptual-hash distance at or below this = near duplicate


def thresholds() -> dict:
    return {"BLUR_LOW": BLUR_LOW, "DARK_LOW": DARK_LOW, "ISOLATED_MATCHES": ISOLATED_MATCHES, "DUP_MAX_BITS": DUP_MAX_BITS}


def blur_score(img) -> float:
    """Sharpness = variance of the Laplacian, measured AFTER stretching contrast.

    Without the stretch, a dark photo has low contrast and would also look 'blurry', so one problem
    would be reported as two. (Found while testing: darkening an image by 10x cut the raw score 100x.)
    """
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lo, hi = np.percentile(g, [2, 98])
    g = np.clip((g - lo) / max(float(hi - lo), 1.0), 0, 1) * 255
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def brightness(img) -> float:
    return float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean())


def _ahash(img, size: int = 8):
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (size, size), interpolation=cv2.INTER_AREA)
    return (g > g.mean()).flatten()


def count_near_duplicates(images: list[Image]) -> int:
    hashes = [_ahash(im) for _, im in images]
    n = 0
    for a in range(len(hashes)):
        for b in range(a + 1, len(hashes)):
            if int((hashes[a] != hashes[b]).sum()) <= DUP_MAX_BITS:
                n += 1
    return n


def best_match_counts(images: list[Image], n_features: int = 1000, ratio: float = 0.75) -> list[int]:
    """For every image: the number of good ORB matches with its best-matching other image.

    A rough stand-in for 'how much does this photo overlap with the rest'. It is cheap
    (no COLMAP) but only a proxy: the real answer comes from the reconstruction tool.
    """
    orb = cv2.ORB_create(nfeatures=n_features)
    feats = []
    for _, im in images:
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        s = 640 / max(g.shape)
        if s < 1:
            g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        feats.append(orb.detectAndCompute(g, None)[1])
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    n = len(images)
    best = [0] * n
    for a in range(n):
        for b in range(a + 1, n):
            da, db = feats[a], feats[b]
            if da is None or db is None or len(da) < 2 or len(db) < 2:
                continue
            good = 0
            for pair in matcher.knnMatch(da, db, k=2):
                if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance:
                    good += 1
            best[a] = max(best[a], good)
            best[b] = max(best[b], good)
    return best


def quality_report(images: list[Image]) -> QualityReport:
    blur = [blur_score(im) for _, im in images]
    bright = [brightness(im) for _, im in images]
    matches = best_match_counts(images)
    names = [n for n, _ in images]
    per = [ImageStat(name=n, blur=round(b, 1), brightness=round(br, 1), best_matches=m)
           for n, b, br, m in zip(names, blur, bright, matches)]
    n = len(images)
    return QualityReport(
        n_images=n,
        blur_median=round(float(np.median(blur)), 1),
        blur_low_fraction=round(sum(b < BLUR_LOW for b in blur) / n, 2),
        brightness_median=round(float(np.median(bright)), 1),
        dark_fraction=round(sum(b < DARK_LOW for b in bright) / n, 2),
        near_duplicate_pairs=count_near_duplicates(images),
        overlap_median=float(np.median(matches)),
        isolated_images=[nm for nm, m in zip(names, matches) if m < ISOLATED_MATCHES],
        blurry_images=[nm for nm, b in zip(names, blur) if b < BLUR_LOW],
        dark_images=[nm for nm, b in zip(names, bright) if b < DARK_LOW],
        per_image=per,
    )
