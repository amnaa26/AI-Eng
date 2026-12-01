"""The reconstruction tool: SIFT features + exhaustive matching + incremental SfM (COLMAP via pycolmap), CPU only.

This is the 'slow, expensive' tool the agent calls only when the cheap checks are not conclusive.
Results are cached on disk, keyed by the exact pixels of the image set plus the settings, so the same
request is never computed twice. The cache is also what the router/cache experiment measures.

Later you can add a second implementation that wraps your IMC 2025 winner reproduction. Keep the same
signature: list of images in, ReconResult out.
"""
import hashlib
import json
import os
import shutil
import time
import uuid
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .imageio import Image
from .schemas import CameraPose, PointCloud, ReconResult

MAX_CLOUD_POINTS = 20000


def cache_key(images: list[Image], max_features: int) -> str:
    h = hashlib.sha1(f"sift|{max_features}|".encode())
    for name, im in images:
        h.update(name.encode())
        h.update(cv2.imencode(".png", im)[1].tobytes())
    return h.hexdigest()


def _remove_tree(path: Path, tries: int = 5, delay: float = 0.2) -> None:
    """Delete a work folder. On Windows COLMAP can hold database.db open for a moment after it returns
    (WinError 32), so retry briefly and then give up quietly: a leftover temp folder is harmless."""
    for _ in range(tries):
        try:
            shutil.rmtree(path)
            return
        except FileNotFoundError:
            return
        except OSError:
            time.sleep(delay)
    shutil.rmtree(path, ignore_errors=True)


def _publish(tmp: Path, final: Path) -> None:
    """Move a finished file into place in one step. If another run on the same photos got there first and
    Windows refuses to replace it, keep theirs: it holds the same result."""
    try:
        os.replace(tmp, final)
    except OSError:
        tmp.unlink(missing_ok=True)


def _export_cloud(rec, names: list[str], path: Path) -> None:
    """Save points + camera centres for the viewer. Thinned, and extreme outliers are clipped."""
    pts = np.array([np.concatenate([p.xyz, p.color]) for p in rec.points3D.values()], dtype=np.float32)
    if len(pts):
        lo, hi = np.percentile(pts[:, :3], [1, 99], axis=0)
        span = hi - lo
        keep = np.all((pts[:, :3] >= lo - span) & (pts[:, :3] <= hi + span), axis=1)
        pts = pts[keep]
        if len(pts) > MAX_CLOUD_POINTS:
            pts = pts[np.random.default_rng(0).choice(len(pts), MAX_CLOUD_POINTS, replace=False)]
    cams, centers, rots = [], [], []
    for im in rec.images.values():
        c = im.projection_center
        c = c() if callable(c) else c
        cfw = im.cam_from_world
        cfw = cfw() if callable(cfw) else cfw
        cams.append(names[int(Path(im.name).stem)])
        centers.append(np.asarray(c, dtype=np.float32))
        rots.append(np.asarray(cfw.rotation.matrix(), dtype=np.float64))   # camera-from-world rotation
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{uuid.uuid4().hex[:8]}.tmp.npz")
    np.savez_compressed(tmp, points=pts, cam_names=np.array(cams), cam_centers=np.array(centers),
                        cam_R=np.array(rots).reshape(-1, 3, 3))
    _publish(tmp, path)


def load_poses(path) -> dict:
    """{image name: 3x3 camera-from-world rotation} for every registered image (used by the benchmark)."""
    with np.load(path, allow_pickle=False) as d:      # closed at once, so Windows can replace the file later
        return {str(n): r for n, r in zip(d["cam_names"], d["cam_R"])}


def _rotation_to_y(up: np.ndarray) -> np.ndarray:
    """3x3 rotation that turns the unit vector `up` into +Y (the viewer's up), by Rodrigues' formula."""
    y = np.array([0.0, 1.0, 0.0])
    v, c = np.cross(up, y), float(np.dot(up, y))
    if np.linalg.norm(v) < 1e-9:                              # already up, or upside down
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k * (1 / (1 + c))


def tidy_cloud(points: np.ndarray, cam_centers: np.ndarray, cam_R=None, keep: float = 0.95,
               size: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Make the cloud easy to look at, without changing its shape or colours.

    1. drop stray points: keep the `keep` share closest to the median centre (the dense object)
    2. move that centre to the origin and scale so the kept points fit in a sphere of radius `size`
    3. turn the scene upright: COLMAP's image y axis points down, so each camera's 'up' in the world is
       -R^T @ [0, 1, 0]; their average is the scene's up, which is rotated onto +Y
    Cameras get exactly the same move, so they stay in the right place relative to the points.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 6)
    cams = np.asarray(cam_centers, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0:
        return pts, cams
    centre = np.median(pts[:, :3], axis=0)
    dist = np.linalg.norm(pts[:, :3] - centre, axis=1)
    cutoff = np.quantile(dist, keep)
    pts = pts[dist <= cutoff].copy()
    centre = np.median(pts[:, :3], axis=0)
    radius = float(np.linalg.norm(pts[:, :3] - centre, axis=1).max())
    scale = size / radius if radius > 1e-9 else 1.0

    rot = np.eye(3)
    if cam_R is not None and len(cam_R):
        ups = -np.asarray(cam_R, dtype=np.float64).reshape(-1, 3, 3).transpose(0, 2, 1)[:, :, 1]
        up = ups.mean(axis=0)
        if np.linalg.norm(up) > 1e-6:
            rot = _rotation_to_y(up / np.linalg.norm(up))

    pts[:, :3] = ((pts[:, :3] - centre) * scale) @ rot.T
    cams = ((cams - centre) * scale) @ rot.T
    return pts, cams


def load_cloud(path) -> PointCloud:
    """The cloud as the viewer gets it: stray points removed, centred, standard size, upright."""
    with np.load(path, allow_pickle=False) as d:
        names = [str(n) for n in d["cam_names"]]
        cam_R = d["cam_R"] if "cam_R" in d.files else None
        pts, cams = tidy_cloud(d["points"], d["cam_centers"], cam_R)
    return PointCloud(points=np.round(pts, 3).tolist(),
                      cameras=[CameraPose(name=n, center=np.round(c, 3).tolist()) for n, c in zip(names, cams)])


def run_reconstruction(images: list[Image], work_dir="work", max_features: int = 2000,
                       cache_dir: Optional[str] = "cache/recon") -> ReconResult:
    key = cache_key(images, max_features)
    cache_file = Path(cache_dir) / f"{key}.json" if cache_dir else None
    if cache_file and cache_file.exists():
        res = ReconResult(**json.loads(cache_file.read_text()))
        res.cached = True
        return res

    import pycolmap  # imported here so the rest of the project works without it

    # A folder of its own for every run: two jobs on the same photos at once must not share database.db.
    work = Path(work_dir) / f"{key[:12]}_{uuid.uuid4().hex[:8]}"
    img_dir, sparse = work / "images", work / "sparse"
    img_dir.mkdir(parents=True)
    sparse.mkdir()
    for k, (_, im) in enumerate(images):
        cv2.imwrite(str(img_dir / f"{k:04d}.jpg"), im)

    db = work / "database.db"
    t0 = time.time()
    try:
        opts = pycolmap.FeatureExtractionOptions()
        opts.use_gpu = False
        opts.sift.max_num_features = max_features
        pycolmap.extract_features(db, img_dir, extraction_options=opts)
        pycolmap.match_exhaustive(db)
        maps = pycolmap.incremental_mapping(db, img_dir, sparse)
        seconds = round(time.time() - t0, 1)
        if not maps:
            res = ReconResult(status="no_model", total=len(images), seconds=seconds)
        else:
            best = max(maps.values(), key=lambda r: r.num_reg_images())
            reg = int(best.num_reg_images())
            cloud = Path(cache_dir or work_dir) / f"{key}.npz"
            _export_cloud(best, [n for n, _ in images], cloud)
            res = ReconResult(status="ok", registered=reg, total=len(images),
                              registered_fraction=round(reg / len(images), 2),
                              points3D=int(best.num_points3D()),
                              mean_reproj_error=round(float(best.compute_mean_reprojection_error()), 2),
                              seconds=seconds, cloud_file=str(cloud))
    except Exception as e:  # reconstruction can fail outright on bad sets
        res = ReconResult(status="error", total=len(images), error=str(e)[:300],
                          seconds=round(time.time() - t0, 1))
    finally:
        _remove_tree(work)

    if cache_file and res.status != "error":
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_file.with_name(f"{cache_file.stem}.{uuid.uuid4().hex[:8]}.tmp")
        tmp.write_text(res.model_dump_json())
        _publish(tmp, cache_file)
    return res
