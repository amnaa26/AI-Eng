"""splat/train_splat.py: no GPU needed for these checks."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from sfm_triage.recon import tidy_cloud

spec = importlib.util.spec_from_file_location("train_splat", Path(__file__).parents[1] / "splat" / "train_splat.py")
train_splat = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train_splat)


def test_display_transform_matches_the_point_cloud_viewer():
    rng = np.random.default_rng(0)
    xyz = np.vstack([rng.normal([3, -2, 30], 1.5, (500, 3)), rng.uniform(200, 400, (20, 3))])
    R = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=float)
    cams = np.array([[3, -2, 36.0]])
    t = train_splat.display_transform(xyz, np.stack([R, R]))
    rot, c, s = np.array(t["rotation"]), np.array(t["centre"]), t["scale"]
    viewer_pts, viewer_cams = tidy_cloud(np.hstack([xyz, np.zeros((len(xyz), 3))]), cams, np.stack([R, R]))
    # same centre, scale and rotation as the cleaned point cloud the API sends
    assert np.allclose(((cams - c) * s) @ rot.T, viewer_cams, atol=1e-4)
    # and every point the viewer keeps lands in exactly the same place
    dist = np.linalg.norm(xyz - np.median(xyz, axis=0), axis=1)
    kept = xyz[dist <= np.quantile(dist, 0.95)]
    assert np.allclose(((kept - c) * s) @ rot.T, viewer_pts[:, :3], atol=1e-4)


HELP_DASH_FLAGS = """usage: simple_trainer.py default [OPTIONS]
  --disable-viewer, --no-disable-viewer   Disable viewer (default: False)
  --data-dir STR   Path to the Mip-NeRF 360 dataset
  --data-factor INT   Downsample factor
  --result-dir STR
  --steps-scaler FLOAT
  --save-ply, --no-save-ply
  --normalize-world-space, --no-normalize-world-space
"""

HELP_VALUE_FLAGS = """  --disable_viewer {True,False}
  --data_dir STR  --data_factor INT  --result_dir STR  --steps_scaler FLOAT
  --save_ply {True,False}
  --normalize_world_space {True,False}
"""


def test_flags_are_read_from_help_in_both_tyro_styles():
    f = train_splat._flags(HELP_DASH_FLAGS)
    assert f["data_dir"] == "--data-dir" and f["save_ply"] == ["--save-ply"]
    assert f["normalize_world_space"] == ["--no-normalize-world-space"]
    g = train_splat._flags(HELP_VALUE_FLAGS)
    assert g["data_dir"] == "--data_dir" and g["disable_viewer"] == ["--disable_viewer", "True"]
    assert g["normalize_world_space"] == ["--normalize_world_space", "False"]


def test_missing_flag_stops_instead_of_guessing():
    with pytest.raises(SystemExit, match="not guessing"):
        train_splat._flags(HELP_DASH_FLAGS.replace("--save-ply, --no-save-ply", ""))
