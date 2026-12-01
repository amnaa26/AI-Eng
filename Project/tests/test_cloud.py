import numpy as np

from sfm_triage.recon import load_cloud, tidy_cloud


def _object_with_strays(n_obj=950, n_far=50):
    rng = np.random.default_rng(0)
    obj = np.hstack([rng.normal([10, 20, 30], 0.5, (n_obj, 3)), np.tile([200, 100, 50], (n_obj, 1))])
    far = np.hstack([rng.uniform(500, 1000, (n_far, 3)), np.tile([0, 0, 255], (n_far, 1))])
    return np.vstack([obj, far])


def test_outliers_are_dropped_and_cloud_is_centred_and_sized():
    pts, _ = tidy_cloud(_object_with_strays(), np.zeros((0, 3)))
    assert 900 <= len(pts) <= 950                              # about 95% kept ...
    assert not (pts[:, 3:] == [0, 0, 255]).all(axis=1).any()   # ... and every far stray point is gone
    assert np.allclose(np.median(pts[:, :3], axis=0), 0, atol=1e-9)
    assert np.isclose(np.linalg.norm(pts[:, :3], axis=1).max(), 1.0)
    assert (pts[:, 3:] == [200, 100, 50]).all()               # colours untouched


def test_scene_is_turned_upright_from_the_camera_poses():
    # cameras whose image 'down' axis points along world -Z, so the scene's up is +Z
    R = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=float)
    pts = _object_with_strays(500, 0)
    above = np.array([[10, 20, 35.0]])                         # a camera 5 units above the object's centre
    _, cams = tidy_cloud(pts, above, np.stack([R, R]))
    x, y, z = cams[0]
    assert y > 0 and abs(x) < 0.2 * y and abs(z) < 0.2 * y   # 'above' now means +Y in the viewer


def test_load_cloud_keeps_the_api_shape(tmp_path):
    p = tmp_path / "c.npz"
    np.savez(p, points=_object_with_strays().astype(np.float32), cam_names=np.array(["a.jpg"]),
             cam_centers=np.array([[10, 20, 31.0]]), cam_R=np.eye(3)[None])
    cloud = load_cloud(p)
    assert len(cloud.points[0]) == 6 and cloud.cameras[0].name == "a.jpg" and len(cloud.cameras[0].center) == 3
    assert max(np.linalg.norm(np.array(cloud.points)[:, :3], axis=1)) <= 1.001
