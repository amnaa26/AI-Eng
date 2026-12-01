import pytest

pycolmap = pytest.importorskip("pycolmap")

from sfm_triage.recon import run_reconstruction  # noqa: E402


@pytest.mark.slow
def test_reconstruction_and_cache(scene, tmp_path):
    kw = dict(work_dir=tmp_path / "work", cache_dir=str(tmp_path / "cache"), max_features=1500)
    first = run_reconstruction(scene[:8], **kw)
    assert first.status == "ok" and first.registered >= 5 and not first.cached
    second = run_reconstruction(scene[:8], **kw)
    assert second.cached and second.registered == first.registered


@pytest.mark.slow
def test_cloud_export(scene, tmp_path):
    from sfm_triage.recon import load_cloud
    res = run_reconstruction(scene[:8], work_dir=tmp_path / "w", cache_dir=str(tmp_path / "c"), max_features=1500)
    cloud = load_cloud(res.cloud_file)
    assert len(cloud.points) > 100 and len(cloud.points[0]) == 6
    assert len(cloud.cameras) == res.registered
    assert {c.name for c in cloud.cameras} <= {n for n, _ in scene[:8]}
