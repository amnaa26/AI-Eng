"""Two jobs on the same photos at the same time (e.g. a double click) must both finish."""
import sys
import threading
import types

import pytest

from sfm_triage.recon import run_reconstruction


@pytest.fixture
def fake_pycolmap(monkeypatch):
    """Acts like pycolmap on Windows: database.db stays open (locked) after the call returns."""
    both_inside = threading.Barrier(2, timeout=10)
    dbs, handles = [], []

    class Opts:
        def __init__(self):
            self.use_gpu = True
            self.sift = types.SimpleNamespace(max_num_features=0)

    def extract_features(db, img_dir, extraction_options=None):
        dbs.append(str(db))
        handles.append(open(db, "wb"))         # held open on purpose: rmtree of this folder fails on Windows
        both_inside.wait()                     # both runs are now inside COLMAP at the same moment

    fake = types.SimpleNamespace(FeatureExtractionOptions=Opts, extract_features=extract_features,
                                 match_exhaustive=lambda db: None, incremental_mapping=lambda db, img, out: {})
    monkeypatch.setitem(sys.modules, "pycolmap", fake)
    yield dbs
    for h in handles:
        h.close()


def _run_twice_at_once(images, **kw):
    results, errors = [None, None], []

    def go(i):
        try:
            results[i] = run_reconstruction(images, **kw)
        except Exception as e:      # the old code raised PermissionError (WinError 32) here
            errors.append(e)
    threads = [threading.Thread(target=go, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    return results, errors


def test_two_concurrent_runs_on_same_photos_both_finish(scene, tmp_path, fake_pycolmap):
    results, errors = _run_twice_at_once(scene[:4], work_dir=tmp_path / "work", cache_dir=str(tmp_path / "cache"))
    assert errors == []
    assert [r.status for r in results] == ["no_model", "no_model"]
    assert len(fake_pycolmap) == 2 and fake_pycolmap[0] != fake_pycolmap[1]     # separate work folders
    assert len(list((tmp_path / "cache").glob("*.json"))) == 1                     # one clean cache entry
    assert not list((tmp_path / "cache").glob("*.tmp*"))


@pytest.mark.slow
def test_two_concurrent_real_reconstructions_both_finish(scene, tmp_path):
    pytest.importorskip("pycolmap")
    from sfm_triage.recon import load_cloud
    results, errors = _run_twice_at_once(scene[:8], work_dir=tmp_path / "work", cache_dir=str(tmp_path / "cache"),
                                         max_features=1500)
    assert errors == []
    assert all(r.status == "ok" and r.registered >= 5 for r in results)
    assert len(load_cloud(results[0].cloud_file).points) > 100
