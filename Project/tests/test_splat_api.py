"""Optional Gaussian splat preview for demo sets: missing files are normal, not errors."""
import json

import pytest
from fastapi.testclient import TestClient

from sfm_triage.api import main as api_main


@pytest.fixture
def demo(tmp_path, monkeypatch):
    root = tmp_path / "demo"
    (root / "sets" / "sample").mkdir(parents=True)
    (root / "manifest.json").write_text(json.dumps([{"id": "sample", "title": "Sample", "folder": "sets/sample"}]))
    monkeypatch.setattr(api_main, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(api_main, "DEMO_ROOT", root)
    with TestClient(api_main.app) as client:
        yield root, client


def test_missing_splat_is_reported_as_not_available(demo):
    _, client = demo
    response = client.get("/api/demos/sample/splat")
    assert response.status_code == 200
    assert response.json() == {"available": False}
    assert client.get("/api/demos/sample/splat/file").status_code == 404


def test_unknown_demo_is_404(demo):
    _, client = demo
    assert client.get("/api/demos/nope/splat").status_code == 404
    assert client.get("/api/demos/..%2Fmanifest/splat/file").status_code == 404


def test_existing_splat_is_described_and_served(demo):
    root, client = demo
    (root / "splats").mkdir()
    (root / "splats" / "sample.ply").write_bytes(b"ply-bytes")
    (root / "splats" / "sample.spz").write_bytes(b"spz-bytes")          # compressed file wins
    (root / "splats" / "sample.json").write_text(json.dumps(
        {"centre": [1, 2, 3], "scale": 0.5, "rotation": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "n_gaussians": 10}))
    info = client.get("/api/demos/sample/splat").json()
    assert info["available"] and info["format"] == "spz" and info["bytes"] == 9
    assert info["transform"] == {"centre": [1, 2, 3], "scale": 0.5, "rotation": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}
    file = client.get(info["url"])
    assert file.status_code == 200 and file.content == b"spz-bytes"


def test_splat_without_transform_file_still_loads(demo):
    root, client = demo
    (root / "splats").mkdir()
    (root / "splats" / "sample.ply").write_bytes(b"x")
    info = client.get("/api/demos/sample/splat").json()
    assert info["available"] and info["format"] == "ply" and info["transform"] is None
