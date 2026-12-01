import json
import sqlite3
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from sfm_triage.api import main as api_main
from sfm_triage.api.router import should_run_reconstruction
from sfm_triage.api import systems
from sfm_triage.imageio import load_images
from sfm_triage.recon import cache_key
from sfm_triage.schemas import QualityReport, ReconResult


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(api_main.settings, "workdir", tmp_path / "work")
    with api_main.jobs_lock:
        api_main.jobs.clear()
    test_client = TestClient(api_main.app)
    yield test_client
    test_client.close()


@pytest.fixture
def image_uploads():
    rng = np.random.default_rng(42)
    image = rng.integers(0, 256, (96, 128, 3), dtype=np.uint8)
    encoded, buffer = cv2.imencode(".png", image)
    assert encoded
    data = buffer.tobytes()
    return [("files", (f"view-{index}.png", data, "image/png")) for index in range(3)]


@pytest.fixture
def fast_reconstruction(monkeypatch):
    monkeypatch.setattr(systems, "should_run_reconstruction", lambda quality: quality.n_images > 0)
    calls = []

    def run(images, **_kwargs):
        calls.append(len(images))
        return ReconResult(
            status="ok",
            registered=len(images),
            total=len(images),
            registered_fraction=1.0,
            points3D=100,
            seconds=0.01,
        )

    monkeypatch.setattr(systems, "run_reconstruction", run)
    return calls


def poll_until_done(client, job_id):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        response = client.get(f"/api/jobs/{job_id}")
        assert response.status_code == 200
        job = response.json()
        if job["status"] in {"done", "error"}:
            return job
        time.sleep(0.01)
    pytest.fail("Job did not finish within five seconds")


def test_health_and_systems(client):
    assert client.get("/api/health").json() == {"ok": True}
    systems_response = client.get("/api/systems").json()
    assert systems_response == [
        {"id": "baseline", "label": "Rules only", "available": True},
        {"id": "agent_checks", "label": "AI + quick checks", "available": True},
        {"id": "agent_recon", "label": "AI + reconstruction", "available": True},
    ]


@pytest.mark.parametrize("origin", ["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:5174",
                                    "http://127.0.0.1:8000", "http://[::1]:5173"])
def test_demo_list_is_readable_from_any_local_page(client, origin):
    response = client.get("/api/demos", headers={"Origin": origin})
    assert response.headers.get("access-control-allow-origin") == origin
    preflight = client.options("/api/jobs", headers={"Origin": origin, "Access-Control-Request-Method": "POST"})
    assert preflight.status_code == 200


def test_other_websites_are_not_allowed(client):
    response = client.get("/api/demos", headers={"Origin": "http://evil.example.com"})
    assert "access-control-allow-origin" not in response.headers


def test_router_runs_for_borderline_duplicates_but_skips_clear_failure():
    borderline = QualityReport(
        n_images=4,
        blur_median=100,
        blur_low_fraction=0,
        brightness_median=100,
        dark_fraction=0,
        near_duplicate_pairs=2,
        overlap_median=40,
        isolated_images=[],
        blurry_images=[],
        dark_images=[],
    )
    clear_failure = borderline.model_copy(update={"blur_low_fraction": 0.5})

    assert should_run_reconstruction(borderline)
    assert not should_run_reconstruction(clear_failure)


def test_happy_path_returns_accepted_job(client, image_uploads, fast_reconstruction):
    response = client.post("/api/jobs", files=image_uploads)

    assert response.status_code == 202
    assert response.json()["job_id"]
    assert poll_until_done(client, response.json()["job_id"])["status"] == "done"
    assert fast_reconstruction == [3]


def test_polling_returns_completed_pipeline_and_writes_sqlite_row(
    client, image_uploads, fast_reconstruction
):
    accepted = client.post("/api/jobs", files=image_uploads)
    job = poll_until_done(client, accepted.json()["job_id"])

    assert job["status"] == "done"
    assert [step["status"] for step in job["steps"]] == [
        "done", "done", "done", "done", "done"
    ]
    assert job["result"]["quality"]["n_images"] == 3
    assert job["result"]["recon"]["status"] == "ok"
    assert job["result"]["diagnosis"]["system"] == "baseline"
    assert fast_reconstruction == [3]
    with sqlite3.connect(api_main.settings.workdir / "logs.db") as connection:
        row = connection.execute(
            "SELECT status, verdict, cause, step_seconds FROM jobs WHERE job_id = ?",
            (job["job_id"],),
        ).fetchone()
    assert row is not None
    assert row[0] == "done"
    assert row[1] in {"good", "borderline", "failing"}
    assert set(json.loads(row[3])) == {
        "validate", "quality", "router", "reconstruction", "diagnose"
    }


def test_thumbnails_are_small_jpegs_and_outlive_the_upload_folder(client, fast_reconstruction):
    big = np.random.default_rng(1).integers(0, 256, (600, 800, 3), dtype=np.uint8)
    data = cv2.imencode(".png", big)[1].tobytes()
    files = [("files", (f"big-{index}.png", data, "image/png")) for index in range(3)]
    job_id = client.post("/api/jobs", files=files).json()["job_id"]
    poll_until_done(client, job_id)          # the uploaded files are deleted by now

    response = client.get(f"/api/jobs/{job_id}/thumb/big-1.png")
    assert response.status_code == 200 and response.headers["content-type"] == "image/jpeg"
    thumb = cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_COLOR)
    assert max(thumb.shape[:2]) == 320
    assert client.get(f"/api/jobs/{job_id}/thumb/missing.png").status_code == 404
    assert client.get("/api/jobs/nope/thumb/big-1.png").status_code == 404


def test_too_few_images_are_rejected(client, image_uploads):
    response = client.post("/api/jobs", files=image_uploads[:2])

    assert response.status_code == 400
    assert "At least 3" in response.json()["error"]


def test_non_image_contents_are_rejected(client):
    files = [("files", (f"bad-{index}.png", b"not an image", "image/png")) for index in range(3)]

    response = client.post("/api/jobs", files=files)

    assert response.status_code == 400
    assert "not a valid decodable image" in response.json()["error"]


def test_path_traversal_filename_is_rejected(client, image_uploads):
    bad_files = [
        ("files", ("../outside.png", image_uploads[0][1][1], "image/png")),
        *image_uploads[1:],
    ]

    response = client.post("/api/jobs", files=bad_files)

    assert response.status_code == 400
    assert "Path components are not allowed" in response.json()["error"]


def test_oversized_file_is_rejected(client, image_uploads, monkeypatch):
    monkeypatch.setattr(api_main.settings, "max_file_mb", 0.0001)

    response = client.post("/api/jobs", files=image_uploads)

    assert response.status_code == 400
    assert "per-file limit" in response.json()["error"]


def test_unknown_system_is_rejected(client, image_uploads):
    response = client.post("/api/jobs", data={"system": "other"}, files=image_uploads)

    assert response.status_code == 400
    assert "Unknown system" in response.json()["error"]


class ScriptedLLM:
    """Stands in for Groq: asks for the quick checks, then answers."""
    def __init__(self, recon=False):
        self.replies = [{"tool_calls": [{"id": "c1", "name": "quality_report", "arguments": "{}"}]}]
        if recon:
            self.replies.append({"tool_calls": [{"id": "c2", "name": "run_reconstruction", "arguments": "{}"}]})
        self.replies.append({"content": json.dumps({"verdict": "good", "cause": "none", "evidence": [],
                                                    "advice": "Looks fine.", "retake_images": []})})

    def chat(self, messages, tools=None, temperature=0.0):
        return {**self.replies.pop(0), "usage": {"prompt": 1, "completion": 1}}


@pytest.mark.parametrize("system_id,uses_recon", [("agent_checks", False), ("agent_recon", True)])
def test_ai_system_runs_the_agent(client, image_uploads, fast_reconstruction, monkeypatch, system_id, uses_recon):
    monkeypatch.setattr(systems, "make_llm_client", lambda: ScriptedLLM(recon=uses_recon))
    job = poll_until_done(client, client.post("/api/jobs", data={"system": system_id}, files=image_uploads).json()["job_id"])

    assert job["status"] == "done"
    assert job["result"]["note"] is None
    assert job["result"]["diagnosis"]["system"] == system_id
    assert job["result"]["diagnosis"]["advice"] == "Looks fine."
    assert (job["result"]["recon"] is not None) == uses_recon
    assert [s["status"] for s in job["steps"]][3] == ("done" if uses_recon else "skipped")


def test_ai_failure_falls_back_to_rules_with_note(client, image_uploads, fast_reconstruction, monkeypatch):
    def broken_client():
        raise RuntimeError("429 rate limit")
    monkeypatch.setattr(systems, "make_llm_client", broken_client)
    job = poll_until_done(client, client.post("/api/jobs", data={"system": "agent_recon"}, files=image_uploads).json()["job_id"])

    assert job["status"] == "done"
    assert job["result"]["note"] == "AI unavailable, showing rules only"
    assert job["result"]["diagnosis"]["system"] == "baseline"
    assert all(s["status"] in {"done", "skipped"} for s in job["steps"])


def test_pointcloud_endpoint_uses_recon_loader(client, image_uploads, monkeypatch):
    monkeypatch.setattr(systems, "should_run_reconstruction", lambda quality: quality.n_images > 0)
    cloud_path = api_main.settings.workdir / "cloud.npz"
    cloud_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cloud_path,
        points=np.array([[1.0, 2.0, 3.0, 255.0, 0.0, 0.0]], dtype=np.float32),
        cam_names=np.array(["view-0.png"]),
        cam_centers=np.array([[0.0, 0.0, 0.0]], dtype=np.float32),
    )
    monkeypatch.setattr(
        systems,
        "run_reconstruction",
        lambda images, **_kwargs: ReconResult(
            status="ok", total=len(images), registered=len(images),
            registered_fraction=1.0, cloud_file=str(cloud_path),
        ),
    )

    accepted = client.post("/api/jobs", files=image_uploads)
    poll_until_done(client, accepted.json()["job_id"])
    response = client.get(f"/api/jobs/{accepted.json()['job_id']}/pointcloud")

    assert response.status_code == 200
    assert response.json()["points"] == [[0.0, 0.0, 0.0, 255.0, 0.0, 0.0]]     # centred at the origin
    assert response.json()["cameras"][0]["name"] == "view-0.png"


def test_demo_job_uses_original_folder_and_demo_reconstruction_cache(
    client, image_uploads, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    demo_root = tmp_path / "demo"
    image_folder = demo_root / "sets" / "sample"
    image_folder.mkdir(parents=True)
    monkeypatch.setattr(api_main, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(api_main, "DEMO_ROOT", demo_root)
    manifest_entries = [{"id": "sample", "title": "Sample scene", "folder": "sets/sample"}]
    (demo_root / "manifest.json").write_text(json.dumps(manifest_entries), encoding="utf-8")
    for _, (name, content, _) in image_uploads:
        (image_folder / name).write_bytes(content)

    images = load_images(image_folder)
    cache_folder = demo_root / "cache" / "recon"
    cache_folder.mkdir(parents=True)
    cache_file = cache_folder / f"{cache_key(images, max_features=2000)}.json"
    cached_result = ReconResult(
        status="ok",
        registered=len(images),
        total=len(images),
        registered_fraction=1.0,
        points3D=100,
    )
    cache_file.write_text(cached_result.model_dump_json(), encoding="utf-8")
    monkeypatch.setattr(systems, "should_run_reconstruction", lambda quality: quality.n_images > 0)

    assert client.get("/api/demos").json() == manifest_entries
    accepted = client.post("/api/demos/sample/jobs")
    job = poll_until_done(client, accepted.json()["job_id"])

    assert accepted.status_code == 202
    assert job["status"] == "done"
    assert job["result"]["recon"]["cached"] is True
    assert [item["name"] for item in job["result"]["quality"]["per_image"]] == [
        "view-0.png", "view-1.png", "view-2.png"
    ]
    assert sorted(path.name for path in image_folder.iterdir()) == [
        "view-0.png", "view-1.png", "view-2.png"
    ]
    assert not (api_main.settings.workdir / "jobs").exists()
