import json

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from sfm_triage.api import main as api_main
from sfm_triage.api import systems
from sfm_triage.precompute_agent_demo import precompute
from sfm_triage.schemas import ReconResult
from test_api import ScriptedLLM, poll_until_done


@pytest.fixture
def demo(tmp_path, monkeypatch):
    demo_root = tmp_path / "demo"
    folder = demo_root / "sets" / "sample"
    folder.mkdir(parents=True)
    rng = np.random.default_rng(3)
    for i in range(3):
        cv2.imwrite(str(folder / f"view-{i}.png"), rng.integers(0, 256, (96, 128, 3), dtype=np.uint8))
    (demo_root / "manifest.json").write_text(json.dumps([{"id": "sample", "title": "Sample", "folder": "sets/sample"}]))
    monkeypatch.setattr(api_main, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(api_main, "DEMO_ROOT", demo_root)
    monkeypatch.setattr(systems, "DEMO_AGENT_DIR", demo_root / "agent")
    monkeypatch.setattr(api_main.settings, "workdir", tmp_path / "work")
    monkeypatch.setattr(systems, "run_reconstruction", lambda images, **_: ReconResult(
        status="ok", registered=len(images), total=len(images), registered_fraction=1.0, points3D=10))
    with api_main.jobs_lock:
        api_main.jobs.clear()
    with TestClient(api_main.app) as client:
        yield demo_root, client


class Scripted:
    """A fresh scripted conversation for every agent run (precompute runs two)."""
    model = "fake-model"

    def chat(self, messages, tools=None, temperature=0.0):
        if len(messages) == 2:
            self.convo = ScriptedLLM(recon=any(t["function"]["name"] == "run_reconstruction" for t in tools))
        return self.convo.chat(messages, tools)


def test_precompute_saves_both_modes_and_demo_replays_them_without_llm(demo, monkeypatch):
    demo_root, client = demo
    missing = precompute(demo_root, demo_root / "agent", client_factory=Scripted, log=lambda *_: None)
    assert missing == []
    saved = json.loads((demo_root / "agent" / "sample.json").read_text())
    assert saved["model"] == "fake-model" and saved["agent_recon"]["recon_used"] and not saved["agent_checks"]["recon_used"]

    def no_llm():
        raise AssertionError("a demo job must not call the LLM")
    monkeypatch.setattr(systems, "make_llm_client", no_llm)
    for mode in ("agent_checks", "agent_recon"):
        job = poll_until_done(client, client.post(f"/api/demos/sample/jobs?system={mode}").json()["job_id"])
        assert job["status"] == "done" and job["result"]["note"] is None
        assert job["result"]["diagnosis"]["system"] == mode
        assert (job["result"]["recon"] is not None) == (mode == "agent_recon")


def test_demo_without_saved_answer_falls_back_to_rules_with_note(demo):
    _, client = demo
    job = poll_until_done(client, client.post("/api/demos/sample/jobs?system=agent_checks").json()["job_id"])
    assert job["status"] == "done"
    assert job["result"]["note"] == "AI unavailable, showing rules only"
    assert job["result"]["diagnosis"]["system"] == "baseline"


def test_failed_llm_call_keeps_the_old_answer(demo):
    demo_root, _ = demo
    precompute(demo_root, demo_root / "agent", client_factory=Scripted, log=lambda *_: None)

    class RateLimited:
        model = "fake-model"

        def chat(self, *a, **k):
            raise RuntimeError("429")
    missing = precompute(demo_root, demo_root / "agent", client_factory=RateLimited, log=lambda *_: None)
    assert sorted(missing) == ["sample/agent_checks", "sample/agent_recon"]
    saved = json.loads((demo_root / "agent" / "sample.json").read_text())
    assert saved["agent_checks"]["diagnosis"]["advice"] == "Looks fine."
