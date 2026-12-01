import json

import cv2
import numpy as np
import pytest

from sfm_triage.agent import extract_json, grounding_problems, run_agent, summarize_quality, system_prompt
from sfm_triage.baseline import Rules
from sfm_triage.llm import LLMClient
from sfm_triage.schemas import Diagnosis, QualityReport, ReconResult


class FakeClient:
    """Plays back scripted model replies and records what it was asked."""
    def __init__(self, replies):
        self.replies, self.seen = list(replies), []

    def chat(self, messages, tools=None, temperature=0.0):
        self.seen.append((list(messages), [t["function"]["name"] for t in (tools or [])]))
        r = self.replies.pop(0)
        return {"content": r.get("content"), "tool_calls": r.get("tool_calls", []), "usage": {"prompt": 100, "completion": 20},
                "recovered": r.get("recovered", False)}


def call(name, i=1):
    return {"tool_calls": [{"id": f"c{i}", "name": name, "arguments": "{}"}]}


def answer(**kw):
    d = {"verdict": "failing", "cause": "blur", "evidence": ["{n} images are blurry"], "advice": "Retake sharp photos.",
         "retake_images": []}
    d.update(kw)
    return {"content": json.dumps(d)}


def fake_recon(images):
    return ReconResult(status="ok", registered=3, total=len(images), registered_fraction=0.25, points3D=77, seconds=1.0)


def test_full_flow_with_both_tools(scene):
    n = len(scene)
    c = FakeClient([call("quality_report"), call("run_reconstruction", 2),
                    answer(verdict="borderline", cause="low_overlap", evidence=[f"registered 3/{n} images"])])
    run = run_agent(c, scene, "agent_recon", recon_fn=fake_recon)
    assert run.error is None and run.diagnosis.verdict == "borderline"
    assert run.diagnosis.tools_used == ["quality_report", "run_reconstruction"]
    assert run.llm_calls == 3 and run.valid_first_try and run.grounded
    assert [t["tool"] for t in run.trace] == ["quality_report", "run_reconstruction"]
    assert run.prompt_tokens == 300


def test_checks_mode_does_not_offer_reconstruction(scene):
    c = FakeClient([call("quality_report"), answer(evidence=[])])
    run = run_agent(c, scene, "agent_checks")
    assert all("run_reconstruction" not in names for _, names in c.seen)
    assert run.diagnosis.system == "agent_checks"


def test_disallowed_tool_is_refused(scene):
    c = FakeClient([call("run_reconstruction"), answer(evidence=[])])
    run = run_agent(c, scene, "agent_checks", recon_fn=fake_recon)
    assert run.recon is None and run.diagnosis.tools_used == []


def test_invalid_json_gets_one_repair(scene):
    c = FakeClient([call("quality_report"), {"content": "Sure! The photos look blurry."}, answer(evidence=[])])
    run = run_agent(c, scene, "agent_checks")
    assert run.diagnosis is not None and run.repaired and not run.valid_first_try


def test_ungrounded_numbers_trigger_repair(scene):
    c = FakeClient([call("quality_report"), answer(evidence=["9999 images are blurry"]), answer(evidence=[])])
    run = run_agent(c, scene, "agent_checks")
    assert run.repaired and not run.valid_first_try and run.grounded


def test_gives_up_after_failed_repair(scene):
    c = FakeClient([call("quality_report"), {"content": "no"}, {"content": "still no"}])
    run = run_agent(c, scene, "agent_checks")
    assert run.diagnosis is None and "repair" in run.error


def test_step_limit(scene):
    c = FakeClient([call("quality_report", i) for i in range(5)])
    run = run_agent(c, scene, "agent_checks", max_steps=3)
    assert run.diagnosis is None and "steps" in run.error


def test_extract_json_handles_code_fences():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Here: {"a": 2} done') == {"a": 2}


def test_grounding_checker():
    d = Diagnosis(verdict="good", cause="none", evidence=["median 12.5"], advice="ok", retake_images=["x.jpg"])
    assert len(grounding_problems(d, ['{"m": 12.5}'], {"x.jpg"})) == 0
    assert len(grounding_problems(d, ['{"m": 1}'], {"y.jpg"})) == 2


def test_llm_client_cache_and_retry(tmp_path):
    calls = {"n": 0}

    class Flaky(LLMClient):
        def _call(self, payload):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("429")
            return {"content": "hi", "tool_calls": [], "usage": {"prompt": 5, "completion": 1}}

    import sfm_triage.llm as llm
    llm.time.sleep = lambda s: None
    c = Flaky("http://x", "k", "m", cache_dir=str(tmp_path / "c"), log_path=str(tmp_path / "log.jsonl"))
    a = c.chat([{"role": "user", "content": "q"}])
    b = c.chat([{"role": "user", "content": "q"}])
    assert a["content"] == "hi" and not a["cached"] and b["cached"] and calls["n"] == 2
    assert len((tmp_path / "log.jsonl").read_text().splitlines()) == 2


@pytest.mark.parametrize("mode", ["agent_checks", "agent_recon"])
def test_prompt_explains_the_numbers(mode):
    p = system_prompt(mode)
    for field in ("blur_low_fraction", "dark_fraction", "isolated_fraction", "near_duplicate_pairs"):
        assert field in p
    assert "duplicates alone do NOT break a reconstruction" in p
    assert "{guide}" not in p and "{recon_rule}" not in p and "{{" not in p
    r = Rules()
    assert f"{r.isolated_fraction_borderline} up to {r.isolated_fraction_failing}" in p


def test_only_recon_mode_requires_reconstruction_when_unclear():
    recon, checks = system_prompt("agent_recon"), system_prompt("agent_checks")
    assert "MUST call run_reconstruction" in recon and "registered_fraction" in recon
    assert "run_reconstruction" not in checks and "You cannot run a reconstruction" in checks


def test_prompt_is_what_the_model_receives(scene):
    c = FakeClient([call("quality_report"), answer(evidence=[])])
    run_agent(c, scene, "agent_recon", recon_fn=fake_recon)
    assert c.seen[0][0][0] == {"role": "system", "content": system_prompt("agent_recon")}


def test_isolated_fraction_counts_all_images_even_when_names_are_cut():
    q = QualityReport(n_images=20, blur_median=100, blur_low_fraction=0, brightness_median=100, dark_fraction=0,
                      near_duplicate_pairs=0, overlap_median=3, isolated_images=[f"{i}.jpg" for i in range(15)],
                      blurry_images=[], dark_images=[])
    s = summarize_quality(q)
    assert s["isolated_fraction"] == 0.75 and len(s["isolated_images"]) == 12


def test_isolated_fraction_can_be_quoted_as_evidence(scene):
    c = FakeClient([call("quality_report"), answer(evidence=[])])
    run_agent(c, scene, "agent_checks")
    out = next(m["content"] for m in c.seen[1][0] if m["role"] == "tool")
    value = json.loads(out)["isolated_fraction"]
    d = Diagnosis(verdict="good", cause="none", evidence=[f"isolated_fraction {value}"], advice="ok")
    assert grounding_problems(d, [out], set()) == []


def test_recovered_replies_are_counted(scene):
    c = FakeClient([call("quality_report"), {**answer(evidence=[]), "recovered": True}])
    run = run_agent(c, scene, "agent_checks")
    assert run.diagnosis is not None and run.recovered_calls == 1
