import json

from mini_dataset import mini_root  # noqa: F401  (pytest fixture)
from sfm_triage.benchmark import build_manifest
from sfm_triage.evaluate import drop_rows, evaluate_rows, summarize, to_markdown, wrong_summary
from sfm_triage.schemas import ReconResult
from test_agent import FakeClient, answer, call


def fake_recon(images):
    return ReconResult(status="ok", registered=len(images), total=len(images), registered_fraction=1.0,
                       points3D=500, seconds=30.0)


def setup(mini_root, tmp_path):
    rows = build_manifest(mini_root / "train_labels.csv", k=6, max_scenes=1, variants=["clean", "blur"])
    outcome = {"clean": "good", "blur": "failing"}
    results = [{"id": r["id"], "variant": r["variant"], "outcome": outcome[r["variant"]]} for r in rows]
    return rows, results, str(tmp_path / "rows.jsonl")


def test_rules_systems_and_latency_accounting(mini_root, tmp_path):
    rows, results, out = setup(mini_root, tmp_path)
    evaluate_rows(rows, results, mini_root, ["rules", "rules_recon"], None, out, recon_fn=fake_recon, log=lambda *_: None)
    got = [json.loads(l) for l in open(out)]
    assert len(got) == 4
    rr = [g for g in got if g["system"] == "rules_recon"]
    assert all(g["recon_used"] and g["latency"] >= 30.0 for g in rr)        # billed at the original recon time
    blur = [g for g in got if g["system"] == "rules" and g["variant"] == "blur"][0]
    assert blur["verdict_pred"] == "failing" and blur["verdict_ok"] and blur["cause_ok"]


def test_agent_rows_resume_and_summary(mini_root, tmp_path):
    rows, results, out = setup(mini_root, tmp_path)
    c = FakeClient([call("quality_report"), answer(verdict="good", cause="none", evidence=[]),
                    call("quality_report"), answer(verdict="failing", cause="blur", evidence=[])])
    evaluate_rows(rows, results, mini_root, ["agent_checks"], c, out, log=lambda *_: None)
    evaluate_rows(rows, results, mini_root, ["agent_checks"], c, out, log=lambda *_: None)   # resume: nothing new
    got = [json.loads(l) for l in open(out)]
    assert len(got) == 2 and all(g["tokens"] == 240 and g["llm_calls"] == 2 for g in got)
    s = summarize(got)["agent_checks"]
    assert s["verdict_accuracy"] == 1.0 and s["cause_accuracy"] == 1.0 and s["false_alarm_rate"] == 0.0
    assert "agent_checks" in to_markdown(summarize(got))


def test_agent_failure_counts_as_wrong(mini_root, tmp_path):
    rows, results, out = setup(mini_root, tmp_path)
    c = FakeClient([call("quality_report"), {"content": "no"}, {"content": "no"}] * 2)
    evaluate_rows(rows, results, mini_root, ["agent_checks"], c, out, log=lambda *_: None)
    s = summarize([json.loads(l) for l in open(out)])["agent_checks"]
    assert s["verdict_accuracy"] == 0.0 and s["error_rate"] == 1.0


def test_second_model_is_not_skipped_and_reported_separately(mini_root, tmp_path):
    rows, results, out = setup(mini_root, tmp_path)
    script = [call("quality_report"), answer(verdict="good", cause="none", evidence=[]),
              call("quality_report"), answer(verdict="failing", cause="blur", evidence=[])]
    a, b = FakeClient(list(script)), FakeClient(list(script))
    a.model, b.model = "model-a", "model-b"
    evaluate_rows(rows, results, mini_root, ["agent_checks"], a, out, log=lambda *_: None)
    evaluate_rows(rows, results, mini_root, ["agent_checks"], b, out, log=lambda *_: None)
    got = [json.loads(l) for l in open(out)]
    assert len(got) == 4
    assert set(summarize(got)) == {"agent_checks [model-a]", "agent_checks [model-b]"}


def test_overwarn_is_reported_separately_from_false_alarms():
    rows = [{"system": "rules", "model": "-", "variant": "clean", "outcome_true": "good", "verdict_pred": "borderline",
             "verdict_ok": False, "cause_ok": None, "false_alarm": False, "miss": None, "error": None, "valid_first_try": None,
             "grounded": None, "recon_used": False, "latency": 1.0, "tokens": 0, "llm_calls": 0, "cause_pred": "blur"},
            {"system": "rules", "model": "-", "variant": "clean", "outcome_true": "good", "verdict_pred": "good",
             "verdict_ok": True, "cause_ok": None, "false_alarm": False, "miss": None, "error": None, "valid_first_try": None,
             "grounded": None, "recon_used": False, "latency": 1.0, "tokens": 0, "llm_calls": 0, "cause_pred": "none"}]
    s = summarize(rows)["rules"]
    assert s["false_alarm_rate"] == 0.0 and s["overwarn_rate"] == 0.5 and s["verdict_accuracy"] == 0.5
    wrong, groups = wrong_summary(rows)
    assert len(wrong) == 1 and groups[0] == (("clean", "good", "borderline", "blur"), 1)


def test_drop_rows_only_removes_the_chosen_system_and_model(tmp_path):
    p = tmp_path / "rows.jsonl"
    rows = [{"id": "1", "system": "rules", "model": "-"}, {"id": "1", "system": "agent_checks", "model": "a"},
            {"id": "1", "system": "agent_checks", "model": "b"}]
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert drop_rows(str(p), ["agent_checks"], "a") == 1
    left = [json.loads(l) for l in p.read_text().splitlines()]
    assert [(r["system"], r["model"]) for r in left] == [("rules", "-"), ("agent_checks", "b")]
