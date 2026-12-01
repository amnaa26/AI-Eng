import json
import math

from sfm_triage.paired import common_ids, load, summarize, wilson


def test_wilson_known_values():
    lo, hi = wilson(17, 20)                       # textbook check: 0.85 -> about 0.64 - 0.95
    assert round(lo, 3) == 0.640 and round(hi, 3) == 0.948
    lo, hi = wilson(20, 20)                       # a perfect score is not "certainly 100%"
    assert hi == 1.0 and 0.83 < lo < 0.84
    assert wilson(0, 10)[0] == 0.0
    assert all(math.isnan(x) for x in wilson(0, 0))


def _row(i, system, outcome, pred, model="-", **kw):
    r = {"id": f"ds__sc{i % 2}__b0__v", "split": "held_out", "variant": "v", "system": system, "model": model,
         "outcome_true": outcome, "verdict_pred": pred, "verdict_ok": outcome == pred, "cause_ok": None,
         "recon_used": False, "error": None, "latency": 1.0, "tokens": 0}
    r["id"] = f"ds__sc{i % 2}__b{i}__v"
    r.update(kw)
    return r


def test_only_sets_scored_by_every_system_are_used(tmp_path):
    a = [_row(i, "rules", "good", "good") for i in range(4)]
    b = [_row(i, "agent_checks", "good", "borderline", model="m", tokens=100) for i in range(3)]   # one missing
    b.append(_row(9, "agent_checks", "good", "good", model="other"))                                  # other model
    pa, pb = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    pa.write_text("".join(json.dumps(r) + "\n" for r in a))
    pb.write_text("".join(json.dumps(r) + "\n" for r in b))
    by = load([pa, pb], "held_out", model="m")
    ids = common_ids(by, ["rules", "agent_checks"])
    assert len(ids) == 3
    s = summarize(by, ["rules", "agent_checks"], ids)
    assert s["rules"]["n"] == 3 and s["rules"]["verdict_accuracy"] == 1.0
    assert s["agent_checks"]["over_warn"] == (3, 3) and s["agent_checks"]["false_alarm"] == (0, 3)
    assert s["agent_checks"]["tokens_per_request"] == 100
