import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from mini_dataset import mini_root  # noqa: F401  (pytest fixture)
from sfm_triage.baseline import Rules
from sfm_triage.benchmark import build_manifest
from sfm_triage.evaluate import check_config, cmd_report, evaluate_rows, pick_sample

SRC = str(Path(__file__).resolve().parent.parent / "src")


def _row(split, system="rules", ok=True):
    return {"id": f"{split}-{system}-{ok}", "split": split, "system": system, "model": "-", "variant": "clean",
            "outcome_true": "good", "verdict_pred": "good" if ok else "borderline", "verdict_ok": ok, "cause_ok": None,
            "false_alarm": False, "miss": None, "error": None, "valid_first_try": None, "grounded": None,
            "recon_used": False, "latency": 1.0, "tokens": 0, "llm_calls": 0, "cause_pred": "none"}


def test_report_is_written_per_split_and_never_mixes_them(tmp_path):
    rows = tmp_path / "rows.jsonl"
    rows.write_text("".join(json.dumps(r) + "\n" for r in [_row("dev"), _row("dev", ok=False), _row("held_out")]))
    cmd_report(NS(rows=str(rows), report=str(tmp_path / "summary.md"), split="dev"))
    cmd_report(NS(rows=str(rows), report=str(tmp_path / "summary.md"), split="held_out"))
    dev = (tmp_path / "summary_dev.md").read_text()
    held = (tmp_path / "summary_held_out.md").read_text()
    assert "Split: dev  (2 rows)" in dev and "| rules | 2 |" in dev
    assert "Split: held_out  (1 rows)" in held and "| rules | 1 |" in held
    assert (tmp_path / "summary_dev.csv").exists() and (tmp_path / "summary_held_out.csv").exists()


def test_config_guard_blocks_stale_rows_unless_fresh(tmp_path):
    p = tmp_path / "config_dev.json"
    cfg = {"rules": {"a": 1}, "quality": {"BLUR_LOW": 60.0}, "model": None, "systems": ["rules"]}
    check_config(p, cfg, fresh=False)                                   # first run: writes the config
    check_config(p, {**cfg, "systems": ["rules", "agent_checks"]}, fresh=False)    # other systems/model: fine
    changed = {**cfg, "quality": {"BLUR_LOW": 30.0}}
    with pytest.raises(SystemExit):
        check_config(p, changed, fresh=False)
    check_config(p, changed, fresh=True)                                # --fresh accepts and records the new values
    check_config(p, changed, fresh=False)


def test_quality_thresholds_can_be_overridden_by_environment():
    out = subprocess.run([sys.executable, "-c", "import sfm_triage.quality as q; print(q.thresholds())"],
                         env={**os.environ, "PYTHONPATH": SRC, "SFM_BLUR_LOW": "123", "SFM_ISOLATED_MATCHES": "7"},
                         capture_output=True, text=True, check=True).stdout
    assert "'BLUR_LOW': 123.0" in out and "'ISOLATED_MATCHES': 7" in out and "'DARK_LOW': 50.0" in out


def test_custom_rules_change_the_baseline_verdict(mini_root, tmp_path):  # noqa: F811
    rows = build_manifest(mini_root / "train_labels.csv", k=6, max_scenes=1, variants=["blur"])
    results = [{"id": rows[0]["id"], "variant": "blur", "outcome": "failing"}]
    outs = {}
    for name, rules in (("default", None), ("lenient", Rules(blur_fraction_borderline=1.1, blur_fraction_failing=1.1))):
        out = tmp_path / f"{name}.jsonl"
        evaluate_rows(rows, results, mini_root, ["rules"], None, str(out), log=lambda *_: None, rules=rules)
        outs[name] = json.loads(out.read_text().splitlines()[0])
    assert outs["default"]["verdict_pred"] == "failing" and outs["lenient"]["verdict_pred"] != "failing"


def test_sample_is_deterministic_spread_out_and_in_order():
    rows = [{"id": f"s{s}__{v}"} for s in range(5) for v in range(8)]
    a, b = pick_sample(rows, 12), pick_sample(rows, 12)
    assert a == b and len(a) == 12 and [r["id"] for r in a] == sorted((r["id"] for r in a), key=[x["id"] for x in rows].index)
    assert len({r["id"].split("__")[0] for r in a}) >= 4            # spread over the scenes, not just the first one or two
    assert pick_sample(rows, 0) == rows and pick_sample(rows, 99) == rows
