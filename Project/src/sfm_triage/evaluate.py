"""Evaluation: every system takes the same exam, on scenes it was never tuned on.

  python -m sfm_triage.evaluate run    --data DATA --split held_out --provider groq --model openai/gpt-oss-120b
  python -m sfm_triage.evaluate report                       # tables -> eval/summary.md and eval/summary.csv

Systems (the ablation):
  rules         System A: thresholds on the cheap checks, no AI, no reconstruction
  rules_recon   rules + ALWAYS running the reconstruction (the slow reference: what 'no router' costs)
  agent_checks  System B: LLM agent that can only use the cheap checks
  agent_recon   System C: LLM agent that may also call the reconstruction when it is unsure

Truth: 'outcome' = what the reconstruction really achieved (benchmark/results.jsonl),
       'cause'   = what was done to the photos (manifest).
Only scenes whose CLEAN set reconstructs well are used, otherwise the damage cannot explain the result.
Rows are appended after every set, so a crash or a rate limit loses nothing: run again to continue.
"""
import argparse
import csv
import json
import random
from dataclasses import asdict
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

from .agent import run_agent
from . import quality as quality_mod
from .baseline import Rules, diagnose
from .benchmark import clean_ok_bases, materialize, read_jsonl
from .quality import quality_report
from .recon import run_reconstruction

SYSTEMS = ("rules", "rules_recon", "agent_checks", "agent_recon")
VERDICTS = ("good", "borderline", "failing")


def run_system(system, images, client=None, recon_fn=run_reconstruction, rules=None):
    """-> dict with the diagnosis and the cost of getting it."""
    if system in ("rules", "rules_recon"):
        t0 = time.time()
        q = quality_report(images)
        q_sec = time.time() - t0
        rec = recon_fn(images) if system == "rules_recon" else None
        d = diagnose(q, rec, rules or Rules())
        d.system = system
        # the reconstruction is billed at the time it originally took, even when replayed from cache
        latency = round(q_sec + (rec.seconds if rec else 0.0), 2)
        return {"diagnosis": d, "latency": latency, "llm_calls": 0, "tokens": 0, "recon_used": rec is not None,
                "valid_first_try": None, "grounded": None, "error": None, "recovered_calls": 0}
    run = run_agent(client, images, system, recon_fn=recon_fn)
    q_sec = sum(t["seconds"] for t in run.trace if t["tool"] == "quality_report")
    recon_sec = run.recon.seconds if run.recon else 0.0
    return {"diagnosis": run.diagnosis, "latency": round(q_sec + recon_sec + run.llm_seconds, 2),
            "llm_calls": run.llm_calls, "tokens": run.prompt_tokens + run.completion_tokens,
            "recon_used": run.recon is not None, "valid_first_try": run.valid_first_try,
            "grounded": run.grounded, "error": run.error, "recovered_calls": run.recovered_calls}


def score_row(row, truth, out) -> dict:
    d = out["diagnosis"]
    outcome = truth["outcome"]
    pred_v = d.verdict if d else None
    return {
        "id": row["id"], "split": row["split"], "variant": row["variant"], "outcome_true": outcome,
        "cause_true": row["cause"], "verdict_pred": pred_v, "cause_pred": d.cause if d else None,
        "verdict_ok": pred_v == outcome,
        # cause is only judged where something really went wrong
        "cause_ok": (d.cause == row["cause"]) if (d and outcome != "good") else None,
        "false_alarm": (pred_v == "failing") if outcome == "good" else None,
        "miss": (pred_v == "good") if outcome == "failing" else None,
        "latency": out["latency"], "llm_calls": out["llm_calls"], "tokens": out["tokens"],
        "recon_used": out["recon_used"], "valid_first_try": out["valid_first_try"], "grounded": out["grounded"],
        "error": out["error"], "recovered_calls": out.get("recovered_calls", 0), "evidence": d.evidence if d else [], "advice": d.advice if d else "",
        "retake_images": d.retake_images if d else [],
    }


def evaluate_rows(rows, results, data_root, systems, client, out_path, recon_fn=run_reconstruction, max_side=800,
                  log=print, rules=None):
    by_id = {r["id"]: r for r in results}
    model = getattr(client, "model", None) or "-"
    done = {(r["id"], r["system"], r.get("model", "-")) for r in read_jsonl(out_path)}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    cache = {}
    for n, row in enumerate(rows, 1):
        for system in systems:
            m = model if system.startswith("agent") else "-"
            if (row["id"], system, m) in done:
                continue
            if row["id"] not in cache:
                cache = {row["id"]: materialize(row, data_root, max_side)}
            rec = score_row(row, by_id[row["id"]], run_system(system, cache[row["id"]], client, recon_fn, rules))
            rec["system"], rec["model"] = system, m
            with open(out_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            log(f"[{n}/{len(rows)}] {row['id']} {system}: pred={rec['verdict_pred']} true={rec['outcome_true']} "
                f"tokens={rec['tokens']} {rec['latency']}s" + (f" ERROR {rec['error']}" if rec["error"] else ""))


def _rate(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 3) if xs else None


def summarize(rows: list[dict]) -> dict:
    out = {}
    groups = sorted({(x["system"], x.get("model", "-")) for x in rows}, key=lambda g: (SYSTEMS.index(g[0]), g[1]))
    for system, model in groups:
        r = [x for x in rows if x["system"] == system and x.get("model", "-") == model]
        label = system if model == "-" else f"{system} [{model}]"
        conf = Counter((x["outcome_true"], x["verdict_pred"] or "none") for x in r)
        by_var = defaultdict(list)
        for x in r:
            by_var[x["variant"]].append(x["verdict_ok"])
        out[label] = {
            "n": len(r),
            "verdict_accuracy": _rate([x["verdict_ok"] for x in r]),
            "cause_accuracy": _rate([x["cause_ok"] for x in r]),
            "false_alarm_rate": _rate([x["false_alarm"] for x in r]),
            "miss_rate": _rate([x["miss"] for x in r]),
            # a 'good' set called borderline is not a false alarm (that means 'failing') but it is still a needless warning
            "overwarn_rate": _rate([x["verdict_pred"] != "good" for x in r if x["outcome_true"] == "good"]),
            "error_rate": _rate([x["error"] is not None for x in r]),
            "valid_first_try": _rate([x["valid_first_try"] for x in r]),
            "grounded": _rate([x["grounded"] for x in r]),
            "reconstruction_rate": _rate([x["recon_used"] for x in r]),
            "median_latency_s": round(statistics.median(x["latency"] for x in r), 2),
            "mean_tokens": round(statistics.mean(x["tokens"] for x in r)),
            "mean_llm_calls": round(statistics.mean(x["llm_calls"] for x in r), 2),
            "recovered_calls": sum(x.get("recovered_calls", 0) for x in r),
            "by_variant": {v: _rate(a) for v, a in sorted(by_var.items())},
            "confusion": {f"{t}->{p}": c for (t, p), c in sorted(conf.items())},
        }
    return out


def to_markdown(s: dict) -> str:
    cols = [("n", "n"), ("verdict_accuracy", "Verdict acc."), ("cause_accuracy", "Cause acc."),
            ("false_alarm_rate", "False alarms"), ("overwarn_rate", "Over-warn"), ("miss_rate", "Misses"), ("error_rate", "Errors"),
            ("valid_first_try", "Valid 1st try"), ("grounded", "Grounded"), ("reconstruction_rate", "Ran recon"),
            ("median_latency_s", "Median s"), ("mean_tokens", "Tokens/req"), ("mean_llm_calls", "LLM calls"), ("recovered_calls", "Recovered")]
    f = lambda v: "-" if v is None else v
    lines = ["| System | " + " | ".join(c[1] for c in cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for sys_, d in s.items():
        lines.append(f"| {sys_} | " + " | ".join(str(f(d[c[0]])) for c in cols) + " |")
    variants = sorted({v for d in s.values() for v in d["by_variant"]})
    lines += ["", "Verdict accuracy by variant:", "", "| System | " + " | ".join(variants) + " |", "|---" * (len(variants) + 1) + "|"]
    for sys_, d in s.items():
        lines.append(f"| {sys_} | " + " | ".join(str(f(d["by_variant"].get(v))) for v in variants) + " |")
    lines += ["", "Confusion (true outcome -> predicted verdict):", ""]
    for sys_, d in s.items():
        lines.append(f"- **{sys_}**: " + ", ".join(f"{k}: {v}" for k, v in d["confusion"].items()))
    return "\n".join(lines) + "\n"


def pick_sample(rows: list[dict], n: int, seed: int = 0) -> list[dict]:
    """n sets chosen at random (fixed seed) from ALL scenes and variants, kept in manifest order.
    Taking the first n would cover only one or two scenes, because the manifest is ordered scene by scene."""
    if not n or n >= len(rows):
        return rows
    chosen = set(r["id"] for r in random.Random(seed).sample(rows, n))
    return [r for r in rows if r["id"] in chosen]


def drop_rows(rows_path, systems, model) -> int:
    """Remove saved rows of the given systems (agent rows only for the given model) so they are recomputed."""
    rows = read_jsonl(rows_path)
    keep = [r for r in rows if not (r["system"] in systems and
                                    r.get("model", "-") == (model if r["system"].startswith("agent") else "-"))]
    Path(rows_path).write_text("".join(json.dumps(r) + "\n" for r in keep))
    return len(rows) - len(keep)


def wrong_summary(rows: list[dict]):
    """Group the wrong verdicts so a pattern is visible: (count, variant, true outcome, predicted, predicted cause)."""
    wrong = [r for r in rows if not r["verdict_ok"]]
    groups = Counter((r["variant"], r["outcome_true"], r["verdict_pred"], r["cause_pred"]) for r in wrong)
    return wrong, groups.most_common()


def cmd_errors(a):
    rows = [r for r in read_jsonl(a.rows) if r["system"] == a.system and (a.split == "any" or r["split"] == a.split)
            and (not a.model or r.get("model", "-") == a.model)]
    wrong, groups = wrong_summary(rows)
    print(f"{a.system}: {len(wrong)}/{len(rows)} wrong verdicts (split={a.split})\n")
    print("count | variant | true outcome -> predicted verdict | predicted cause")
    for (variant, true, pred, cause), n in groups:
        print(f"{n:5d} | {variant} | {true} -> {pred} | {cause}")
    print("\nexamples (what the system based its answer on):")
    for r in wrong[: a.show]:
        print(f"- {r['id']}: true={r['outcome_true']} pred={r['verdict_pred']} cause={r['cause_pred']}")
        for e in r["evidence"]:
            print(f"    {e}")


def check_config(path, cfg: dict, fresh: bool):
    """Saved rows are only valid for the thresholds they were made with. Refuse to mix them silently."""
    p = Path(path)
    if p.exists() and not fresh:
        old = json.loads(p.read_text())
        if old.get("rules") != cfg["rules"] or old.get("quality") != cfg["quality"]:
            raise SystemExit("The thresholds changed since the last run on this split, so the saved rows are stale.\n"
                             "Run again with --fresh (it deletes the saved rows of the systems you are running).")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cfg, indent=2))


def cmd_report(a):
    split = getattr(a, "split", "held_out")
    rows = [r for r in read_jsonl(a.rows) if split == "any" or r["split"] == split]
    s = summarize(rows)
    md = f"Split: {split}  ({len(rows)} rows)\n\n" + to_markdown(s)
    base = Path(a.report)
    out_md = base.with_name(f"{base.stem}_{split}{base.suffix}")      # eval/summary_dev.md, eval/summary_held_out.md
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md)
    with open(out_md.with_suffix(".csv"), "w", newline="") as f:
        w = csv.writer(f)
        keys = [k for k in next(iter(s.values())) if k not in ("by_variant", "confusion")] if s else []
        w.writerow(["system"] + keys)
        for name, d in s.items():
            w.writerow([name] + [d[k] for k in keys])
    print(md)
    print(f"saved {out_md} and {out_md.with_suffix('.csv')}")


def cmd_run(a):
    manifest = read_jsonl(a.manifest)
    results = read_jsonl(a.results)
    ok = clean_ok_bases(results)
    have = {r["id"] for r in results}
    rows = [r for r in manifest if r["id"] in have and r["id"].rsplit("__", 1)[0] in ok
            and (a.split == "any" or r["split"] == a.split)]
    if a.variants:
        rows = [r for r in rows if r["variant"] in a.variants.split(",")]
    rows = pick_sample(rows, a.sample)[: a.limit or None]
    systems = a.systems.split(",")
    client = None
    if any(s.startswith("agent") for s in systems):
        from .llm import LLMClient
        client = LLMClient.from_env(a.provider, a.model)
    if a.fresh:
        n = drop_rows(a.rows, systems, client.model if client else "-")
        print(f"--fresh: removed {n} saved rows of {systems}; they will be recomputed")
    rules = Rules(**json.loads(Path(a.rules_file).read_text())) if a.rules_file else Rules()
    cfg = {"split": a.split, "rules": asdict(rules), "quality": quality_mod.thresholds(),
           "model": getattr(client, "model", None), "systems": systems}
    check_config(Path(a.report).with_name(f"config_{a.split}.json"), cfg, a.fresh)
    print(f"{len(rows)} sets x {len(systems)} systems (split={a.split}); already done rows are skipped")
    evaluate_rows(rows, results, a.data, systems, client, a.rows, max_side=a.max_side, rules=rules)
    cmd_report(a)


def main():
    ap = argparse.ArgumentParser(prog="sfm_triage.evaluate")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "report"):
        s = sub.add_parser(name)
        s.add_argument("--rows", default="eval/rows.jsonl")
        s.add_argument("--report", default="eval/summary.md")
    r = sub.choices["run"]
    r.add_argument("--data", required=True)
    r.add_argument("--manifest", default="benchmark/manifest.jsonl")
    r.add_argument("--results", default="benchmark/results.jsonl")
    r.add_argument("--split", choices=["any", "dev", "held_out"], default="held_out")
    r.add_argument("--systems", default=",".join(SYSTEMS))
    r.add_argument("--variants", default="")
    r.add_argument("--limit", type=int, default=0, help="first N sets (all from one or two scenes: only for a quick try)")
    r.add_argument("--sample", type=int, default=0, help="N sets spread randomly over all scenes (fixed seed): use this to save tokens")
    r.add_argument("--provider", default=None)
    r.add_argument("--model", default=None)
    r.add_argument("--max-side", type=int, default=800)
    r.add_argument("--rules-file", default="", help="JSON file with baseline thresholds (fields of baseline.Rules)")
    r.add_argument("--fresh", action="store_true",
                   help="delete saved rows of the chosen systems first (use after changing a prompt or threshold)")
    sub.choices["report"].add_argument("--split", choices=["any", "dev", "held_out"], default="held_out")
    e = sub.add_parser("errors", help="list wrong verdicts with their evidence (use --split dev when tuning)")
    e.add_argument("--rows", default="eval/rows.jsonl")
    e.add_argument("--system", default="rules")
    e.add_argument("--model", default="")
    e.add_argument("--split", choices=["any", "dev", "held_out"], default="dev")
    e.add_argument("--show", type=int, default=10)
    a = ap.parse_args()
    {"run": cmd_run, "report": cmd_report, "errors": cmd_errors}[a.cmd](a)


if __name__ == "__main__":
    main()
