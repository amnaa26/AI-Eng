"""Fair comparison: every system scored on exactly the same photo sets.

  python -m sfm_triage.paired --rows eval/rows.jsonl eval/rows_v2.jsonl --split held_out

Only set ids that have a row for EVERY chosen system are used, so the numbers can be compared side by side.
Each verdict accuracy comes with a 95% Wilson interval: with ~17-20 sets the true value can be far from the
measured one, and the interval shows how far.
"""
import argparse
import json
import math
import statistics
from collections import Counter
from pathlib import Path

from .benchmark import read_jsonl

SYSTEMS = ("rules", "rules_recon", "agent_checks", "agent_recon")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for k successes out of n. Behaves well for small n and for 0/n or n/n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, mid - half), min(1.0, mid + half))


def _rate(xs):
    xs = [x for x in xs if x is not None]
    return (sum(xs), len(xs))


def load(paths, split, model=None):
    """{system: {id: row}}. Agent rows can be limited to one model; a later file wins on duplicates."""
    out = {}
    for p in paths:
        for r in read_jsonl(p):
            if split != "any" and r["split"] != split:
                continue
            if model and r["system"].startswith("agent") and r.get("model") != model:
                continue
            out.setdefault(r["system"], {})[r["id"]] = r
    return out


def common_ids(by_system, systems) -> list[str]:
    sets = [set(by_system.get(s, {})) for s in systems]
    return sorted(set.intersection(*sets)) if sets else []


def summarize(by_system, systems, ids) -> dict:
    res = {}
    for s in systems:
        rows = [by_system[s][i] for i in ids]
        good = [r for r in rows if r["outcome_true"] == "good"]
        failing = [r for r in rows if r["outcome_true"] == "failing"]
        k, n = _rate([r["verdict_ok"] for r in rows])
        res[s] = {
            "n": n,
            "verdict_correct": k,
            "verdict_accuracy": k / n if n else None,
            "verdict_ci95": wilson(k, n),
            "cause": _rate([r["cause_ok"] for r in rows]),
            "over_warn": _rate([r["verdict_pred"] != "good" for r in good]),
            "false_alarm": _rate([r["verdict_pred"] == "failing" for r in good]),
            "miss": _rate([r["verdict_pred"] == "good" for r in failing]),
            "ran_recon": _rate([bool(r["recon_used"]) for r in rows]),
            "errors": sum(r["error"] is not None for r in rows),
            "median_seconds": statistics.median(r["latency"] for r in rows) if rows else None,
            "tokens_per_request": statistics.mean(r["tokens"] for r in rows) if rows else None,
        }
    return res


def _frac(t):
    k, n = t
    return f"{k / n:.3f} ({k}/{n})" if n else "-"


def to_markdown(res, ids, by_system) -> str:
    lines = [f"Same {len(ids)} sets for every system.", "",
             "| System | n | Verdict acc. | 95% interval | Cause acc. | Over-warn | False alarm | Miss | Ran recon "
             "| Median s | Tokens/req |", "|---" * 11 + "|"]
    for s, d in res.items():
        lo, hi = d["verdict_ci95"]
        lines.append(f"| {s} | {d['n']} | {d['verdict_accuracy']:.3f} ({d['verdict_correct']}/{d['n']}) | "
                     f"{lo:.2f} - {hi:.2f} | {_frac(d['cause'])} | {_frac(d['over_warn'])} | {_frac(d['false_alarm'])} | "
                     f"{_frac(d['miss'])} | {_frac(d['ran_recon'])} | {d['median_seconds']:.1f} | {d['tokens_per_request']:.0f} |")
    first = by_system[next(iter(res))]
    outcomes = Counter(first[i]["outcome_true"] for i in ids)
    variants = Counter(first[i]["variant"] for i in ids)
    scenes = Counter(i.split("__")[1] for i in ids)
    lines += ["", f"True outcomes: {dict(outcomes)}", f"Variants: {dict(sorted(variants.items()))}",
              f"Scenes: {dict(sorted(scenes.items()))}", "", "Right verdicts per scene:", "",
              "| System | " + " | ".join(sorted(scenes)) + " |", "|---" * (len(scenes) + 1) + "|"]
    for s in res:
        cells = []
        for sc in sorted(scenes):
            rs = [by_system[s][i] for i in ids if i.split("__")[1] == sc]
            cells.append(f"{sum(r['verdict_ok'] for r in rs)}/{len(rs)}")
        lines.append(f"| {s} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(prog="sfm_triage.paired")
    ap.add_argument("--rows", nargs="+", default=["eval/rows.jsonl", "eval/rows_v2.jsonl"])
    ap.add_argument("--split", choices=["any", "dev", "held_out"], default="held_out")
    ap.add_argument("--systems", default=",".join(SYSTEMS))
    ap.add_argument("--model", default="", help="only agent rows of this model")
    ap.add_argument("--out", default="", help="also save the table here (markdown)")
    a = ap.parse_args()
    systems = a.systems.split(",")
    by_system = load(a.rows, a.split, a.model or None)
    for s in systems:
        print(f"{s}: {len(by_system.get(s, {}))} rows on split={a.split}")
    ids = common_ids(by_system, systems)
    if not ids:
        raise SystemExit("no set has a row for every system")
    md = to_markdown(summarize(by_system, systems, ids), ids, by_system)
    print("\n" + md)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(md)
        Path(a.out).with_suffix(".ids.json").write_text(json.dumps(ids, indent=1))
        print(f"saved {a.out}")


if __name__ == "__main__":
    main()
