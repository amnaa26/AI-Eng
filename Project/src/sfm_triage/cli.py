"""Command line: diagnose one photo folder with the rule-based baseline.

    python -m sfm_triage.cli diagnose --images path/to/photos
    python -m sfm_triage.cli diagnose --images path/to/photos --recon
"""
import argparse
import json
import time

from .baseline import diagnose
from .imageio import load_images
from .quality import quality_report
from .recon import run_reconstruction


def main():
    ap = argparse.ArgumentParser(prog="sfm_triage")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("diagnose")
    d.add_argument("--images", required=True)
    d.add_argument("--max-side", type=int, default=1000)
    d.add_argument("--recon", action="store_true", help="also run the (slow) reconstruction tool")
    d.add_argument("--show-quality", action="store_true")
    g = sub.add_parser("agent", help="diagnose with the LLM agent (needs an API key in .env)")
    g.add_argument("--images", required=True)
    g.add_argument("--max-side", type=int, default=1000)
    g.add_argument("--mode", choices=["agent_checks", "agent_recon"], default="agent_recon")
    a = ap.parse_args()

    if a.cmd == "agent":
        from .agent import run_agent
        from .llm import LLMClient
        images = load_images(a.images, a.max_side)
        run = run_agent(LLMClient.from_env(), images, a.mode)
        print(f"[{run.seconds}s, {run.llm_calls} LLM calls, {run.prompt_tokens}+{run.completion_tokens} tokens, "
              f"valid_first_try={run.valid_first_try}, grounded={run.grounded}]")
        for t in run.trace:
            print(f"  step {t['step']}: {t['tool']} ({t['seconds']}s)")
        print(run.error or run.diagnosis.model_dump_json(indent=2))
        return

    images = load_images(a.images, a.max_side)
    if len(images) < 3:
        raise SystemExit(f"Need at least 3 images, found {len(images)}.")
    t0 = time.time()
    q = quality_report(images)
    t_q = time.time() - t0
    recon = run_reconstruction(images) if a.recon else None
    result = diagnose(q, recon)
    if a.show_quality:
        print(json.dumps(q.model_dump(exclude={"per_image"}), indent=2))
    print(f"[quality checks: {t_q:.1f}s]" + (f" [reconstruction: {recon.seconds}s, cached={recon.cached}]" if recon else ""))
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
