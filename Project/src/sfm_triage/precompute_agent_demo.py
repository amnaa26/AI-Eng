"""Save the AI diagnosis of every demo set, so the demo never makes a live LLM call.

  python -m sfm_triage.precompute_agent_demo                 # all demo sets, agent_checks and agent_recon

Writes demo/agent/<set_id>.json. Each answer comes from exactly the code the live API runs (same images, same
quick checks, same agent), and every LLM call goes through the disk cache in cache/llm: running this again costs
no tokens for sets already done. If a call fails (e.g. the daily rate limit), the old saved answer is kept and the
command reports what is missing; run it again later.

Run it with the same SFM_* threshold settings as the API server: a saved answer is only used when the
thresholds match.
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from .api.systems import AGENT_MODES, DEMO_AGENT_DIR, PROJECT_ROOT, RECON_CACHE_DIR, make_llm_client, \
    run_agent_with_tools
from .imageio import load_images
from .quality import quality_report, thresholds


def _folder(demo_dir: Path, entry: dict) -> Path:
    rel = Path(entry["folder"])            # same rule as the API: "sets/x" or "demo/sets/x"
    return demo_dir.parent / rel if rel.parts and rel.parts[0].lower() == demo_dir.name.lower() else demo_dir / rel


def precompute(demo_dir: Path, out_dir: Path, client_factory=make_llm_client, modes=AGENT_MODES, only=None,
               log=print) -> list[str]:
    """Returns the list of '<set_id>/<mode>' that could not be computed."""
    manifest = json.loads((demo_dir / "manifest.json").read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    client = client_factory()
    missing = []
    token = RECON_CACHE_DIR.set(str(demo_dir / "cache" / "recon"))
    try:
        for entry in manifest:
            set_id = entry["id"]
            if only and set_id not in only:
                continue
            images = load_images(_folder(demo_dir, entry))       # exactly what the API loads for a demo job
            quality = quality_report(images)
            path = out_dir / f"{set_id}.json"
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                data = {}
            if data.get("quality_thresholds") not in (None, thresholds()):
                data = {}                                         # old answers made with other thresholds
            data.update(set_id=set_id, model=getattr(client, "model", None), quality_thresholds=thresholds())
            for mode in modes:
                try:
                    run = run_agent_with_tools(mode, images, quality, client)
                except Exception as exc:          # rate limit, network
                    run, err = None, str(exc)[:200]
                if run is None or run.diagnosis is None:
                    missing.append(f"{set_id}/{mode}")
                    log(f"{set_id} {mode}: FAILED ({err if run is None else run.error}); "
                        f"{'kept old answer' if mode in data else 'no answer saved'}")
                    continue
                data[mode] = {
                    "diagnosis": run.diagnosis.model_dump(mode="json"),
                    "recon_used": run.recon is not None,
                    "valid_first_try": run.valid_first_try, "grounded": run.grounded,
                    "llm_calls": run.llm_calls, "tokens": run.prompt_tokens + run.completion_tokens,
                    "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                }
                log(f"{set_id} {mode}: {run.diagnosis.verdict} / {run.diagnosis.cause} "
                    f"(recon {'yes' if run.recon else 'no'}, {data[mode]['tokens']} tokens incl. cached)")
            path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    finally:
        RECON_CACHE_DIR.reset(token)
    return missing


def main():
    ap = argparse.ArgumentParser(prog="sfm_triage.precompute_agent_demo")
    ap.add_argument("--demo-dir", default=str(PROJECT_ROOT / "demo"))
    ap.add_argument("--out", default=str(DEMO_AGENT_DIR))
    ap.add_argument("--only", default="", help="comma list of demo set ids (default: all)")
    a = ap.parse_args()
    print(f"quick-check thresholds: {thresholds()}  (the API server must use the same)")
    missing = precompute(Path(a.demo_dir), Path(a.out), only=set(a.only.split(",")) if a.only else None)
    if missing:
        print(f"\n{len(missing)} answers missing: {missing}\nRun the same command again later (cached calls are free).")
        sys.exit(1)
    print("\nall demo answers saved")


if __name__ == "__main__":
    main()
