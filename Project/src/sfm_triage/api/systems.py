"""System implementations and registry, independent of the HTTP routes.

Every runner returns (quality, recon, diagnosis, note). `note` is None normally; it is set when an AI system
could not run and the rules-only answer is shown instead.
"""
import json
import logging
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Callable, Literal, Optional

from ..agent import AgentRun, run_agent
from ..baseline import diagnose
from ..imageio import Image
from ..quality import quality_report, thresholds
from ..recon import run_reconstruction
from ..schemas import Diagnosis, QualityReport, ReconResult
from .config import settings
from .router import should_run_reconstruction

logger = logging.getLogger(__name__)

StepStatus = Literal["running", "done", "skipped", "error"]
ProgressCallback = Callable[[str, StepStatus, str], None]
RunnerResult = tuple[QualityReport, Optional[ReconResult], Diagnosis, Optional[str]]
SystemRunner = Callable[[list[Image], ProgressCallback], RunnerResult]
# Keep the registry's callable signature unchanged while allowing demo jobs a dedicated cache.
RECON_CACHE_DIR: ContextVar[Optional[str]] = ContextVar("recon_cache_dir", default=None)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
LLM_CACHE_DIR = PROJECT_ROOT / "cache" / "llm"          # shared with precompute_agent_demo: same calls, no new tokens
DEMO_AGENT_DIR = PROJECT_ROOT / "demo" / "agent"
AI_UNAVAILABLE_NOTE = "AI unavailable, showing rules only"
AGENT_MODES = ("agent_checks", "agent_recon")


def make_llm_client():
    """Groq (or whatever LLM_PROVIDER says) from .env. Few retries: on a rate limit we fall back fast."""
    from ..llm import LLMClient
    return LLMClient.from_env(cache_dir=str(LLM_CACHE_DIR), log_path=str(PROJECT_ROOT / "logs" / "llm_calls.jsonl"),
                              max_retries=2)


def _reconstruct(images: list[Image]) -> ReconResult:
    return run_reconstruction(
        images,
        work_dir=str(settings.workdir / "reconstruction"),
        cache_dir=RECON_CACHE_DIR.get() or str(settings.workdir / "reconstruction-cache"),
    )


def _quality(images: list[Image], progress_callback: ProgressCallback) -> QualityReport:
    progress_callback("quality", "running", "")
    quality = quality_report(images)
    progress_callback("quality", "done", f"Quick checks completed for {quality.n_images} images")
    return quality


def _rules_after_quality(images, quality, progress_callback, recon: Optional[ReconResult] = None):
    """The rules pipeline once the quick checks are known. A reconstruction that already ran is reused."""
    if recon is None:
        progress_callback("router", "running", "")
        run_recon = should_run_reconstruction(quality)
        progress_callback("router", "done", "Quick checks are inconclusive; reconstruction will run" if run_recon
                          else "Quick checks found a clear-cut issue; reconstruction skipped")
        if run_recon:
            progress_callback("reconstruction", "running", "")
            recon = _reconstruct(images)
            progress_callback("reconstruction", "done", f"Reconstruction finished: {recon.status}")
        else:
            progress_callback("reconstruction", "skipped", "Skipped because quick checks were clear-cut")
    progress_callback("diagnose", "running", "")
    diagnosis = diagnose(quality, recon)
    progress_callback("diagnose", "done", f"Verdict: {diagnosis.verdict}")
    return recon, diagnosis


def run_baseline(images: list[Image], progress_callback: ProgressCallback) -> RunnerResult:
    quality = _quality(images, progress_callback)
    recon, diagnosis = _rules_after_quality(images, quality, progress_callback)
    return quality, recon, diagnosis, None


def run_agent_with_tools(mode: str, images: list[Image], quality: QualityReport, client,
                         progress_callback: Optional[ProgressCallback] = None) -> AgentRun:
    """The agent from agent.py, unchanged. Its quick-check tool returns the report we already computed, and its
    reconstruction tool reports progress. Used by the live API and by precompute_agent_demo alike."""
    progress = progress_callback or (lambda *_: None)

    def recon_fn(imgs):
        progress("router", "done", "The AI asked for a 3D reconstruction")
        progress("reconstruction", "running", "")
        recon = _reconstruct(imgs)
        progress("reconstruction", "done", f"Reconstruction finished: {recon.status}")
        progress("diagnose", "running", "The AI is writing its diagnosis")
        return recon

    return run_agent(client, images, mode, quality_fn=lambda _imgs: quality, recon_fn=recon_fn)


def _fallback(images, quality, progress_callback, recon=None, reason="") -> RunnerResult:
    logger.warning("AI system unavailable (%s); showing rules only", reason)
    recon, diagnosis = _rules_after_quality(images, quality, progress_callback, recon)
    return quality, recon, diagnosis, AI_UNAVAILABLE_NOTE


def make_agent_runner(mode: str, client_factory: Callable = None) -> SystemRunner:
    def run(images: list[Image], progress_callback: ProgressCallback) -> RunnerResult:
        quality = _quality(images, progress_callback)
        progress_callback("router", "running", "The AI is reading the quick checks")
        agent_run = None
        try:
            agent_run = run_agent_with_tools(mode, images, quality, (client_factory or make_llm_client)(),
                                             progress_callback)
            if agent_run.diagnosis is None:
                raise RuntimeError(agent_run.error or "no diagnosis")
        except Exception as exc:          # rate limit, network, missing key, bad answer: any failure
            return _fallback(images, quality, progress_callback, agent_run.recon if agent_run else None, str(exc)[:200])
        if agent_run.recon is None:
            progress_callback("router", "done", "The AI decided the quick checks were enough")
            progress_callback("reconstruction", "skipped", "The AI did not need a reconstruction")
        progress_callback("diagnose", "done", f"Verdict: {agent_run.diagnosis.verdict}")
        return quality, agent_run.recon, agent_run.diagnosis, None
    return run


# ---------------- demo sets: stored agent answers, no live LLM call ----------------
def demo_agent_path(set_id: str) -> Path:
    return DEMO_AGENT_DIR / f"{set_id}.json"


def load_demo_agent(set_id: str, mode: str) -> Optional[dict[str, Any]]:
    """The stored answer, or None if missing, unreadable, or made with different quick-check thresholds."""
    try:
        data = json.loads(demo_agent_path(set_id).read_text(encoding="utf-8"))
        entry = data[mode]
        Diagnosis(**entry["diagnosis"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if data.get("quality_thresholds") != thresholds():
        logger.warning("Stored agent answer for %s used other thresholds; not using it", set_id)
        return None
    return entry


def make_demo_agent_runner(mode: str, set_id: str) -> SystemRunner:
    def run(images: list[Image], progress_callback: ProgressCallback) -> RunnerResult:
        quality = _quality(images, progress_callback)
        stored = load_demo_agent(set_id, mode)
        if stored is None:
            return _fallback(images, quality, progress_callback, reason=f"no stored answer for demo {set_id}")
        recon = None
        if stored.get("recon_used"):
            progress_callback("router", "done", "The AI asked for a 3D reconstruction (saved answer)")
            progress_callback("reconstruction", "running", "")
            recon = _reconstruct(images)            # served from demo/cache/recon, so instant
            progress_callback("reconstruction", "done", f"Reconstruction finished: {recon.status}")
        else:
            progress_callback("router", "done", "The AI decided the quick checks were enough (saved answer)")
            progress_callback("reconstruction", "skipped", "The AI did not need a reconstruction")
        progress_callback("diagnose", "running", "")
        diagnosis = Diagnosis(**stored["diagnosis"])
        progress_callback("diagnose", "done", f"Verdict: {diagnosis.verdict}")
        return quality, recon, diagnosis, None
    return run


SYSTEMS: dict[str, SystemRunner] = {
    "baseline": run_baseline,
    "agent_checks": make_agent_runner("agent_checks"),
    "agent_recon": make_agent_runner("agent_recon"),
}

SYSTEMS_INFO = [
    {"id": "baseline", "label": "Rules only", "available": True},
    {"id": "agent_checks", "label": "AI + quick checks", "available": True},
    {"id": "agent_recon", "label": "AI + reconstruction", "available": True},
]
