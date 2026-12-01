"""Systems B and C: the LLM agent.

The agent gets tools, decides which to call, reads their output and must return a Diagnosis as JSON.
  agent_checks : may call quality_report only                (System B)
  agent_recon  : may call quality_report and run_reconstruction (System C)

Safeguards (these are the 'AI engineering' part, each one is measured in the evaluation):
  - the answer must parse and pass the Diagnosis schema; if not, ONE repair attempt, and we record
    that it was not valid on the first try
  - grounding check: every number in `evidence` must appear in a tool output, and `retake_images`
    must be real image names; otherwise ONE repair attempt, and we record it
  - a hard limit on steps, so a confused model cannot loop forever
"""
import json
import re
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

from pydantic import ValidationError

from .baseline import Rules
from .imageio import Image
from .quality import quality_report
from .recon import run_reconstruction
from .schemas import Diagnosis, QualityReport, ReconResult

# The agent's calibration guide uses the same cut-offs as the rule baseline, so the two cannot drift apart.
_R = Rules()

CALIBRATION = f"""How to read quality_report (a fraction is a share of the photos: 0.0 = none, 1.0 = all):
- blur_low_fraction (blurry photos): below {_R.blur_fraction_borderline} is normal; {_R.blur_fraction_borderline} up to {_R.blur_fraction_failing} is a risk (borderline); {_R.blur_fraction_failing} or more is a serious problem (failing).
- dark_fraction (too dark photos): below {_R.dark_fraction_borderline} is normal; {_R.dark_fraction_borderline} up to {_R.dark_fraction_failing} is a risk (borderline); {_R.dark_fraction_failing} or more is a serious problem (failing).
- isolated_fraction (photos that barely match any other photo): below {_R.isolated_fraction_borderline} is normal; {_R.isolated_fraction_borderline} up to {_R.isolated_fraction_failing} is a risk (borderline); {_R.isolated_fraction_failing} or more is a serious problem (failing). This is a rough check: it can miss a real overlap problem.
- near_duplicate_pairs (pairs of almost identical photos): duplicates alone do NOT break a reconstruction, even when there are many. Never lower the verdict only because of them. You may suggest removing them in the advice.
- blur_median, brightness_median, overlap_median: background information only. Do not judge the set from them alone.
If no problem reaches its risk level, the verdict is "good" with cause "none". Do not warn "just in case": a needless warning is a mistake too. A few flagged photos below the risk level do not change the verdict."""

SYSTEM_PROMPT = """You diagnose whether a set of photos will work for 3D reconstruction (Structure-from-Motion).
You have tools. Rules:
1. ALWAYS call quality_report first. It is cheap.
2. {recon_rule}
3. Use ONLY facts from tool outputs. Never invent numbers or image names. In "evidence", copy numbers exactly as the tool wrote them (no percentages, no rounding, no sums) and do not quote the cut-off numbers from the guide below.
4. When done, reply with ONLY one JSON object, no other text, with exactly these keys:
{{"verdict": "good" | "borderline" | "failing",
  "cause": "none" | "blur" | "dark" | "low_overlap" | "duplicates" | "other",
  "evidence": [short strings, each quoting numbers from the tool outputs],
  "advice": "plain-language advice for a non-expert: what to retake or change and how",
  "retake_images": [image names from the tool outputs that should be retaken]}}
Meaning: good = will probably reconstruct; borderline = might, with risk; failing = will probably fail.
Your final answer is plain text containing that JSON object. It is NOT a tool call: never call a tool named "json" or any tool that is not listed.
cause is the MAIN problem ("none" only when verdict is good). "low_overlap" also covers photos that match no other photo.

{guide}"""

RECON_RULE = (
    "After quality_report, decide if it is conclusive. It is conclusive ONLY if blur_low_fraction >= "
    f"{_R.blur_fraction_failing}, dark_fraction >= {_R.dark_fraction_failing} or isolated_fraction >= "
    f"{_R.isolated_fraction_failing}: then answer \"failing\" without a reconstruction, because it is slow. "
    "In EVERY other case (including when everything looks fine) you MUST call run_reconstruction before answering, "
    "because the cheap checks can miss problems.\n"
    "How to read its result: it is your strongest evidence for the verdict. registered_fraction "
    f"{_R.recon_good_fraction} or more = good; {_R.recon_border_fraction} up to {_R.recon_good_fraction} = borderline; "
    f"below {_R.recon_border_fraction} = failing. Use quality_report to name the cause. If the reconstruction is weak "
    "and no check explains it, the cause is \"low_overlap\". If status is \"error\", the tool itself broke: "
    "decide from quality_report alone.")
NO_RECON_RULE = "You cannot run a reconstruction; decide from quality_report alone."

TOOL_SPECS = {
    "quality_report": {"type": "function", "function": {
        "name": "quality_report",
        "description": "Cheap checks on the uploaded photos: blur, darkness, duplicates, overlap. Fast.",
        "parameters": {"type": "object", "properties": {}}}},
    "run_reconstruction": {"type": "function", "function": {
        "name": "run_reconstruction",
        "description": "Run a real 3D reconstruction (SfM). Slow (tens of seconds). Returns how many photos were registered.",
        "parameters": {"type": "object", "properties": {}}}},
}


@dataclass
class AgentRun:
    diagnosis: Optional[Diagnosis]
    quality: Optional[QualityReport] = None
    recon: Optional[ReconResult] = None
    trace: list = field(default_factory=list)       # [{step, tool, seconds, summary}]
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    recovered_calls: int = 0       # model replies rebuilt from a provider error (their token counts are unknown)
    llm_seconds: float = 0.0       # time spent waiting for the model (original latency, even if replayed from cache)
    valid_first_try: bool = False
    grounded: bool = False
    repaired: bool = False
    error: Optional[str] = None
    seconds: float = 0.0


def summarize_quality(q: QualityReport, max_names: int = 12) -> dict:
    """Compact view for the LLM: no per-image table, only flagged image names."""
    d = q.model_dump(exclude={"per_image"})
    # counted before the name list is cut short, so the model never has to count or divide
    d["isolated_fraction"] = round(len(q.isolated_images) / max(q.n_images, 1), 2)
    for k in ("isolated_images", "blurry_images", "dark_images"):
        d[k] = d[k][:max_names]
    return d


def extract_json(text: str) -> dict:
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            raise
        return json.loads(m.group(0))


def _numbers(s: str) -> set[str]:
    return set(re.findall(r"\d+(?:\.\d+)?", s))


def grounding_problems(d: Diagnosis, tool_outputs: list[str], image_names: set[str]) -> list[str]:
    seen = _numbers(" ".join(tool_outputs))
    problems = []
    for e in d.evidence:
        bad = sorted(n for n in _numbers(e) if n not in seen)
        if bad:
            problems.append(f"evidence '{e}' contains numbers not found in any tool output: {bad}")
    unknown = [n for n in d.retake_images if n not in image_names]
    if unknown:
        problems.append(f"retake_images has names that are not in the photo set: {unknown}")
    return problems


def system_prompt(mode: str) -> str:
    return SYSTEM_PROMPT.format(recon_rule=RECON_RULE if mode == "agent_recon" else NO_RECON_RULE, guide=CALIBRATION)


def run_agent(client, images: list[Image], mode: str = "agent_recon", max_steps: int = 4,
              recon_fn: Callable = run_reconstruction, quality_fn: Callable = quality_report) -> AgentRun:
    assert mode in ("agent_checks", "agent_recon")
    t_start = time.time()
    names = {n for n, _ in images}
    tools = [TOOL_SPECS["quality_report"]] + ([TOOL_SPECS["run_reconstruction"]] if mode == "agent_recon" else [])
    allowed = {t["function"]["name"] for t in tools}
    messages = [
        {"role": "system", "content": system_prompt(mode)},
        {"role": "user", "content": f"A user uploaded {len(images)} photos. Diagnose the set."},
    ]
    run = AgentRun(diagnosis=None)
    outputs: list[str] = []
    used: list[str] = []

    def ask():
        r = client.chat(messages, tools=tools)
        run.llm_calls += 1
        run.prompt_tokens += (r.get("usage") or {}).get("prompt", 0)
        run.completion_tokens += (r.get("usage") or {}).get("completion", 0)
        run.llm_seconds += r.get("orig_seconds", r.get("seconds", 0.0))
        run.recovered_calls += 1 if r.get("recovered") else 0
        return r

    def finish(error=None):
        run.error = error
        run.seconds = round(time.time() - t_start, 2)
        return run

    for step in range(max_steps):
        r = ask()
        calls = r.get("tool_calls") or []
        if calls:
            messages.append({"role": "assistant", "content": r.get("content"), "tool_calls": [
                {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c.get("arguments") or "{}"}}
                for c in calls]})
            for c in calls:
                t0 = time.time()
                name = c["name"]
                if name not in allowed:
                    out = {"error": f"tool {name} is not available"}
                elif name == "quality_report":
                    run.quality = quality_fn(images)
                    out = summarize_quality(run.quality)
                else:
                    run.recon = recon_fn(images)
                    out = run.recon.model_dump(exclude={"cloud_file", "error"})
                if name in allowed:
                    used.append(name)
                text = json.dumps(out)
                outputs.append(text)
                run.trace.append({"step": len(run.trace) + 1, "tool": name, "seconds": round(time.time() - t0, 2),
                                  "summary": text[:160]})
                messages.append({"role": "tool", "tool_call_id": c["id"], "content": text})
            continue

        # No tool call: this should be the final JSON answer.
        text = r.get("content") or ""
        problem = None
        diag = None
        try:
            data = extract_json(text)
            diag = Diagnosis(**{k: v for k, v in data.items() if k in Diagnosis.model_fields})
        except (json.JSONDecodeError, ValidationError, TypeError) as e:
            problem = f"your reply was not valid: {str(e)[:200]}. Reply with ONLY the JSON object."
        first_valid = diag is not None
        if diag is not None:
            probs = grounding_problems(diag, outputs, names)
            if probs:
                problem = "; ".join(probs) + ". Fix these using only tool outputs and reply with ONLY the JSON object."
        run.valid_first_try = first_valid and problem is None
        run.grounded = diag is not None and problem is None
        if problem is not None:
            run.repaired = True
            messages += [{"role": "assistant", "content": text}, {"role": "user", "content": problem}]
            r2 = ask()
            try:
                data = extract_json(r2.get("content") or "")
                diag = Diagnosis(**{k: v for k, v in data.items() if k in Diagnosis.model_fields})
                run.grounded = not grounding_problems(diag, outputs, names)
            except (json.JSONDecodeError, ValidationError, TypeError):
                return finish("model did not return a valid diagnosis after one repair attempt")
        diag.tools_used = used
        diag.system = mode
        run.diagnosis = diag
        return finish()

    return finish(f"no final answer after {max_steps} steps")
