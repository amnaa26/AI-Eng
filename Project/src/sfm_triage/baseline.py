"""System A: the rule-based baseline. No AI. Every other system must beat this to be worth using.

The thresholds are starting guesses. Tune them on the development scenes only, then freeze them
before running the held-out evaluation, otherwise the baseline is unfairly strong or weak.
"""
from dataclasses import dataclass
from typing import Optional

from .schemas import Diagnosis, QualityReport, ReconResult


@dataclass
class Rules:
    blur_fraction_failing: float = 0.5     # this share of images blurry -> failing
    blur_fraction_borderline: float = 0.2
    dark_fraction_failing: float = 0.5
    dark_fraction_borderline: float = 0.2
    dup_fraction_borderline: float = 0.25  # duplicate pairs / n_images
    isolated_fraction_failing: float = 0.5
    isolated_fraction_borderline: float = 0.15
    recon_good_fraction: float = 0.8       # registered fraction needed for 'good'
    recon_border_fraction: float = 0.4


def diagnose(q: QualityReport, recon: Optional[ReconResult] = None, rules: Rules = Rules()) -> Diagnosis:
    n = max(q.n_images, 1)
    iso_frac = len(q.isolated_images) / n
    dup_frac = q.near_duplicate_pairs / n
    tools = ["quality_report"] + (["run_reconstruction"] if recon else [])

    # Candidate problems, strongest first. Each: (severity 2=failing 1=borderline, cause, evidence, advice, images)
    problems = []
    if q.blur_low_fraction >= rules.blur_fraction_borderline:
        sev = 2 if q.blur_low_fraction >= rules.blur_fraction_failing else 1
        problems.append((sev, "blur", f"{len(q.blurry_images)}/{q.n_images} images are blurry (median sharpness {q.blur_median})",
                         "Retake the blurry photos: hold the camera steady, use better light and let the camera focus.", q.blurry_images))
    if q.dark_fraction >= rules.dark_fraction_borderline:
        sev = 2 if q.dark_fraction >= rules.dark_fraction_failing else 1
        problems.append((sev, "dark", f"{len(q.dark_images)}/{q.n_images} images are too dark (median brightness {q.brightness_median})",
                         "Retake the dark photos in better light, or raise exposure.", q.dark_images))
    if iso_frac >= rules.isolated_fraction_borderline:
        sev = 2 if iso_frac >= rules.isolated_fraction_failing else 1
        problems.append((sev, "low_overlap", f"{len(q.isolated_images)}/{q.n_images} images barely overlap with any other (median best matches {q.overlap_median:.0f})",
                         "Take more photos with about 60-70% overlap between neighbouring shots and move around the subject.", q.isolated_images))
    if dup_frac >= rules.dup_fraction_borderline:
        problems.append((1, "duplicates", f"{q.near_duplicate_pairs} near-duplicate photo pairs",
                         "Remove repeated photos and take shots from new positions instead.", []))

    if recon is not None:
        f = recon.registered_fraction
        recon_sev = 0 if f >= rules.recon_good_fraction else 1 if f >= rules.recon_border_fraction else 2
    else:
        recon_sev = 0

    if problems:
        problems.sort(key=lambda p: -p[0])
        sev, cause, ev, advice, imgs = problems[0]
        sev = max(sev, recon_sev)
        evidence = [p[2] for p in problems]
    else:
        sev, cause, advice, imgs, evidence = recon_sev, ("other" if recon_sev else "none"), "", [], []
        advice = ("Reconstruction struggled although the quick checks look fine; add more viewpoints."
                  if recon_sev else "The photo set looks good for reconstruction.")
    if recon is not None:
        evidence.append(f"reconstruction registered {recon.registered}/{recon.total} images, {recon.points3D} points")
    verdict = {0: "good", 1: "borderline", 2: "failing"}[sev]
    return Diagnosis(verdict=verdict, cause=cause if verdict != "good" else "none", evidence=evidence,
                     advice=advice, retake_images=imgs, tools_used=tools, system="baseline")
