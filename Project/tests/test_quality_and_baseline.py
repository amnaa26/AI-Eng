import cv2
import numpy as np

from sfm_triage.baseline import diagnose
from sfm_triage.quality import quality_report
from sfm_triage.schemas import Diagnosis, ReconResult


def blur_all(imgs):
    return [(n, cv2.GaussianBlur(i, (0, 0), 9)) for n, i in imgs]


def darken_all(imgs):
    return [(n, np.clip(i.astype(np.float32) * 0.1, 0, 255).astype(np.uint8)) for n, i in imgs]


def test_clean_scene_is_good(scene):
    d = diagnose(quality_report(scene))
    assert d.verdict == "good" and d.cause == "none"


def test_blur_detected(scene):
    q = quality_report(blur_all(scene))
    assert q.blur_low_fraction == 1.0
    d = diagnose(q)
    assert d.verdict == "failing" and d.cause == "blur"
    assert len(d.retake_images) == len(scene)


def test_dark_detected(scene):
    d = diagnose(quality_report(darken_all(scene)))
    assert d.verdict == "failing" and d.cause == "dark"


def test_duplicates_detected(scene):
    dup = list(scene) + [(f"dup{i}.jpg", scene[i][1].copy()) for i in range(6)]
    q = quality_report(dup)
    assert q.near_duplicate_pairs >= 6
    assert diagnose(q).cause == "duplicates"


def test_isolated_images_detected(scene):
    rng = np.random.default_rng(5)
    unrelated = [(f"x{i}.jpg", rng.integers(0, 255, scene[0][1].shape).astype(np.uint8)) for i in range(5)]
    q = quality_report(list(scene[:6]) + unrelated)
    assert set(f"x{i}.jpg" for i in range(5)) <= set(q.isolated_images)
    assert diagnose(q).cause == "low_overlap"


def test_recon_result_can_downgrade_verdict(scene):
    bad = ReconResult(status="ok", registered=3, total=12, registered_fraction=0.25, points3D=50)
    d = diagnose(quality_report(scene), bad)
    assert d.verdict == "failing" and d.cause == "other"


def test_output_matches_schema(scene):
    d = diagnose(quality_report(scene))
    assert Diagnosis.model_validate_json(d.model_dump_json())
