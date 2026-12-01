"""Data shapes shared by every part of SFM-Triage.

These are the 'contracts': tools return them, the agent returns a Diagnosis, the
backend sends them to the frontend, and the evaluation reads them. Keeping them in
one place means backend, frontend and evaluation can be built separately.
"""
from typing import Literal, Optional

from pydantic import BaseModel, Field

Verdict = Literal["good", "borderline", "failing"]
Cause = Literal["none", "blur", "dark", "low_overlap", "duplicates", "other"]


class ImageStat(BaseModel):
    name: str
    blur: float          # variance of Laplacian, low = blurry
    brightness: float    # mean grey level 0-255
    best_matches: int    # good feature matches with its best-matching other image


class QualityReport(BaseModel):
    """Output of the cheap checks. No reconstruction needed."""
    n_images: int
    blur_median: float
    blur_low_fraction: float       # share of images below the blur threshold
    brightness_median: float
    dark_fraction: float           # share of images below the darkness threshold
    near_duplicate_pairs: int
    overlap_median: float          # median of best_matches over images
    isolated_images: list[str]     # images that barely match any other image
    blurry_images: list[str]
    dark_images: list[str]
    per_image: list[ImageStat] = Field(default_factory=list)


class ReconResult(BaseModel):
    """Output of the reconstruction tool (COLMAP/pycolmap, CPU)."""
    status: Literal["ok", "no_model", "error"]
    registered: int = 0
    total: int = 0
    registered_fraction: float = 0.0
    points3D: int = 0
    mean_reproj_error: Optional[float] = None
    seconds: float = 0.0
    cached: bool = False
    error: Optional[str] = None
    cloud_file: Optional[str] = None   # path of the saved point cloud (.npz) for the 3D viewer


class CameraPose(BaseModel):
    name: str                          # original image file name
    center: list[float]                # camera position [x, y, z]


class PointCloud(BaseModel):
    """What the 3D viewer draws. Points are [x, y, z, r, g, b], thinned to a few thousand."""
    points: list[list[float]]
    cameras: list[CameraPose]


class Diagnosis(BaseModel):
    """What the system finally returns to the user. The agent must produce exactly this."""
    verdict: Verdict
    cause: Cause
    evidence: list[str] = Field(description="Facts taken from tool outputs that support the verdict")
    advice: str = Field(description="Plain-language advice on what to retake or change")
    retake_images: list[str] = Field(default_factory=list)
    tools_used: list[str] = Field(default_factory=list)
    system: str = "baseline"       # which system produced it: baseline / agent_checks / agent_recon
