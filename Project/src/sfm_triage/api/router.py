"""Decision point for whether a reconstruction is warranted."""
from ..schemas import QualityReport


def should_run_reconstruction(quality: QualityReport) -> bool:
    """Skip the slow step only when quick checks already show an obvious failure."""
    # TODO: Tune these clear-cut failure thresholds using development scenes.
    n_images = max(quality.n_images, 1)
    return not (
        quality.blur_low_fraction >= 0.5
        or quality.dark_fraction >= 0.5
        or len(quality.isolated_images) / n_images >= 0.5
    )
