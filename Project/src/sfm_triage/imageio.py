"""Loading images. Everything downstream works on a list of (name, BGR image)."""
from pathlib import Path

import cv2

EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
Image = tuple[str, "cv2.Mat"]


def load_images(folder, max_side: int = 1000) -> list[Image]:
    """Load images from a folder, shrinking so the long side is at most max_side.

    Shrinking matters: matching time grows with the square of the number of images
    and with the number of pixels, so full-size photos make CPU runs take hours.
    """
    paths = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in EXTS)
    out: list[Image] = []
    for p in paths:
        im = cv2.imread(str(p))
        if im is None:
            continue
        s = max_side / max(im.shape[:2])
        if s < 1:
            im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        out.append((p.name, im))
    return out
