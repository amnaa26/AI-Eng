"""Synthetic test scene: one textured plane seen from slightly different viewpoints."""
import cv2
import numpy as np
import pytest


def make_scene(n_views=12, seed=1, H=900, W=1200):
    rng = np.random.default_rng(seed)
    base = np.zeros((H, W, 3), np.uint8)
    for _ in range(500):
        c = tuple(int(x) for x in rng.integers(0, 255, 3))
        p = (int(rng.integers(0, W)), int(rng.integers(0, H)))
        if rng.random() < .5:
            cv2.circle(base, p, int(rng.integers(4, 30)), c, -1)
        else:
            cv2.rectangle(base, p, (p[0] + int(rng.integers(8, 60)), p[1] + int(rng.integers(8, 60))), c, -1)
    for _ in range(100):
        cv2.putText(base, str(int(rng.integers(0, 99999))), (int(rng.integers(0, W - 100)), int(rng.integers(20, H))),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    noise = cv2.GaussianBlur(rng.integers(0, 255, (H, W, 3)).astype(np.uint8), (0, 0), 2)
    base = cv2.addWeighted(base, 1, noise, .4, 0)
    out = []
    src = np.float32([[200, 150], [W - 200, 150], [W - 200, H - 150], [200, H - 150]])
    for k in range(n_views):
        dst = src + rng.normal(0, 25, (4, 2)) + np.array([(k - n_views / 2) * 25, 0])
        M = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
        im = cv2.warpPerspective(base, M, (W, H))[100:H - 100, 150:W - 150]
        out.append((f"{k:02d}.jpg", im))
    return out


@pytest.fixture(scope="session")
def scene():
    return make_scene()
