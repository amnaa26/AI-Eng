"""Tiny fake dataset in the IMC layout, for tests (kept out of conftest.py on purpose)."""
import cv2
import numpy as np
import pytest

from conftest import make_scene


@pytest.fixture(scope="session")
def mini_root(tmp_path_factory):
    """Tiny dataset in the IMC layout (images + train_labels.csv with fake poses)."""
    import csv
    root = tmp_path_factory.mktemp("mini_imc")
    rows = []
    for ds, sc, seed in [("dsA", "sceneA", 1), ("dsB", "sceneB", 2)]:
        (root / "train" / ds).mkdir(parents=True)
        for i, (_, im) in enumerate(make_scene(12, seed=seed, H=500, W=700)):
            name = f"{sc}_{i:02d}.png"
            cv2.imwrite(str(root / "train" / ds / name), im)
            a = np.radians(i * 6.0)
            R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
            t = -R @ np.array([i * 0.3, 0, 0])
            rows.append([ds, sc, name, ";".join(f"{x:.9f}" for x in R.flatten()), ";".join(f"{x:.9f}" for x in t)])
    with open(root / "train_labels.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "scene", "image", "rotation_matrix", "translation_vector"])
        w.writerows(rows)
    return root
