import csv

import cv2
import numpy as np

from depotwatch.datasets.compose import ComposeConfig
from depotwatch.datasets.regions import build_region_dataset, split_backgrounds, split_cutouts

ZONE = [(0.1, 0.4), (0.9, 0.4), (0.9, 0.95), (0.1, 0.95)]


def bg(seed):
    rng = np.random.default_rng(seed)
    g = rng.integers(60, 140, (360, 640), dtype=np.uint8)
    return cv2.merge([g, g, g])


def obj(v):
    img = np.zeros((60, 50, 4), np.uint8)
    cv2.ellipse(img, (25, 30), (22, 27), 0, 0, 360, (v, v, v, 255), -1)
    return img


def test_split_backgrounds_by_day():
    paths = ["x/2026-11-26_08-00.jpg", "x/2026-11-27_08-00.jpg", "x/2026-12-01_10-00.jpg"]
    train, test = split_backgrounds(paths, test_days=["2026-12-01"])
    assert test == ["x/2026-12-01_10-00.jpg"] and len(train) == 2


def test_split_cutouts_disjoint_and_stable():
    cuts = {"box": [obj(v) for v in range(10, 250, 10)]}
    a_train, a_test = split_cutouts(cuts, 0.25)
    b_train, b_test = split_cutouts(cuts, 0.25)
    assert len(a_test["box"]) > 0 and len(a_train["box"]) > 0
    assert len(a_test["box"]) + len(a_train["box"]) == len(cuts["box"])
    assert [x.tobytes() for x in a_test["box"]] == [x.tobytes() for x in b_test["box"]]


def test_build_region_dataset(tmp_path):
    cfg = ComposeConfig(zone=ZONE, near_px=80, far_px=40)
    backs = {"train": [bg(1), bg(2)], "test": [bg(3)]}
    cuts = {"train": {"box": [obj(30)]}, "test": {"box": [obj(200)]}}
    real = [(bg(4), [0.4, 0.5, 0.5, 0.65], "depot", "reel")]
    out = tmp_path / "regions"
    stats = build_region_dataset(out, backs, cuts, cfg, n_train=20, n_test=8, real=real, seed=0)
    rows = list(csv.DictReader((out / "index.csv").open()))
    splits = {r["split"] for r in rows}
    assert splits == {"train", "val", "test"}
    sources = {r["source"] for r in rows}
    assert {"composee", "fond", "ombre", "reel"} <= sources
    for split in ("train", "val"):
        for label in ("depot", "fond"):
            assert any((out / split / label).glob("*.jpg"))
    assert stats["test"]["depot"] > 0 and stats["test"]["fond"] > 0
    assert all(r["split"] == "test" for r in rows if r["source"] == "reel")
