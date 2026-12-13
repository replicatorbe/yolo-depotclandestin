import csv

import cv2
import numpy as np

from depotwatch.datasets.regions import mine_hard_negatives
from depotwatch.model_benchmark import calibrate
from depotwatch.models.domain import BBox
from depotwatch.services.judge import Judge


class FakeModelJudge(Judge):
    """Juge sans modèle : la « probabilité » est la luminosité moyenne de la région."""

    def __init__(self, tta=False):
        self.mode, self.tta, self.calls = "single", tta, 0

    def _predict_one(self, crop):
        self.calls += 1
        return float(crop.mean()) / 255.0


def test_tta_averages_variants():
    frame = np.zeros((200, 300, 3), np.uint8)
    frame[80:120, 130:170] = 255
    j = FakeModelJudge(tta=True)
    p = j.prob(frame, BBox(130, 80, 170, 120))
    assert j.calls == 4 and 0 < p < 1
    j1 = FakeModelJudge(tta=False)
    j1.prob(frame, BBox(130, 80, 170, 120))
    assert j1.calls == 1


def test_calibrate_reaches_target_precision():
    rng = np.random.default_rng(0)
    pos = rng.uniform(0.5, 1.0, 200)
    neg = np.concatenate([rng.uniform(0.0, 0.4, 380), rng.uniform(0.6, 0.8, 20)])
    labels = [1] * 200 + [0] * 400
    c = calibrate(labels, list(pos) + list(neg), target_precision=0.95, max_miss=0.02)
    assert c["precision"] >= 0.95
    assert c["reject"] <= c["accept"]
    below = (pos < c["reject"]).mean()
    assert below <= 0.02


class Scorer:
    name, kind, threshold = "fake", "juge", 0.5

    def score(self, crop):
        return float(crop.mean()) / 255.0


def test_mine_hard_negatives_threshold_and_limit(tmp_path):
    img = np.full((360, 640, 3), 30, np.uint8)
    img[200:300, 100:540] = 240  # zones claires : le juge factice s'y trompe
    idx = tmp_path / "index.csv"
    with idx.open("w", newline="") as f:
        csv.DictWriter(f, fieldnames=["path", "label", "source", "split"]).writeheader()
    zone = [(0.1, 0.4), (0.9, 0.4), (0.9, 0.95), (0.1, 0.95)]
    n = mine_hard_negatives(
        [img, img], Scorer(), zone, tmp_path / "regions", idx, per_image=3, threshold=0.6, sizes=[(40, 40)], seed=0
    )
    rows = list(csv.DictReader(idx.open()))
    assert 0 < n <= 6 and len(rows) == n
    assert all(r["label"] == "fond" and r["source"] == "piege" and r["split"] in ("train", "val") for r in rows)
    assert all(cv2.imread(r["path"]).mean() > 0.6 * 255 * 0.5 for r in rows)
