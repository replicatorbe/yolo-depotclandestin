from datetime import datetime

import cv2
import numpy as np

from depotwatch.dataset_export import DATASET_CLASSES
from depotwatch.models.domain import BBox, Deposit, DepositStatus
from depotwatch.models.repository import DepositRepository
from depotwatch.services.open_vocab import PROMPTS, OpenVocabScorer, best_in_region, prelabel

NOW = datetime(2026, 1, 1).astimezone()


def test_prompts_map_to_bank_classes():
    assert set(PROMPTS.values()) <= set(DATASET_CLASSES)
    assert PROMPTS["garbage bag"] == "garbage_bag" and PROMPTS["mattress"] == "mattress"


def test_best_in_region():
    dets = [
        ("tire", 0.3, BBox(0, 0, 10, 10)),
        ("garbage bag", 0.6, BBox(100, 100, 140, 150)),
        ("mattress", 0.9, BBox(300, 300, 400, 380)),
    ]
    assert best_in_region(dets, BBox(110, 110, 130, 140)) == ("garbage bag", 0.6)
    assert best_in_region(dets, BBox(500, 10, 520, 30)) is None


class FakeOV:
    def detect(self, img):
        h, w = img.shape[:2]
        return [("garbage bag", 0.55, BBox(0, 0, w, h))] if img.mean() > 100 else []


def test_prelabel_writes_label_without_touching_status(tmp_path):
    repo = DepositRepository(tmp_path / "db.sqlite3")
    ev = tmp_path / "evidence"
    ev.mkdir()
    for name, val in (("a", 200), ("b", 20)):
        cv2.imwrite(str(ev / f"{name}.jpg"), np.full((360, 640, 3), val, np.uint8))
        repo.add(
            Deposit(
                "x",
                DepositStatus.TO_REVIEW,
                NOW,
                NOW,
                [0.4, 0.4, 0.5, 0.5],
                0.01,
                NOW,
                after_path=f"{name}.jpg",
                verification="proposition",
            )
        )
    n = prelabel(repo, ev, FakeOV())
    a, b = sorted(repo.list(), key=lambda d: d.id)
    assert n == 2
    assert a.label == "garbage_bag" and a.label_confidence == 0.55 and a.status == DepositStatus.TO_REVIEW
    assert b.label is None and "rien trouvé" in b.verification
    assert [d.id for d in repo.list(order="confidence")][0] == a.id
    repo.close()


def test_openvocab_scorer_protocol():
    s = OpenVocabScorer.__new__(OpenVocabScorer)
    s.ov, s.name, s.kind, s.threshold = FakeOV(), "fake", "vocabulaire ouvert", 0.25
    assert s.score(np.full((50, 50, 3), 200, np.uint8)) == 0.55
    assert s.score(np.full((50, 50, 3), 10, np.uint8)) == 0.0
