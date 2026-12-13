"""Décision finale : avis de la banque d'images (modèle) sur un candidat vérifié."""

from datetime import datetime

import pytest

from depotwatch.app import Application
from depotwatch.controllers.camera_controller import decide_status
from depotwatch.models.domain import DepositStatus
from depotwatch.services.detector import NullDetector
from depotwatch.services.video_source import FileSource
from tests.conftest import background, with_rect
from tests.integration.test_replay import make_config, write_video


@pytest.mark.parametrize(
    ("label", "mode", "expected"),
    [
        ("backpack", "review", DepositStatus.CONFIRMED),
        ("garbage_bag", "review", DepositStatus.CONFIRMED),
        (None, "review", DepositStatus.TO_REVIEW),
        ("waste_container", "review", DepositStatus.TO_REVIEW),  # la poubelle publique n'est pas un dépôt
        (None, "alert", DepositStatus.CONFIRMED),
        (None, "ignore", None),
    ],
)
def test_decide_status(label, mode, expected):
    assert decide_status(label, mode) == expected


class FakeDetector(NullDetector):
    def __init__(self, label):
        self.label = label

    def classify_region(self, frame, bbox):
        return (self.label, 0.8) if self.label else (None, None)


class FakeNotifier:
    def __init__(self):
        self.sent = []

    def notify_async(self, dep, camera_name):
        self.sent.append(dep.id)


def run_scene(tmp_path, label, mode="review"):
    bg = background()
    write_video(tmp_path / "scene.mp4", [(bg, 10), (with_rect(bg, (100, 220, 170, 290), 235), 45)])
    cfg = make_config(tmp_path)
    cfg.verification.unrecognized = mode
    source = FileSource(str(tmp_path / "scene.mp4"), start=datetime(2026, 1, 1, 22, 0).astimezone())
    app = Application(cfg, detector=FakeDetector(label), sources={"cam1": source})
    notifier = FakeNotifier()
    app.cameras["cam1"].notifier = notifier
    app.cameras["cam1"].run()
    deposits = app.repo.list()
    app.repo.close()
    return deposits, notifier.sent


def test_recognized_object_is_confirmed_and_notified(tmp_path):
    deposits, sent = run_scene(tmp_path, "backpack")
    assert [d.status for d in deposits] == [DepositStatus.CONFIRMED]
    assert sent == [deposits[0].id]
    assert deposits[0].verification and "modèle" in deposits[0].verification


def test_unrecognized_object_goes_to_review_without_notification(tmp_path):
    deposits, sent = run_scene(tmp_path, None)
    assert [d.status for d in deposits] == [DepositStatus.TO_REVIEW]
    assert sent == []
    assert "non reconnu" in deposits[0].verification


def test_unrecognized_object_ignored(tmp_path):
    deposits, sent = run_scene(tmp_path, None, "ignore")
    assert deposits == [] and sent == []
