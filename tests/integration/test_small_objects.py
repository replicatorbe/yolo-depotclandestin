"""Spec 028 (E4) : petits objets sous la surface minimale, retenus seulement si le juge y voit un dépôt."""

from datetime import timedelta

from depotwatch.app import Application
from depotwatch.models.domain import DepositStatus
from depotwatch.services.video_source import Frame
from tests.conftest import background, with_rect
from tests.integration.test_before_the_fact import T0, CarDetector
from tests.integration.test_replay import make_config

SMALL = (300, 240, 318, 258)  # 324 px : sous le minimum (≈ 456 px), au-dessus de 0,2 % (≈ 228 px)
BIG = (300, 240, 330, 270)  # 900 px


class ConstJudge:
    mode = "single"

    def __init__(self, p):
        self.p = p

    def prob(self, frame, bbox):
        return self.p


def run(tmp_path, segments, judge_p=None, small_area_ratio=0.002):
    cfg = make_config(tmp_path)
    cfg.cameras[0].rules.small_area_ratio = small_area_ratio
    app = Application(cfg, detector=CarDetector(), sources={"cam1": object()})
    ctrl, ts = app.cameras["cam1"], T0
    ctrl.judge = ConstJudge(judge_p) if judge_p is not None else None
    for frame, seconds in segments:
        for _ in range(int(seconds * 2)):
            ctrl.process(Frame(frame, ts))
            ts += timedelta(seconds=0.5)
    ctrl.wait_background()
    return app, ctrl, app.repo.list()


def test_small_object_with_confident_judge_is_kept_for_review(tmp_path):
    bg = background()
    app, ctrl, deps = run(tmp_path, [(bg, 20), (with_rect(bg, SMALL, 230), 60)], judge_p=0.71)
    assert [d.status for d in deps] == [DepositStatus.TO_REVIEW]
    assert "petit objet" in deps[0].verification
    app.repo.close()


def test_small_object_the_judge_doubts_is_discarded(tmp_path):
    bg = background()
    app, ctrl, deps = run(tmp_path, [(bg, 20), (with_rect(bg, SMALL, 230), 60)], judge_p=0.3)
    assert deps == [] and ctrl.rejections["small"] == 1
    app.repo.close()


def test_small_object_without_judge_is_never_kept(tmp_path):
    bg = background()
    app, ctrl, deps = run(tmp_path, [(bg, 20), (with_rect(bg, SMALL, 230), 60)])
    assert deps == []
    app.repo.close()


def test_small_objects_ignored_when_disabled(tmp_path):
    bg = background()
    app, ctrl, deps = run(tmp_path, [(bg, 20), (with_rect(bg, SMALL, 230), 60)], judge_p=0.9, small_area_ratio=0)
    assert deps == [] and not ctrl.rejections
    app.repo.close()


def test_normal_object_unaffected(tmp_path):
    bg = background()
    app, ctrl, deps = run(tmp_path, [(bg, 20), (with_rect(bg, BIG, 230), 60)], judge_p=0.9)
    assert [d.status for d in deps] == [DepositStatus.CONFIRMED]
    assert "petit objet" not in deps[0].verification
    app.repo.close()


def test_small_object_that_grows_becomes_normal(tmp_path):
    bg = background()
    segments = [(bg, 20), (with_rect(bg, SMALL, 230), 10), (with_rect(bg, BIG, 230), 60)]
    app, ctrl, deps = run(tmp_path, segments, judge_p=0.9)
    assert [d.status for d in deps] == [DepositStatus.CONFIRMED]
    app.repo.close()


def test_small_object_waits_for_parked_vehicle_to_leave(tmp_path):
    """Ridelle de remorque, rétroviseur… : un petit objet près d'un véhicule garé n'est pas signalé."""
    from tests.integration.test_before_the_fact import car

    bg = background()
    piece = with_rect(bg, SMALL, 230)
    app, ctrl, deps = run(tmp_path, [(bg, 20), (car(piece), 90), (bg, 60)], judge_p=0.9)
    assert deps == []
    app.repo.close()


def test_small_object_left_after_vehicle_departs_is_kept(tmp_path):
    from tests.integration.test_before_the_fact import car

    bg = background()
    piece = with_rect(bg, SMALL, 230)
    app, ctrl, deps = run(tmp_path, [(bg, 20), (car(piece), 40), (piece, 90)], judge_p=0.9)
    assert [d.status for d in deps] == [DepositStatus.TO_REVIEW]
    app.repo.close()
