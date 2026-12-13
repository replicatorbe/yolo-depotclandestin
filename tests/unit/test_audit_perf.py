"""Spec 012 : performances et bornes mémoire."""

from datetime import datetime, timedelta

from depotwatch.models.domain import BBox, Detection, DetectionKind
from depotwatch.services.tracker import Tracker

T = datetime(2026, 12, 13, 14, 0).astimezone()


def test_parked_vehicle_track_is_bounded_but_keeps_arrival():
    tr = Tracker(max_missing_s=3)
    car = Detection("car", 0.9, BBox(100, 100, 260, 190), DetectionKind.VEHICLE)
    for i in range(20000):  # voiture garée détectée en continu (≈ 3 h à 2 images/s)
        tr.update([car], T + timedelta(seconds=i / 2))
    t = tr.active[0]
    assert len(t.points) <= 4000
    assert t.first == T  # l'heure d'arrivée n'est pas perdue


def test_live_image_rendered_only_when_viewed(tmp_path):
    from depotwatch.app import Application
    from depotwatch.services.detector import NullDetector
    from depotwatch.services.video_source import Frame
    from tests.conftest import background
    from tests.integration.test_replay import make_config

    app = Application(make_config(tmp_path), detector=NullDetector(), sources={"cam1": object()})
    ctrl = app.cameras["cam1"]
    calls = []
    orig = ctrl._render
    ctrl._render = lambda *a, **k: (calls.append(1), orig(*a, **k))
    for i in range(20):
        ctrl.process(Frame(background(), T + timedelta(seconds=i / 2)))
    assert calls == []  # personne ne regarde : aucune image en direct fabriquée
    assert ctrl.latest_jpeg is not None  # à la demande : rendue depuis la dernière image
    for i in range(20, 24):
        ctrl.process(Frame(background(), T + timedelta(seconds=i / 2)))
    assert len(calls) >= 4  # regardée récemment : rendue à chaque image
    app.repo.close()


def test_controller_collections_are_bounded(tmp_path):
    from depotwatch.app import Application
    from depotwatch.services.detector import NullDetector
    from tests.integration.test_replay import make_config

    ctrl = Application(make_config(tmp_path), detector=NullDetector(), sources={"cam1": object()}).cameras["cam1"]
    for i in range(5000):
        ctrl.events.append(("confirmed", i))
    assert len(ctrl.events) <= 1000
