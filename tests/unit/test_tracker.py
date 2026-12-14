from datetime import datetime, timedelta

from depotwatch.controllers.camera_controller import decide_status
from depotwatch.models.domain import BBox, DepositStatus, Detection, DetectionKind
from depotwatch.services.tracker import Tracker, author_for

T = datetime(2025, 10, 29, 14, 40).astimezone()


def person(x, y, w=40, h=100):
    return Detection("person", 0.9, BBox(x, y, x + w, y + h), DetectionKind.PERSON)


def car(x, y):
    return Detection("car", 0.9, BBox(x, y, x + 160, y + 90), DetectionKind.VEHICLE)


def at(s):
    return T + timedelta(seconds=s)


def test_stable_ids_crossing_and_short_absence():
    tr = Tracker(max_missing_s=3)
    for i in range(10):  # deux personnes qui se croisent
        tr.update([person(100 + 20 * i, 200), person(400 - 20 * i, 210)], at(i))
    ids = {t.id for t in tr.active}
    assert len(ids) == 2
    a = next(t for t in tr.active if t.points[0][1].x1 == 100)
    assert a.points[-1][1].x1 == 280  # toujours la même piste
    tr.update([], at(10))
    tr.update([], at(11))  # 2 s d'absence (occultée)
    tr.update([person(300, 200), person(200, 210)], at(12))
    assert {t.id for t in tr.active} == ids


def test_track_ends_and_is_remembered():
    tr = Tracker(max_missing_s=3, memory_s=900)
    tr.update([person(100, 200)], at(0))
    tr.update([], at(5))
    assert not tr.active and len(tr.finished) == 1
    tr.update([], at(2000))
    assert not tr.finished  # oublié après memory_s


def test_independent_per_camera():
    a, b = Tracker(), Tracker()
    a.update([person(100, 200)], at(0))
    assert not b.active


def test_author_is_track_touching_region_with_vehicle():
    tr = Tracker(max_missing_s=3)
    region = BBox(300, 280, 340, 310)
    for i in range(20):  # un monospace stationne, une personne va jusqu'à l'objet puis repart
        dets = [car(80, 220)]
        x = 100 + 12 * i if i < 18 else 0
        if i < 18:
            dets.append(person(min(x, 290), 200))
        tr.update(dets, at(60 + i))
    for i in range(5):
        tr.update([], at(80 + i))
    a = author_for(tr, region, appeared_at=at(78), link_window_s=60)
    assert a is not None and a.track.kind == DetectionKind.PERSON
    assert a.vehicle is not None
    assert "personne" in a.summary() and "véhicule" in a.summary()


def test_no_author_when_nobody_touched_region():
    tr = Tracker()
    for i in range(5):
        tr.update([person(10, 10)], at(i))
    tr.update([], at(10))
    assert author_for(tr, BBox(500, 300, 540, 330), appeared_at=at(8)) is None


def test_link_tips_the_balance_in_the_middle_band():
    assert decide_status(None, "review", judge_p=0.4, linked=True) == DepositStatus.CONFIRMED
    assert decide_status(None, "review", judge_p=0.4, linked=False) == DepositStatus.TO_REVIEW
    assert decide_status(None, "review", judge_p=0.05, linked=True) is None  # juge très sûr : écarté


def test_spurious_short_track_is_not_the_author():
    tr = Tracker(max_missing_s=3)
    region = BBox(300, 280, 340, 310)
    for i in range(15):  # la vraie personne reste 15 s au contact de l'objet
        tr.update([person(290, 200)], at(60 + i))
    for s in range(76, 80):
        tr.update([], at(s))
    tr.update([person(320, 210)], at(81))  # fausse détection isolée, plus tardive (piste à part)
    for i in range(5):
        tr.update([], at(85 + i))
    a = author_for(tr, region, appeared_at=at(82))
    assert a is not None and len(a.track.points) == 15


def test_vehicle_is_the_parked_one_not_a_passing_car():
    """Cas réel : la personne sort d'une voiture garée près de l'objet pendant qu'une autre passe sur la route."""
    tr = Tracker(max_missing_s=3)
    region = BBox(560, 230, 600, 260)
    for i in range(30):
        dets = [car(420, 170)]  # voiture garée devant les bulles, d'où sort la personne
        if 5 <= i < 20:
            dets.append(person(500 + 5 * (i - 5), 160))  # va de la portière à l'objet
        if 4 <= i < 9:
            dets.append(car(-100 + 150 * (i - 4), 380))  # voiture de passage, juste en contrebas sur la route
        tr.update(dets, at(60 + i))
    for i in range(5):
        tr.update([], at(90 + i))
    a = author_for(tr, region, appeared_at=at(80), link_window_s=60)
    assert a is not None and a.track.kind == DetectionKind.PERSON
    assert a.vehicle is not None and a.vehicle.points[0][1].x1 == 420  # la garée, pas celle qui passe
