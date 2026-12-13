"""Spec 012 : non-régression des erreurs de logique corrigées."""

import sqlite3
from datetime import UTC, datetime, timedelta

import numpy as np

from depotwatch.config import PlatesConfig
from depotwatch.models.domain import BBox, Deposit, DepositStatus, Detection, DetectionKind
from depotwatch.models.repository import DepositRepository
from depotwatch.services.plates import PlateRead

NOW = datetime(2026, 12, 13, 14, 0).astimezone()


def dep(status=DepositStatus.CONFIRMED, at=NOW, **kw):
    return Deposit("cam1", status, at, at, [0.1, 0.1, 0.2, 0.2], 0.01, at, **kw)


def test_buffer_scaled_box_for_author_and_color():
    from depotwatch.controllers.camera_controller import box_in_image

    img = np.zeros((720, 1280, 3), np.uint8)  # image du tampon, réduite depuis 1920×1080
    b = box_in_image(BBox(1500, 600, 1800, 900), (1920, 1080), img)
    assert b == BBox(1000, 400, 1200, 600)


def test_deleting_deposit_releases_linked_plates(tmp_path):
    repo = DepositRepository(tmp_path / "db.sqlite3")
    d = repo.add(dep())
    pid = repo.add_plate(PlateRead("anpr", "1", NOW, "1AAA001", "BEL", 2, 0.8, None, None))
    repo.link_plates(d.id, [(pid, 1, 1.0, 13.0, "départ")])
    repo.log_plate_access(d.id, "agent", NOW)
    repo.delete(d.id)
    assert repo.deposit_plates(d.id) == [] and repo.plate_accesses(d.id) == []
    assert len(repo.purge_plates(NOW + timedelta(days=10))) == 1  # la lecture n'est plus retenue
    repo.close()


def test_qualifying_a_removed_deposit_does_not_make_it_active_again(tmp_path):
    repo = DepositRepository(tmp_path / "db.sqlite3")
    d = repo.add(dep(DepositStatus.TRUE_POSITIVE, removed_at=NOW))
    assert repo.active_for_camera("cam1") == [] and not repo.get(d.id).is_active
    repo.close()


def test_retention_keeps_deposits_still_on_the_ground(tmp_path):
    from depotwatch.services.evidence import EvidenceStore
    from depotwatch.services.retention import purge

    repo, store = DepositRepository(tmp_path / "db.sqlite3"), EvidenceStore(tmp_path / "ev")
    old = NOW - timedelta(days=40)
    still = repo.add(dep(DepositStatus.CONFIRMED, at=old))
    gone = repo.add(dep(DepositStatus.REMOVED, at=old, removed_at=old))
    fp = repo.add(dep(DepositStatus.FALSE_POSITIVE, at=old))
    assert purge(repo, store, 30, NOW) == 2
    assert repo.get(still.id) is not None and repo.get(gone.id) is None and repo.get(fp.id) is None
    repo.close()


def test_visit_too_old_is_not_attached(zones, rules):
    from depotwatch.models.domain import Candidate, Visit
    from depotwatch.services.deposit_engine import DepositEngine
    from depotwatch.services.scene_monitor import SceneMonitor
    from tests.conftest import H, W

    eng = DepositEngine(SceneMonitor(zones, rules, W, H), rules)
    eng.past_visits.append(Visit(start=NOW - timedelta(hours=6), end=NOW - timedelta(hours=6)))
    cand = Candidate(1, BBox(0, 0, 10, 10), NOW, NOW, hits=1, checks=1)
    assert eng._visit_for(cand) is None
    eng.past_visits.append(Visit(start=NOW - timedelta(seconds=40), end=NOW - timedelta(seconds=10)))
    assert eng._visit_for(cand) is not None


def test_author_must_have_left_shortly_before_appearance():
    from depotwatch.services.tracker import Tracker, author_for

    tr = Tracker()
    for i in range(5):  # un piéton est passé sur la zone 14 minutes avant l'apparition
        tr.update(
            [Detection("person", 0.9, BBox(300, 280, 340, 380), DetectionKind.PERSON)], NOW + timedelta(seconds=i)
        )
    tr.update([], NOW + timedelta(seconds=10))
    appeared = NOW + timedelta(minutes=14)
    assert author_for(tr, BBox(300, 280, 340, 310), appeared, link_window_s=60) is None


def test_probable_refuses_contradicted_single_candidate():
    from depotwatch.services.vehicle_match import VehicleVisit, match_vehicle

    cfg = PlatesConfig(offset_s=13, tolerance_s=20, direction=2)
    reads = [
        PlateRead("a", "1", NOW + timedelta(seconds=-400), "1PPP001", "BEL", 3, 0.8, None, None),
        PlateRead("a", "2", NOW + timedelta(seconds=133), "1PPP001", "BEL", 2, 0.8, None, None),
    ]
    v = match_vehicle(
        VehicleVisit(NOW, NOW + timedelta(seconds=120), "car"), reads, [NOW + timedelta(seconds=120)], cfg, {}
    )
    assert v.best.evidence["aller_retour"] == "✗" and v.level == "incertain"


def test_departures_filtered_by_camera(tmp_path):
    repo = DepositRepository(tmp_path / "db.sqlite3")
    repo.add_departure("cam1", NOW, "droite")
    repo.add_departure("cam2", NOW, "droite")
    assert len(repo.departures_between(NOW - timedelta(minutes=1), NOW + timedelta(minutes=1), "cam1")) == 1
    repo.close()


def test_timestamps_stored_in_utc_and_old_rows_migrated(tmp_path):
    db = tmp_path / "db.sqlite3"
    repo = DepositRepository(db)
    repo.add_plate(PlateRead("anpr", "1", datetime(2026, 7, 1, 14, 0).astimezone(), "1A", "BEL", 2, 0.8, None, None))
    repo.close()
    raw = sqlite3.connect(db).execute("SELECT ts FROM plates").fetchone()[0]
    assert raw.endswith("+00:00")
    conn = sqlite3.connect(db)  # ligne écrite par une ancienne version, en heure locale d'été
    conn.execute("INSERT INTO plates (source, car_id, ts, text) VALUES ('anpr','2','2026-07-01T16:30:00+02:00','1B')")
    conn.execute("PRAGMA user_version = 0")
    conn.commit()
    conn.close()
    repo = DepositRepository(db)
    raw2 = sqlite3.connect(db).execute("SELECT ts FROM plates WHERE car_id='2'").fetchone()[0]
    assert raw2 == "2026-07-01T14:30:00+00:00"
    got = repo.plates_between(datetime(2026, 7, 1, 14, 20, tzinfo=UTC), datetime(2026, 7, 1, 14, 40, tzinfo=UTC))
    assert [p.car_id for p in got] == ["2"]
    repo.close()


def test_evaluation_matching_is_optimal():
    from depotwatch.evaluation import Alert, Expected, match

    a, b = Expected(NOW + timedelta(seconds=100), None), Expected(NOW + timedelta(seconds=102), None)
    alerts = [
        Alert(NOW + timedelta(seconds=96), NOW, [0, 0, 1, 1], "confirmed"),
        Alert(NOW + timedelta(seconds=102), NOW, [0, 0, 1, 1], "confirmed"),
    ]
    pairs, fps, fns = match([a, b], alerts, tol_before=5, tol_after=900, min_iou=0.05)
    assert len(pairs) == 2 and not fns


def test_removal_during_outage_is_detected(zones, rules, verification):
    from tests.conftest import background, with_rect
    from tests.unit.test_deposit_engine import OBJ, Sim

    bg, dirty = background(), with_rect(background(), OBJ, 230)
    sim = Sim(zones, rules, verification).run(bg, 30)
    sim.run(dirty, 90)
    assert len(sim.confirmed) == 1
    sim.t += timedelta(minutes=10)  # coupure : l'objet est enlevé pendant ce temps
    sim.run(bg, 60)
    assert sim.removed == [1]


def test_probe_bookkeeping_is_cleared(zones, rules, verification):
    from tests.conftest import background, with_rect
    from tests.unit.test_deposit_engine import OBJ, Sim, headlights

    bg = background()
    sim = Sim(zones, rules, verification).run(bg, 30)
    sim.run(with_rect(bg, OBJ, 230), 20)  # sonde posée
    sim.run(headlights(bg), 2)  # réapprentissage
    assert not sim.engine._probes and not sim.engine._probe_due
