"""Spec 027 : fausses alertes liées aux véhicules (remorque attelée, collecte qui déplace des objets déjà là)."""

from datetime import timedelta

from depotwatch.app import Application
from depotwatch.models.domain import BBox, Candidate, DepositStatus, Detection, DetectionKind
from depotwatch.services.video_source import Frame
from tests.conftest import background, with_rect
from tests.integration.test_before_the_fact import CAR, OBJ, T0, CarDetector, car, car_unseen, run
from tests.integration.test_replay import make_config

TRAILER = (205, 230, 300, 290)  # attelée à droite de la voiture


def hitched(img):
    return car(with_rect(img, TRAILER, 200))


def hitched_unseen(img):
    return car_unseen(with_rect(img, TRAILER, 200))


def parked_with_trailer(img, seconds):
    """Voiture + remorque garées ; la voiture n'est pas détectée une image sur dix (poteau, reflets)."""
    return [(hitched(img), 4.5), (hitched_unseen(img), 0.5)] * int(seconds / 5)


# -- E1 : objet au contact d'un véhicule présent --------------------------------------------------------
def test_trailer_leaving_with_its_car_is_not_a_deposit(tmp_path):
    bg = background()
    app, deps = run(tmp_path, [(bg, 30), *parked_with_trailer(bg, 120), (bg, 60)])
    assert deps == []
    app.repo.close()


def test_object_left_after_the_vehicle_departs_is_confirmed(tmp_path):
    bg = background()
    left = with_rect(bg, TRAILER, 200)
    app, deps = run(tmp_path, [(bg, 30), *parked_with_trailer(bg, 60), (left, 90)])
    assert [d.status for d in deps] == [DepositStatus.CONFIRMED]
    app.repo.close()


def test_vehicle_parked_for_too_long_against_an_object_gives_review_only(tmp_path):
    bg = background()
    app, deps = run(tmp_path, [(bg, 30), *parked_with_trailer(bg, 150)], rules={"attached_max_s": 60})
    assert [d.status for d in deps] == [DepositStatus.TO_REVIEW]
    assert "au contact d'un véhicule" in deps[0].verification
    app.repo.close()


def test_object_next_to_a_car_that_leaves_quickly_still_confirmed(tmp_path):
    bg = background()
    obj = with_rect(bg, TRAILER, 200)
    app, deps = run(tmp_path, [(bg, 30), (car(obj), 10), (obj, 80)])
    assert [d.status for d in deps] == [DepositStatus.CONFIRMED]
    app.repo.close()


# -- E2 / E3 : objet démasqué après un long stationnement -------------------------------------------------
class PriorJudge:
    """Juge simulé : « dépôt » si la région contient un objet clair (comme les sacs), sinon non."""

    mode = "single"

    def prob(self, frame, bbox):
        h, w = frame.shape[:2]
        m = 30
        crop = frame[max(0, bbox.y1 - m) : min(h, bbox.y2 + m), max(0, bbox.x1 - m) : min(w, bbox.x2 + m)]
        return 0.8 if crop.size and crop.max() >= 200 else 0.04


SHIFTED = (OBJ[0] - 20, OBJ[1], OBJ[2] - 20, OBJ[3])  # le même objet, 20 px plus à gauche avant la collecte


def _masked_ctrl(tmp_path, *, stay_s=10, long_mask_s=600, prior=None, judge=True):
    cfg = make_config(tmp_path)
    cfg.cameras[0].rules.long_mask_s = long_mask_s
    app = Application(cfg, detector=CarDetector(), sources={"cam1": object()})
    ctrl = app.cameras["cam1"]
    ctrl.process(Frame(background(), T0))
    ctrl.buffer._items.clear()  # le tampon de preuves ne remonte pas jusqu'à l'arrivée du véhicule
    ctrl.long_buffer._items.clear()
    if judge:
        ctrl.judge = PriorJudge()
    if prior is not None:
        ctrl.long_buffer.push(prior, T0 + timedelta(seconds=10))
    arrival = T0 + timedelta(seconds=30)
    for k in range(stay_s):
        ctrl.tracker.update(
            [Detection("truck", 0.9, ctrl.monitor.to_analysis(BBox(*CAR)), DetectionKind.VEHICLE)],
            arrival + timedelta(seconds=k),
        )
    first = arrival + timedelta(seconds=stay_s + 1)
    cand = Candidate(1, ctrl.monitor.to_analysis(BBox(*OBJ)), first, first, hits=1, checks=1)
    return app, ctrl, cand


def test_prior_image_found_in_long_buffer_object_absent_before(tmp_path):
    app, ctrl, cand = _masked_ctrl(tmp_path, prior=background())
    assert ctrl._masked_by_vehicle(cand, with_rect(background(), OBJ, 230)) is None
    app.repo.close()


def test_prior_image_found_in_long_buffer_same_object(tmp_path):
    dirty = with_rect(background(), OBJ, 230)
    app, ctrl, cand = _masked_ctrl(tmp_path, prior=dirty)
    assert ctrl._masked_by_vehicle(cand, dirty) == "déjà là"
    app.repo.close()


def test_object_moved_during_a_long_masking_is_discarded(tmp_path):
    app, ctrl, cand = _masked_ctrl(tmp_path, stay_s=20, long_mask_s=15, prior=with_rect(background(), SHIFTED, 230))
    assert ctrl._masked_by_vehicle(cand, with_rect(background(), OBJ, 230)) == "déplacé"
    app.repo.close()


def test_object_present_before_a_short_masking_needs_review(tmp_path):
    app, ctrl, cand = _masked_ctrl(tmp_path, stay_s=10, long_mask_s=600, prior=with_rect(background(), SHIFTED, 230))
    assert ctrl._masked_by_vehicle(cand, with_rect(background(), OBJ, 230)) == "objet avant"
    app.repo.close()


def test_real_deposit_unmasked_after_a_long_stay_is_still_new(tmp_path):
    app, ctrl, cand = _masked_ctrl(tmp_path, stay_s=20, long_mask_s=15, prior=background())
    assert ctrl._masked_by_vehicle(cand, with_rect(background(), OBJ, 230)) is None
    app.repo.close()


def test_without_judge_moved_object_is_not_guessed(tmp_path):
    prior = with_rect(background(), SHIFTED, 230)
    app, ctrl, cand = _masked_ctrl(tmp_path, stay_s=20, long_mask_s=15, prior=prior, judge=False)
    assert ctrl._masked_by_vehicle(cand, with_rect(background(), OBJ, 230)) is None
    app.repo.close()


def test_arrival_is_the_start_of_the_visit_when_earlier(tmp_path):
    """Pistes fragmentées : la première a été oubliée ; le passage, lui, a commencé avant."""
    from depotwatch.models.domain import Visit

    app, ctrl, cand = _masked_ctrl(tmp_path, prior=background())
    ctrl.long_buffer._items.clear()
    ctrl.long_buffer.push(background(), T0 - timedelta(minutes=20))
    ctrl.long_buffer.push(with_rect(background(), CAR, 230), T0 + timedelta(seconds=25))  # déjà le véhicule
    visit = Visit(start=T0 - timedelta(minutes=10), end=cand.first_seen)
    assert ctrl._masked_by_vehicle(cand, with_rect(background(), OBJ, 230), visit) is None
    app.repo.close()


def test_moved_verdict_discards_candidate(tmp_path, monkeypatch):
    from depotwatch.controllers.camera_controller import CameraController

    monkeypatch.setattr(CameraController, "_masked_by_vehicle", lambda self, cand, image, visit=None: "déplacé")
    bg = background()
    app, deps = run(tmp_path, [(bg, 30), (with_rect(bg, OBJ, 230), 60)])
    assert deps == [] and app.cameras["cam1"].rejections["moved"] == 1
    app.repo.close()


def test_object_before_verdict_caps_status_and_is_mentioned(tmp_path, monkeypatch):
    from depotwatch.controllers.camera_controller import CameraController

    monkeypatch.setattr(CameraController, "_masked_by_vehicle", lambda self, cand, image, visit=None: "objet avant")
    bg = background()
    app, deps = run(tmp_path, [(bg, 30), (with_rect(bg, OBJ, 230), 60)])
    assert [d.status for d in deps] == [DepositStatus.TO_REVIEW]
    assert "un objet était déjà là avant ce véhicule" in deps[0].verification
    app.repo.close()


# -- E5 : image −10 min ------------------------------------------------------------------------------------
def test_ten_minutes_before_comes_from_long_buffer(tmp_path):
    bg = background()
    app, deps = run(tmp_path, [(bg, 700), (with_rect(bg, OBJ, 230), 60)], buffer_minutes=1)
    assert len(deps) == 1
    assert "indisponible" not in (deps[0].verification or "")
    app.repo.close()


def test_long_stay_counts_even_if_the_vehicle_covered_the_object_only_briefly(tmp_path):
    """Camion de collecte : garé 20 s (échelle du test) le long des bulles, sur l'objet seulement à la fin."""
    app, ctrl, cand = _masked_ctrl(tmp_path, stay_s=5, long_mask_s=15, prior=with_rect(background(), SHIFTED, 230))
    away = ctrl.monitor.to_analysis(BBox(420, 180, 560, 300))  # même véhicule, plus loin, avant d'avancer
    first_track = ctrl.tracker.active[0]
    for _ in range(15):
        first_track.points.appendleft((first_track.first_ts - timedelta(seconds=1), away))
        first_track.first_ts = first_track.points[0][0]
    assert ctrl._masked_by_vehicle(cand, with_rect(background(), OBJ, 230)) == "déplacé"
    app.repo.close()
