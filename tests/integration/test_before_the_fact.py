"""Spec 013 : images d'avant à plusieurs échéances, objets démasqués par un véhicule, liaison bornée par le juge."""

from datetime import datetime, timedelta

from depotwatch.app import Application
from depotwatch.controllers.camera_controller import decide_status
from depotwatch.models.domain import BBox, DepositStatus, Detection, DetectionKind
from depotwatch.services.detector import NullDetector
from depotwatch.services.video_source import Frame
from tests.conftest import background, with_rect
from tests.integration.test_replay import make_config

T0 = datetime(2026, 1, 1, 14, 0).astimezone()
CAR = (60, 180, 200, 300)
OBJ = (150, 240, 190, 290)  # sous la voiture (masqué tant qu'elle est là)
NEW = (300, 240, 350, 290)  # ailleurs (vrai dépôt)


class CarDetector(NullDetector):
    def detect(self, img):
        if img[0, 0, 0] == 77:
            return [Detection("car", 0.9, BBox(*CAR), DetectionKind.VEHICLE)]
        return []

    def classify_region(self, frame, bbox):
        return ("backpack", 0.8)


def _paint_car(img):
    """Carrosserie texturée (comme une vraie voiture, pas un rectangle uni aux bords nets)."""
    out = img.copy()
    x1, y1, x2, y2 = CAR
    out[y1:y2, x1:x2] = (background(seed=9)[y1:y2, x1:x2] * 0.7).astype(out.dtype)
    return out


def car(img):
    out = _paint_car(img)
    out[0, 0] = 77
    return out


def car_unseen(img):
    """Voiture présente mais non détectée sur cette image (détection intermittente, comme en réalité)."""
    return _paint_car(img)


def parked(img, seconds):
    """Voiture garée, détectée 9 images sur 10."""
    return [(car(img), 4.5), (car_unseen(img), 0.5)] * int(seconds / 5)


def run(tmp_path, segments, buffer_minutes=15, rules=None):
    cfg = make_config(tmp_path)
    cfg.cameras[0].rules.buffer_minutes = buffer_minutes
    for k, v in (rules or {}).items():
        setattr(cfg.cameras[0].rules, k, v)
    app = Application(cfg, detector=CarDetector(), sources={"cam1": object()})
    ctrl, ts = app.cameras["cam1"], T0
    for frame, seconds in segments:
        for _ in range(int(seconds * 2)):
            ctrl.process(Frame(frame, ts))
            ts += timedelta(seconds=0.5)
    ctrl.wait_background()
    deps = app.repo.list()
    return app, deps


def test_timeline_with_three_offsets_and_main_before_at_3_minutes(tmp_path):
    bg = background()
    app, deps = run(tmp_path, [(bg, 660), (with_rect(bg, NEW, 230), 60)])
    assert len(deps) == 1
    d = deps[0]
    assert d.timeline_path and (app.cfg.evidence_dir / d.timeline_path).is_file()
    assert d.before_path and "indisponible" not in (d.verification or "")
    app.repo.close()


def test_recent_start_reports_missing_offsets(tmp_path):
    bg = background()
    app, deps = run(tmp_path, [(bg, 200), (with_rect(bg, NEW, 230), 60)])
    d = deps[0]
    assert "−10 min indisponible" in d.verification and "analyse démarrée" in d.verification
    app.repo.close()


def _ctrl_with_vehicle(tmp_path, prior_frame=None):
    """Contrôleur dont le suivi contient une voiture passée sur la zone ; tampon éventuellement garni avant elle."""
    from depotwatch.models.domain import Candidate

    cfg = make_config(tmp_path)
    app = Application(cfg, detector=CarDetector(), sources={"cam1": object()})
    ctrl = app.cameras["cam1"]
    ctrl.process(Frame(background(), T0))  # initialise moniteur et moteur
    if prior_frame is not None:
        ctrl.buffer.push(prior_frame, T0 + timedelta(seconds=10))
    arrival = T0 + timedelta(seconds=30)
    for k in range(10):
        ctrl.tracker.update(
            [Detection("car", 0.9, ctrl.monitor.to_analysis(BBox(*CAR)), DetectionKind.VEHICLE)],
            arrival + timedelta(seconds=k),
        )
    cand = Candidate(
        1,
        ctrl.monitor.to_analysis(BBox(*OBJ)),
        arrival + timedelta(seconds=60),
        arrival + timedelta(seconds=60),
        hits=1,
        checks=1,
    )
    return app, ctrl, cand


def test_masking_without_prior_image_is_unknown(tmp_path):
    app, ctrl, cand = _ctrl_with_vehicle(tmp_path)
    ctrl.buffer._items.clear()  # rien avant l'arrivée du véhicule (garé dès le démarrage)
    ctrl.long_buffer._items.clear()
    assert ctrl._masked_by_vehicle(cand, with_rect(background(), OBJ, 230)) == "inconnu"
    app.repo.close()


def test_masking_object_already_there_before_vehicle(tmp_path):
    dirty = with_rect(background(), OBJ, 230)
    app, ctrl, cand = _ctrl_with_vehicle(tmp_path, prior_frame=dirty)
    assert ctrl._masked_by_vehicle(cand, dirty) == "déjà là"
    app.repo.close()


def test_masking_object_absent_before_vehicle_is_a_real_appearance(tmp_path):
    app, ctrl, cand = _ctrl_with_vehicle(tmp_path, prior_frame=background())
    assert ctrl._masked_by_vehicle(cand, with_rect(background(), OBJ, 230)) is None
    app.repo.close()


def test_unknown_masking_caps_status_and_is_mentioned(tmp_path, monkeypatch):
    from depotwatch.controllers.camera_controller import CameraController

    monkeypatch.setattr(CameraController, "_masked_by_vehicle", lambda self, cand, image, visit=None: "inconnu")
    bg = background()
    app, deps = run(tmp_path, [(bg, 30), (with_rect(bg, NEW, 230), 60)])
    assert [d.status for d in deps] == [DepositStatus.TO_REVIEW]
    assert "masqué par un véhicule" in deps[0].verification
    app.repo.close()


def test_already_there_rejects_candidate(tmp_path, monkeypatch):
    from depotwatch.controllers.camera_controller import CameraController

    monkeypatch.setattr(CameraController, "_masked_by_vehicle", lambda self, cand, image, visit=None: "déjà là")
    bg = background()
    app, deps = run(tmp_path, [(bg, 30), (with_rect(bg, NEW, 230), 60)])
    assert deps == [] and app.cameras["cam1"].rejections["masked"] == 1
    app.repo.close()


def test_real_deposit_next_to_a_car_still_confirmed(tmp_path):
    bg = background()
    with_obj = with_rect(bg, NEW, 230)
    app, deps = run(tmp_path, [(bg, 30), (car(with_obj), 20), (with_obj, 70)])
    assert [d.status for d in deps] == [DepositStatus.CONFIRMED]
    app.repo.close()


def test_link_does_not_override_strong_judge_doubt():
    assert decide_status(None, "review", 0.06, 0.75, 0.05, linked=True, link_min=0.25) == DepositStatus.TO_REVIEW
    assert decide_status(None, "review", 0.40, 0.75, 0.05, linked=True, link_min=0.25) == DepositStatus.CONFIRMED
