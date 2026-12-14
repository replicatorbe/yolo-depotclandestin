"""De bout en bout : une voiture stationne, laisse un objet et repart ; sa plaque est lue à l'aller et au retour,
une autre voiture passe au même moment. Le dépôt doit être « identifié » sur la bonne plaque, sans que la plaque
n'apparaisse dans le résumé."""

from datetime import datetime, timedelta

from depotwatch.app import Application
from depotwatch.config import PlatesConfig
from depotwatch.models.domain import BBox, Detection, DetectionKind
from depotwatch.services.detector import NullDetector
from depotwatch.services.plates import PlateRead
from depotwatch.services.video_source import Frame
from tests.conftest import background, with_rect
from tests.integration.test_replay import make_config

T0 = datetime(2026, 1, 1, 14, 0).astimezone()
CAR = (60, 180, 200, 300)
OBJ = (205, 240, 255, 290)


class CarDetector(NullDetector):
    def detect(self, img):
        if img[0, 0, 0] == 77:  # marqueur : la voiture est dans l'image
            return [Detection("car", 0.9, BBox(*CAR), DetectionKind.VEHICLE)]
        return []

    def classify_region(self, frame, bbox):
        return ("backpack", 0.8)


def test_parked_car_plate_identified_among_simultaneous_traffic(tmp_path):
    cfg = make_config(tmp_path)
    cfg.plates = PlatesConfig(enabled=True, url="http://camera.invalid", offset_s=13, tolerance_s=20, direction=2)
    app = Application(cfg, detector=CarDetector(), sources={"cam1": object()})
    ctrl = app.cameras["cam1"]
    repo = app.repo
    from depotwatch.services.plate_calibration import SideCalibration

    repo.save_plate_calibration(  # calage par côté (spec 017) : sens 2, 13 s après la sortie, ± 4 s
        "cam1", {s: SideCalibration(s, 2, 13.0, 4.0, 0.6, 0.02, 300, True) for s in ("gauche", "droite", "bas")}, T0
    )
    reads = [
        ("1", 10 - 12, "1AAA001", 3),
        ("2", 40 + 13, "1AAA001", 2),
        ("3", 40 + 10, "1BBB002", 2),
        ("4", 40 + 16, "1CCC003", 2),
    ]
    for car_id, s, text, d in reads:
        repo.add_plate(PlateRead("anpr", car_id, T0 + timedelta(seconds=s), text, "BEL", d, 0.8, None, None))

    bg = background()
    with_car = with_rect(with_rect(bg, CAR, 40), OBJ, 230)
    with_car[0, 0] = 77
    after = with_rect(bg, OBJ, 230)
    ts = T0
    for frame, seconds in ((bg, 10), (with_car, 30), (after, 60)):
        for _ in range(seconds * 2):
            ctrl.process(Frame(frame, ts))
            ts += timedelta(seconds=0.5)

    deps = repo.list()
    assert len(deps) == 1
    dep = deps[0]
    assert dep.plate_verdict == "identifié"
    assert "identifié" in dep.verification and "1AAA001" not in dep.verification
    links = repo.deposit_plates(dep.id)
    assert links[0]["read"].text == "1AAA001" and links[0]["evidence"]["aller_retour"] == "✓"
    assert {link["read"].text for link in links} == {"1AAA001", "1BBB002", "1CCC003"}
    repo.close()
