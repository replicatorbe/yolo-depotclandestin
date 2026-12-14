"""Spec 018 : lecture HD d'un dépôt avec un lecteur et un détecteur simulés (plaques fictives)."""

from datetime import datetime, timedelta

import numpy as np

from depotwatch.models.domain import BBox, Deposit, DepositStatus, Detection, DetectionKind
from depotwatch.models.repository import DepositRepository
from depotwatch.services.evidence import EvidenceStore
from depotwatch.services.hd_plate import PlateReading
from depotwatch.services.hd_reading import identify_deposit, read_frames
from depotwatch.services.plates import PlateRead

T0 = datetime(2026, 12, 14, 11, 38).astimezone()
CAR = BBox(1700, 600, 2350, 900)


class FakeDetector:
    def detect(self, img):
        return [
            Detection("car", 0.9, CAR, DetectionKind.VEHICLE),
            Detection("car", 0.9, BBox(0, 1500, 600, 1900), DetectionKind.VEHICLE),  # voiture de passage, loin
        ]


class FakeReader:
    """Lit la plaque si le recadrage est bien celui de la voiture garée ; 4e caractère instable."""

    def __init__(self):
        self.k = 0
        self.crops = []

    def read(self, crop):
        self.crops.append(crop.shape[:2])
        self.k += 1
        fourth = "XXYYV"[self.k % 5]
        conf = [0.99] * 7
        conf[3] = 0.6
        return [(PlateReading(f"1AB{fourth}123", conf, width_px=48), BBox(500, 250, 548, 262))]


def frames(n=6):
    return [(T0 + timedelta(seconds=60 + 2 * i), np.zeros((2160, 3840, 3), np.uint8)) for i in range(n)]


def test_read_frames_crops_the_vehicle_near_the_object_at_full_resolution():
    reader = FakeReader()
    res = read_frames(frames(), [0.55, 0.29, 0.57, 0.34], FakeDetector(), reader)
    assert res.frames == 6 and len(res.readings) == 6
    assert all(h >= 300 and w >= 650 for h, w in reader.crops)  # recadrage pleine résolution de la voiture garée
    assert res.plate.pattern == "1AB?123" and res.crop is not None


def test_identify_deposit_cross_checks_anpr_and_never_logs_plate(tmp_path, caplog):
    repo = DepositRepository(tmp_path / "db.sqlite3")
    store = EvidenceStore(tmp_path / "ev")
    (store.root / "cam1/2026-12-14/114109").mkdir(parents=True)
    dep = repo.add(
        Deposit("cam1", DepositStatus.TRUE_POSITIVE, T0 + timedelta(minutes=3), T0 + timedelta(minutes=8),
                [0.55, 0.29, 0.57, 0.34], 0.007, T0, visit_start=T0, visit_end=T0 + timedelta(minutes=3),
                after_path="cam1/2026-12-14/114109/apres.jpg", plate_verdict="aucun",
                verification="véhicule : aucun (aucune lecture de plaque au départ du véhicule)")
    )  # fmt: skip
    morning = repo.add_plate(PlateRead("anpr", "a", T0 - timedelta(hours=3), "1ABX123", "BEL", 2, 0.8, None, None))
    repo.add_plate(PlateRead("anpr", "b", T0 + timedelta(minutes=4), "1ZZZ999", "BEL", 3, 0.8, None, None))
    with caplog.at_level("DEBUG"):
        row = identify_deposit(repo, store, dep, frames(), FakeDetector(), FakeReader())
    assert row["level"] == "partielle" and row["pattern"] == "1AB?123" and row["crop_path"]
    assert "1AB" not in caplog.text
    again = repo.get(dep.id)
    assert "vidéo HD : plaque partielle" in again.verification and "1AB" not in again.verification
    links = repo.deposit_plates(dep.id)
    assert [link["read"].id for link in links] == [morning] and links[0]["window"] == "hd-passage"
    assert repo.hd_plate(dep.id)["pattern"] == "1AB?123"
    assert repo.deposits_for_hd(T0 - timedelta(days=1), T0 + timedelta(days=1)) == []


def test_two_sources_agree_identifies(tmp_path):
    repo = DepositRepository(tmp_path / "db.sqlite3")
    store = EvidenceStore(tmp_path / "ev")
    dep = repo.add(
        Deposit("cam1", DepositStatus.CONFIRMED, T0 + timedelta(minutes=3), T0 + timedelta(minutes=8),
                [0.55, 0.29, 0.57, 0.34], 0.007, T0, visit_start=T0, visit_end=T0 + timedelta(minutes=3))
    )  # fmt: skip
    pid = repo.add_plate(PlateRead("anpr", "a", T0 + timedelta(minutes=4), "1ABX123", "BEL", 3, 0.8, None, None))
    row = identify_deposit(repo, store, dep, frames(), FakeDetector(), FakeReader())
    assert row["level"] == "identifié-2"
    assert repo.get(dep.id).plate_verdict == "identifié"
    assert repo.deposit_plates(dep.id)[0]["read"].id == pid


class TwoCarsReader:
    """La voiture de l'auteur (petite plaque, pendant la visite) puis une autre voiture plus proche, plus nette
    et plus souvent lue, après la visite : ni sa plaque ni sa photo ne doivent être retenues."""

    def __init__(self):
        self.k = 0

    def read(self, crop):
        self.k += 1
        if self.k <= 4:
            img = np.full((20, 60, 3), 10, np.uint8)
            return [(PlateReading("1ABC123", [0.95] * 7, width_px=48), BBox(0, 0, 48, 12))], img
        return [(PlateReading("2XYZ987", [0.99] * 7, width_px=140), BBox(0, 0, 140, 30))]


def test_vote_and_thumbnail_come_from_the_vehicle_present_during_the_visit():
    class R(TwoCarsReader):
        def read(self, crop):
            out = super().read(crop)
            return out[0] if isinstance(out, tuple) else out

    fr = [(T0 + timedelta(seconds=20 * i), np.full((2160, 3840, 3), 200 if i < 4 else 50, np.uint8)) for i in range(10)]
    res = read_frames(fr, [0.55, 0.29, 0.57, 0.34], FakeDetector(), R(), during=(T0, T0 + timedelta(seconds=70)))
    assert res.plate.pattern == "1ABC123"  # 4 lectures pendant la visite l'emportent sur 6 après
    assert res.vehicle is not None and int(res.vehicle.mean()) == 200  # photo de la voiture de l'auteur
    assert res.crop is not None and int(res.crop.mean()) == 200
