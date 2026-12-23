"""Spec 031 : contrôle de nuit — propositions sur un dépôt déjà signalé, objets passagers."""

from datetime import timedelta

import cv2

from depotwatch.config import CrosscheckConfig
from depotwatch.crosscheck.runner import known_deposit_at, run_crosscheck
from depotwatch.crosscheck.sources import FolderFrames
from depotwatch.models.domain import Deposit, DepositStatus
from depotwatch.models.repository import DepositRepository
from depotwatch.services.detector import NullDetector
from depotwatch.services.evidence import EvidenceStore
from tests.conftest import background, with_rect
from tests.unit.test_crosscheck import DAY, OBJ, T0, camera_cfg

W, H = 640, 360
NORM = [OBJ[0] / W, OBJ[1] / H, OBJ[2] / W, OBJ[3] / H]


def write_day(folder, appear=120, vanish=None, minutes=360, step=2):
    folder.mkdir(parents=True, exist_ok=True)
    bg = background()
    for m in range(0, minutes, step):
        present = m >= appear and (vanish is None or m < vanish)
        img = with_rect(bg, OBJ, 230) if present else bg
        cv2.imwrite(str(folder / f"{(T0 + timedelta(minutes=m)):%Y-%m-%d_%H-%M-%S}.jpg"), img)


def run(tmp_path, repo, **cfg):
    store = EvidenceStore(tmp_path / "ev")
    c = CrosscheckConfig(enabled=True, source="folder", folder=str(tmp_path / "f"), step_s=120, **cfg)
    return run_crosscheck(DAY, camera_cfg(), FolderFrames(tmp_path / "f"), repo, store, NullDetector(), None, c)


def known(repo, status=DepositStatus.CONFIRMED, removed_at=None, note=None, bbox=NORM):
    t = T0 - timedelta(days=1)
    return repo.add(Deposit("cam1", status, t, t, bbox, 0.01, t, removed_at=removed_at, note=note))


# -- E1 : dépôt déjà signalé --------------------------------------------------------------------


def test_real_case_18_touches_active_16():
    d16 = Deposit("cam1", DepositStatus.CONFIRMED, T0 - timedelta(days=1), T0, [0.6602, 0.3403, 0.6719, 0.3694],
                  0.002, T0)  # fmt: skip
    assert known_deposit_at(T0, [0.6414, 0.3333, 0.6625, 0.3667], [d16]) is d16
    assert known_deposit_at(T0, [0.30, 0.60, 0.33, 0.66], [d16]) is None  # ailleurs sur la place
    assert known_deposit_at(T0 - timedelta(days=2), [0.6414, 0.3333, 0.6625, 0.3667], [d16]) is None  # pas encore là


def test_proposal_on_active_deposit_is_not_missed(tmp_path):
    write_day(tmp_path / "f")
    repo = DepositRepository(tmp_path / "db.sqlite3")
    known(repo)
    res = run(tmp_path, repo)
    assert res.known == 1 and res.missed == 0 and len(repo.list()) == 1
    assert repo.crosscheck_runs()[0]["known"] == 1
    repo.close()


def test_deposit_removed_before_does_not_hide(tmp_path):
    write_day(tmp_path / "f")
    repo = DepositRepository(tmp_path / "db.sqlite3")
    known(repo, DepositStatus.REMOVED, removed_at=T0 + timedelta(minutes=30))
    res = run(tmp_path, repo)
    assert res.known == 0 and res.missed == 1
    repo.close()


def test_false_alarm_and_previous_night_deposits_do_not_hide(tmp_path):
    write_day(tmp_path / "f")
    repo = DepositRepository(tmp_path / "db.sqlite3")
    known(repo, DepositStatus.FALSE_POSITIVE)
    known(repo, DepositStatus.TO_REVIEW, note="contrôle croisé du 12/12/2026")  # jamais suivi, jamais enlevé
    res = run(tmp_path, repo)
    assert res.known == 0 and res.missed == 1
    repo.close()


# -- E2 : objet passager --------------------------------------------------------------------------


def test_object_gone_ten_minutes_later_is_transient(tmp_path):
    write_day(tmp_path / "f", appear=120, vanish=130)
    repo = DepositRepository(tmp_path / "db.sqlite3")
    res = run(tmp_path, repo)
    assert res.transient == 1 and res.missed == 0 and repo.list() == []
    assert repo.crosscheck_runs()[0]["transient"] == 1
    repo.close()


def test_object_still_there_is_kept(tmp_path):
    write_day(tmp_path / "f", appear=120)
    repo = DepositRepository(tmp_path / "db.sqlite3")
    res = run(tmp_path, repo)
    assert res.transient == 0 and res.missed == 1
    repo.close()


def test_no_later_image_keeps_proposal(tmp_path):
    write_day(tmp_path / "f", appear=340, minutes=352)  # fin des enregistrements avant la vérification
    repo = DepositRepository(tmp_path / "db.sqlite3")
    res = run(tmp_path, repo)
    assert res.missed == 1 and res.transient == 0
    repo.close()


def test_check_can_be_disabled(tmp_path):
    write_day(tmp_path / "f", appear=120, vanish=130)
    repo = DepositRepository(tmp_path / "db.sqlite3")
    res = run(tmp_path, repo, persist_check_s=0)
    assert res.missed == 1 and res.transient == 0
    repo.close()


def test_occlusion_on_one_later_image_does_not_discard(tmp_path):
    folder = tmp_path / "f"
    write_day(folder, appear=120)
    t = T0 + timedelta(minutes=134)  # une seule image ultérieure masquée (passant, voiture)
    cv2.imwrite(str(folder / f"{t:%Y-%m-%d_%H-%M-%S}.jpg"), with_rect(background(), (280, 200, 380, 330), 20))
    repo = DepositRepository(tmp_path / "db.sqlite3")
    res = run(tmp_path, repo)
    assert res.missed == 1 and res.transient == 0
    repo.close()


def test_existing_database_gets_new_columns(tmp_path):
    import sqlite3

    db = tmp_path / "db.sqlite3"
    DepositRepository(db).close()
    con = sqlite3.connect(db)
    for col in ("known", "transient"):  # base d'une version antérieure
        con.execute(f"ALTER TABLE crosscheck_runs DROP COLUMN {col}")
    con.execute(
        "INSERT INTO crosscheck_runs (day, camera_id, started_at, frames, proposals, matched, missed)"
        " VALUES ('2026-12-01', 'cam1', '2026-12-02T02:00:00+00:00', 600, 0, 0, 0)"
    )
    con.commit()
    con.close()
    repo = DepositRepository(db)
    old = repo.crosscheck_runs()[0]
    assert old["known"] is None and old["transient"] is None
    repo.close()
