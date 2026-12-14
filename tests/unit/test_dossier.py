"""Spec 019 : dossier de constat (travaux sans donnée personnelle, police complet), envoi et traçabilité."""

import io
import zipfile
from datetime import datetime, timedelta

import cv2
import numpy as np
import pytest

from depotwatch.config import ExportsConfig, NotificationsConfig
from depotwatch.models.domain import Deposit, DepositStatus
from depotwatch.models.repository import DepositRepository
from depotwatch.services.dossier import DossierRefused, build, send
from depotwatch.services.evidence import EvidenceStore
from depotwatch.services.plates import PlateRead

T0 = datetime(2026, 12, 14, 11, 41).astimezone()
FOLDER = "cam1/2026-12-14/114109"


@pytest.fixture
def setup(tmp_path):
    repo = DepositRepository(tmp_path / "db.sqlite3")
    store = EvidenceStore(tmp_path / "ev")
    d = store.root / FOLDER
    d.mkdir(parents=True)
    for name in (
        "avant.jpg",
        "apres.jpg",
        "annotee.jpg",
        "auteur.jpg",
        "frise.jpg",
        "vehicule_hd.jpg",
        "plaque_hd.jpg",
    ):
        cv2.imwrite(str(d / name), np.full((90, 160, 3), 120, np.uint8))
    (d / "sequence.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42fictif")
    dep = repo.add(
        Deposit("cam1", DepositStatus.TRUE_POSITIVE, T0, T0 + timedelta(minutes=5), [0.5, 0.3, 0.6, 0.4], 0.007,
                T0, visit_start=T0 - timedelta(minutes=2), visit_end=T0, label="appliance", label_confidence=0.89,
                before_path=f"{FOLDER}/avant.jpg", after_path=f"{FOLDER}/apres.jpg",
                annotated_path=f"{FOLDER}/annotee.jpg", author_path=f"{FOLDER}/auteur.jpg",
                timeline_path=f"{FOLDER}/frise.jpg", visit_path=f"{FOLDER}/passage.jpg",
                clip_path=f"{FOLDER}/sequence.mp4",
                note="frigo au pied des bulles",
                plate_verdict="incertain", verification="auteur probable : personne")
    )  # fmt: skip
    pid = repo.add_plate(PlateRead("anpr", "x", T0, "1QQQ555", "BEL", 3, 0.8, None, None))
    repo.link_plates(dep.id, [(pid, 1, 1.0, 9.0, "départ", {})])  # lecture non retenue (incertain)
    repo.save_hd_plate(
        dep.id,
        {"status": "ok", "pattern": "2ABC123", "fmt": "BE", "frames": 119, "readings": 60, "agree": 40,
         "level": "lue-hd", "reason": "40 images concordantes", "crop_path": f"{FOLDER}/plaque_hd.jpg"},
        T0,
    )  # fmt: skip
    cfg = ExportsConfig(
        site_name="Site d'essai", recipients={"travaux": ["travaux@example.org"], "police": ["pol@example.org"]}
    )
    return repo, store, dep, cfg


def text_of(pdf: bytes) -> bytes:
    return pdf  # PDF non compressé en test : le texte se lit directement


def test_travaux_has_no_personal_data(setup):
    repo, store, dep, cfg = setup
    d = build(dep, "travaux", repo, store, cfg, "Bulle à verre", "agent1", compress=False)
    pdf = text_of(d.pdf)
    assert pdf.startswith(b"%PDF") and b"Service travaux" in pdf
    assert b"2ABC123" not in pdf and b"2-ABC-123" not in pdf and b"1QQQ555" not in pdf
    assert b"auteur" not in pdf.lower() and b"plaque" not in pdf.lower()
    assert d.zip is None and len(d.sha256) == 64
    assert d.images == ["annotee.jpg", "apres.jpg"]


def test_police_contains_retained_plate_hashes_and_vms_reference(setup):
    repo, store, dep, cfg = setup
    d = build(dep, "police", repo, store, cfg, "Bulle à verre", "agent1", compress=False)
    pdf = text_of(d.pdf)
    assert b"2-ABC-123" in pdf  # plaque lue sur la vidéo HD (retenue)
    assert b"1QQQ555" not in pdf  # lecture ANPR incertaine : jamais dans le dossier
    assert b"SHA-256" in pdf and b"VMS" in pdf and b"agent1" in pdf
    z = zipfile.ZipFile(io.BytesIO(d.zip))
    names = set(z.namelist())
    assert {"dossier.pdf", "manifeste-sha256.txt", "auteur.jpg", "sequence.mp4"} <= names
    assert "passage.jpg" not in names  # autres usagers au premier plan : jamais dans le dossier
    manifest = z.read("manifeste-sha256.txt").decode()
    assert "auteur.jpg" in manifest and d.sha256 in manifest


def test_police_rejected_plate_is_excluded(setup):
    repo, store, dep, cfg = setup
    repo.add_plate_feedback(dep.id, 0, "wrong", "agent1", T0)
    pdf = build(dep, "police", repo, store, cfg, "Bulle", "agent1", compress=False).pdf
    assert b"2-ABC-123" not in pdf and b"Aucune plaque retenue" in pdf


def test_police_requires_true_positive(setup):
    repo, store, dep, cfg = setup
    dep.status = DepositStatus.TO_REVIEW
    with pytest.raises(DossierRefused):
        build(dep, "police", repo, store, cfg, "Bulle", "agent1")
    assert build(dep, "travaux", repo, store, cfg, "Bulle", "agent1").pdf.startswith(b"%PDF")


class FakeSMTP:
    sent: list = []
    fail = False

    def __init__(self, host, port, timeout=20):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def starttls(self):
        pass

    def login(self, u, p):
        pass

    def send_message(self, msg):
        if FakeSMTP.fail:
            raise OSError("serveur injoignable")
        FakeSMTP.sent.append(msg)


def test_send_records_export_and_never_puts_plate_in_subject(setup, monkeypatch):
    repo, store, dep, cfg = setup
    import depotwatch.services.dossier as mod

    monkeypatch.setattr(mod.smtplib, "SMTP", FakeSMTP)
    mail = NotificationsConfig().email.model_copy(update={"host": "smtp.example.org", "sender": "dw@example.org"})
    d = build(dep, "police", repo, store, cfg, "Bulle", "agent1")
    assert send(d, dep, "police", cfg, mail, repo, "agent1")
    msg = FakeSMTP.sent[-1]
    assert msg["To"] == "pol@example.org" and "2ABC123" not in msg["Subject"] and "2-ABC-123" not in msg["Subject"]
    assert {p.get_filename() for p in msg.iter_attachments()} >= {f"constat-{dep.id}-police.pdf"}
    FakeSMTP.fail = True
    assert not send(d, dep, "police", cfg, mail, repo, "agent1")
    FakeSMTP.fail = False
    log = repo.exports_for(dep.id)
    assert [(e["kind"], e["action"], e["ok"]) for e in log] == [("police", "send", 1), ("police", "send", 0)]
    assert log[0]["sha256"] == d.sha256 and "pol@example.org" in log[0]["recipients"]


def test_send_without_recipients_is_refused(setup):
    repo, store, dep, cfg = setup
    cfg = cfg.model_copy(update={"recipients": {}})
    mail = NotificationsConfig().email.model_copy(update={"host": "smtp.example.org", "sender": "dw@example.org"})
    d = build(dep, "travaux", repo, store, cfg, "Bulle", "agent1")
    with pytest.raises(DossierRefused):
        send(d, dep, "travaux", cfg, mail, repo, "agent1")
