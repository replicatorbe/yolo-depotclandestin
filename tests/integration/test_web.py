from datetime import datetime

import pytest
from fastapi.testclient import TestClient

from depotwatch.config import AppConfig, CameraConfig, WebConfig, ZoneConfig
from depotwatch.controllers.web_controller import create_app
from depotwatch.models.domain import Deposit, DepositStatus
from depotwatch.models.repository import DepositRepository

NOW = datetime(2026, 1, 1, 22, 0).astimezone()


class FakeCamera:
    def __init__(self):
        self.discarded = []

    def request_discard(self, dep_id):
        self.discarded.append(dep_id)

    latest_jpeg = b"\xff\xd8fakejpeg"

    def status(self):
        from depotwatch.controllers.camera_controller import CameraStatus

        return CameraStatus("cam1", "Test", True, "calm", "calme", None, 12, 0, 1, None)


def make_cfg(tmp_path, **web) -> AppConfig:
    return AppConfig(
        data_dir=tmp_path,
        web=WebConfig(**web),
        cameras=[
            CameraConfig(
                id="cam1",
                name="Test",
                url="rtsp://x",
                zones=[ZoneConfig(kind="watch", points=[(0, 0), (1, 0), (1, 1)])],
            )
        ],
    )


@pytest.fixture
def env(tmp_path):
    cfg = make_cfg(tmp_path)
    repo = DepositRepository(cfg.db_path)
    (cfg.evidence_dir / "cam1").mkdir(parents=True)
    (cfg.evidence_dir / "cam1" / "apres.jpg").write_bytes(b"jpg")
    dep = repo.add(
        Deposit(
            "cam1",
            DepositStatus.CONFIRMED,
            NOW,
            NOW,
            [0.1, 0.2, 0.3, 0.4],
            0.01,
            NOW,
            after_path="cam1/apres.jpg",
            annotated_path="cam1/apres.jpg",
            label="suitcase",
        )
    )
    cam = FakeCamera()
    client = TestClient(base_url="http://localhost", app=create_app(cfg, repo, {"cam1": cam}))
    return client, repo, dep, cam


def test_index_lists_deposits(env):
    client, _, dep, _ = env
    r = client.get("/")
    assert r.status_code == 200
    assert f"#{dep.id}" in r.text and "valise" in r.text


def test_deposit_page_and_qualification(env):
    client, repo, dep, cam = env
    assert client.get(f"/deposits/{dep.id}").status_code == 200
    r = client.post(
        f"/deposits/{dep.id}/status", data={"status": "false_positive", "note": "ombre"}, follow_redirects=False
    )
    assert r.status_code == 303
    updated = repo.get(dep.id)
    assert updated.status == DepositStatus.FALSE_POSITIVE and updated.note == "ombre"
    assert cam.discarded == [dep.id]


def test_api_status_validation(env):
    client, _, dep, _ = env
    assert client.post(f"/api/deposits/{dep.id}/status", json={"status": "nimporte"}).status_code == 400
    assert client.post("/api/deposits/999/status", json={"status": "removed"}).status_code == 404
    r = client.post(f"/api/deposits/{dep.id}/status", json={"status": "removed"})
    assert r.status_code == 200 and r.json()["removed_at"]


def test_evidence_is_confined(env):
    client, *_ = env
    assert client.get("/evidence/cam1/apres.jpg").status_code == 200
    assert client.get("/evidence/../depotwatch.sqlite3").status_code == 404
    assert client.get("/evidence/%2e%2e/depotwatch.sqlite3").status_code == 404


def test_camera_pages(env):
    client, *_ = env
    assert client.get("/cameras/cam1").status_code == 200
    assert client.get("/cameras/cam1/live.jpg").headers["content-type"] == "image/jpeg"
    assert client.get("/cameras/nope").status_code == 404
    assert client.get("/api/health").json()["cameras"][0]["camera_id"] == "cam1"


def test_exposed_web_requires_password(tmp_path):
    with pytest.raises(ValueError):
        make_cfg(tmp_path, host="0.0.0.0")
    cfg = make_cfg(tmp_path, host="0.0.0.0", username="agent", password="secret")
    client = TestClient(base_url="http://localhost", app=create_app(cfg, DepositRepository(cfg.db_path), {}))
    assert client.get("/").status_code == 401
    assert client.get("/", auth=("agent", "secret")).status_code == 200


def test_to_review_status_listed_filtered_and_qualifiable(env):
    client, repo, _, _ = env
    dep = repo.add(
        Deposit(
            "cam1",
            DepositStatus.TO_REVIEW,
            NOW,
            NOW,
            [0.5, 0.5, 0.6, 0.6],
            0.01,
            NOW,
            verification="nouveau (similarité max 0.31 sur 12 instantanés) · modèle : objet non reconnu",
        )
    )
    r = client.get("/?status=to_review")
    assert r.status_code == 200 and f"#{dep.id}" in r.text and "Incertain" in r.text
    page = client.get(f"/deposits/{dep.id}").text
    assert "Vérification" in page and "non reconnu" in page
    assert client.post(f"/api/deposits/{dep.id}/status", json={"status": "true_positive"}).status_code == 200
    assert repo.get(dep.id).status == DepositStatus.TRUE_POSITIVE


def test_review_mode_without_cameras(tmp_path):
    cfg = make_cfg(tmp_path)
    repo = DepositRepository(cfg.db_path)
    dep = repo.add(
        Deposit("mivia", DepositStatus.TO_REVIEW, NOW, NOW, [0.4, 0.5, 0.5, 0.6], 0.01, NOW, note="Mivia vid0153")
    )
    client = TestClient(base_url="http://localhost", app=create_app(cfg, repo, {}))
    assert f"#{dep.id}" in client.get("/?status=to_review").text
    assert client.get(f"/deposits/{dep.id}").status_code == 200
    r = client.post(f"/deposits/{dep.id}/status", data={"status": "true_positive"}, follow_redirects=False)
    assert r.status_code == 303 and repo.get(dep.id).status == DepositStatus.TRUE_POSITIVE
    assert client.get("/api/health").status_code == 200


def test_sort_by_confidence(tmp_path):
    cfg = make_cfg(tmp_path)
    repo = DepositRepository(cfg.db_path)
    low = repo.add(
        Deposit(
            "cam1",
            DepositStatus.TO_REVIEW,
            NOW,
            NOW,
            [0.1, 0.1, 0.2, 0.2],
            0.01,
            NOW,
            label="box",
            label_confidence=0.2,
        )
    )
    high = repo.add(
        Deposit(
            "cam1",
            DepositStatus.TO_REVIEW,
            NOW,
            NOW,
            [0.1, 0.1, 0.2, 0.2],
            0.01,
            NOW,
            label="tire",
            label_confidence=0.9,
        )
    )
    text = (
        TestClient(base_url="http://localhost", app=create_app(cfg, repo, {}))
        .get("/?status=to_review&sort=confiance")
        .text
    )
    assert text.index(f"#{high.id}") < text.index(f"#{low.id}")


def test_vehicle_section_shows_plate_and_logs_access(tmp_path):
    from depotwatch.services.plates import PlateRead

    cfg = make_cfg(tmp_path)
    repo = DepositRepository(cfg.db_path)
    dep = repo.add(
        Deposit(
            "cam1",
            DepositStatus.CONFIRMED,
            NOW,
            NOW,
            [0.1, 0.1, 0.2, 0.2],
            0.01,
            NOW,
            verification="véhicule probable : 1 candidat — voir la fiche",
        )
    )
    pid = repo.add_plate(PlateRead("anpr", "77", NOW, "1TST001", "BEL", 2, 0.8, None, None))
    dep.plate_verdict = "identifié"
    repo.update(dep)
    repo.link_plates(dep.id, [(pid, 1, 4.2, 13.0, "départ", {"aller_retour": "✓", "ordre": "—", "type": "✓"})])
    client = TestClient(base_url="http://localhost", app=create_app(cfg, repo, {}))
    page = client.get(f"/deposits/{dep.id}").text
    assert "Véhicule (caméra de plaques)" in page and "1TST001" in page and "13 s" in page
    assert "Identifié" in page and "✓" in page
    assert len(repo.plate_accesses(dep.id)) == 1
    assert "1TST001" not in client.get("/").text  # jamais dans la liste
    assert "1TST001" not in str(client.get(f"/api/deposits/{dep.id}").json())  # ni dans l'API générale


def test_live_plates_view_only_when_enabled_and_logged(tmp_path):
    from depotwatch.config import PlatesConfig
    from depotwatch.services.plates import PlateRead

    cfg = make_cfg(tmp_path)
    repo = DepositRepository(cfg.db_path)
    repo.add_plate(PlateRead("anpr", "1", NOW, "1LIV001", "BEL", 2, 0.9, "plates/x_lp.jpg", None))
    off = TestClient(base_url="http://localhost", app=create_app(cfg, repo, {}))
    assert off.get("/plates").status_code == 404 and off.get("/api/plates/latest").status_code == 404
    cfg.plates = PlatesConfig(enabled=True, url="http://cam", live_view=True)
    on = TestClient(base_url="http://localhost", app=create_app(cfg, repo, {}))
    assert "Plaques en temps réel" in on.get("/plates").text
    data = on.get("/api/plates/latest").json()
    assert data["plates"][0]["text"] == "1LIV001" and data["plates"][0]["plate_url"] == "/evidence/plates/x_lp.jpg"
    assert len(repo.plate_accesses(0)) >= 1  # vue temps réel consignée (dépôt 0)
    repo.close()


def test_uncertain_plates_are_folded_and_agent_feedback_rejects_a_plate(tmp_path):
    """Spec 017 : « incertain » = lectures non attribuées, repliées ; l'agent rejette une plaque, elle disparaît."""
    from depotwatch.services.plates import PlateRead

    cfg = make_cfg(tmp_path)
    repo = DepositRepository(cfg.db_path)
    dep = repo.add(Deposit("cam1", DepositStatus.TRUE_POSITIVE, NOW, NOW, [0.1, 0.1, 0.2, 0.2], 0.01, NOW))
    p1 = repo.add_plate(PlateRead("anpr", "1", NOW, "1TST001", "BEL", 3, 0.8, None, None))
    p2 = repo.add_plate(PlateRead("anpr", "2", NOW, "1TST002", "BEL", 3, 0.8, None, None))
    dep.plate_verdict = "incertain"
    repo.update(dep)
    repo.link_plates(dep.id, [(p1, 1, 1.2, 9.0, "départ", {}), (p2, 2, 0.8, 32.0, "départ", {})])
    client = TestClient(base_url="http://localhost", app=create_app(cfg, repo, {}))
    page = client.get(f"/deposits/{dep.id}").text
    assert "non attribuées" in page and "<details" in page and "Aucune plaque retenue" in page

    r = client.post(f"/deposits/{dep.id}/plates/feedback", data={"plate_id": str(p1), "verdict": "wrong"})
    assert r.status_code in (200, 303)
    page = client.get(f"/deposits/{dep.id}").text
    assert "1TST001" not in page and "1TST002" in page
    client.post(f"/deposits/{dep.id}/plates/feedback", data={"verdict": "none"})
    assert repo.get(dep.id).plate_verdict == "rejeté"
    assert "1TST002" not in client.get(f"/deposits/{dep.id}").text
    assert repo.plate_feedback_stats()["wrong"] == 1 and repo.plate_feedback_stats()["none"] == 1

    dep.plate_verdict = "probable"
    repo.update(dep)
    p3 = repo.add_plate(PlateRead("anpr", "3", NOW, "1TST003", "BEL", 3, 0.8, None, None))
    repo.link_plates(dep.id, [(p3, 1, 3.0, -1.0, "départ", {})])
    client.post(f"/deposits/{dep.id}/plates/feedback", data={"plate_id": str(p3), "verdict": "ok"})
    assert repo.get(dep.id).plate_verdict == "confirmé"
    assert "Confirmée par un agent" in client.get(f"/deposits/{dep.id}").text


def test_hd_plate_section_shows_pattern_logs_access_and_takes_feedback(tmp_path):
    cfg = make_cfg(tmp_path)
    repo = DepositRepository(cfg.db_path)
    dep = repo.add(Deposit("cam1", DepositStatus.TRUE_POSITIVE, NOW, NOW, [0.1, 0.1, 0.2, 0.2], 0.01, NOW))
    repo.save_hd_plate(
        dep.id,
        {"status": "ok", "pattern": "1AB?123", "fmt": "BE", "frames": 100, "readings": 50, "agree": 45,
         "level": "partielle", "reason": "1 caractère(s) incertain(s)"},
        NOW,
    )  # fmt: skip
    client = TestClient(base_url="http://localhost", app=create_app(cfg, repo, {}))
    page = client.get(f"/deposits/{dep.id}").text
    assert "1-AB?-123" in page and "Lecture partielle" in page and "45 lecture(s)" in page
    assert len(repo.plate_accesses(dep.id)) == 1
    assert "1AB" not in client.get("/").text and "1AB" not in str(client.get(f"/api/deposits/{dep.id}").json())
    client.post(f"/deposits/{dep.id}/plates/feedback", data={"plate_id": "0", "verdict": "wrong"})
    page = client.get(f"/deposits/{dep.id}").text
    assert "1-AB?-123" not in page and "rejetée par un agent" in page


def test_constat_download_and_send_from_the_deposit_page(tmp_path, monkeypatch):
    import depotwatch.services.dossier as mod

    sent = []

    class FakeSMTP:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def starttls(self):
            pass

        def send_message(self, msg):
            sent.append(msg)

    monkeypatch.setattr(mod.smtplib, "SMTP", FakeSMTP)
    cfg = make_cfg(tmp_path)
    cfg.exports.recipients = ["travaux@example.org", "pol@example.org"]
    cfg.notifications.email.host, cfg.notifications.email.sender = "smtp.example.org", "dw@example.org"
    repo = DepositRepository(cfg.db_path)
    dep = repo.add(Deposit("cam1", DepositStatus.CONFIRMED, NOW, NOW, [0.1, 0.1, 0.2, 0.2], 0.01, NOW))
    client = TestClient(base_url="http://localhost", app=create_app(cfg, repo, {}))
    page = client.get(f"/deposits/{dep.id}").text
    assert "Qualifier d'abord" in page and "constat.pdf" not in page
    assert client.get(f"/deposits/{dep.id}/constat.pdf").status_code == 409  # pas encore qualifié
    client.post(f"/deposits/{dep.id}/status", data={"status": "true_positive"})
    page = client.get(f"/deposits/{dep.id}").text
    assert "Constat (PDF)" in page and "Archive" in page and "Envoyer (2 destinataires)" in page
    r = client.get(f"/deposits/{dep.id}/constat.pdf")
    assert r.status_code == 200 and r.content.startswith(b"%PDF") and "attachment" in r.headers["content-disposition"]
    assert client.get(f"/deposits/{dep.id}/constat.zip").status_code == 200
    assert client.post(f"/deposits/{dep.id}/constat/send").status_code in (200, 303)
    assert len(sent) == 1 and sent[0]["To"] == "travaux@example.org, pol@example.org"
    assert len(repo.plate_accesses(dep.id)) >= 2
    page = client.get(f"/deposits/{dep.id}").text
    assert "téléchargement de l’archive" in page and "pol@example.org" in page
