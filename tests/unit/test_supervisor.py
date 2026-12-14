"""Spec 015 : supervision (caméras, disque, plaques, contrôle croisé, chien de garde systemd, santé HTTP)."""

import socket
from datetime import datetime, timedelta
from types import SimpleNamespace

from depotwatch.config import MonitoringConfig
from depotwatch.services.supervisor import Supervisor, sd_notify

T = datetime(2026, 12, 13, 1, 50).astimezone()


class Cam:
    def __init__(self, last=None, state="calm"):
        self.cfg = SimpleNamespace(id="cam1", name="Bulle")
        self.last_frame_at = last
        self.state = SimpleNamespace(value=state)


def sup(cams, **kw):
    cfg = MonitoringConfig(offline_after_s=300, recover_after_s=60, **kw)
    return Supervisor(cfg, cams, data_dir=".", started_at=T - timedelta(hours=1))


def test_camera_offline_reported_once_then_recovered_with_duration():
    cam = Cam(last=T)
    s = sup({"cam1": cam})
    assert s.check(T + timedelta(minutes=2)) == []  # coupure brève : rien
    ev = s.check(T + timedelta(minutes=6))
    assert [e.kind for e in ev] == ["problème"] and "injoignable" in ev[0].label
    assert s.check(T + timedelta(minutes=30)) == []  # une seule fois par épisode
    assert s.problems()
    back = T + timedelta(hours=6, minutes=45)
    cam.last_frame_at = back
    assert s.check(back + timedelta(seconds=10)) == []  # retour pas encore stable
    cam.last_frame_at = back + timedelta(seconds=70)
    ev = s.check(back + timedelta(seconds=75))
    assert [e.kind for e in ev] == ["rétabli"] and "6 h 4" in ev[0].label
    assert not s.problems()


def test_degraded_image_disk_plates_crosscheck():
    cam = Cam(last=T, state="degraded")
    plates = SimpleNamespace(last_error="ConnectError", error_since=T - timedelta(minutes=20))
    repo = SimpleNamespace(
        crosscheck_runs=lambda limit=5: [{"day": "2026-12-12", "camera_id": "cam1", "error": "ConnectError"}]
    )
    s = Supervisor(
        MonitoringConfig(disk_min_free_pct=10),
        {"cam1": cam},
        data_dir=".",
        started_at=T,
        plates=plates,
        repo=repo,
        disk_free_pct=lambda path: 4.0,
    )
    labels = " | ".join(e.label for e in s.check(T + timedelta(seconds=30)))
    assert "image dégradée" in labels and "disque" in labels and "plaques" in labels and "contrôle croisé" in labels


def test_sd_notify_sends_datagram(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # chemin court : une socket UNIX est limitée à ~104 caractères (macOS)
    path = "notify.sock"
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    srv.bind(path)
    monkeypatch.setenv("NOTIFY_SOCKET", path)
    assert sd_notify("READY=1")
    assert srv.recv(64) == b"READY=1"
    srv.close()
    monkeypatch.delenv("NOTIFY_SOCKET")
    assert sd_notify("WATCHDOG=1") is False  # hors systemd : sans effet


def test_health_503_and_banner(tmp_path):
    from fastapi.testclient import TestClient

    from depotwatch.controllers.web_controller import create_app
    from depotwatch.models.repository import DepositRepository
    from tests.integration.test_web import make_cfg

    cfg = make_cfg(tmp_path)
    repo = DepositRepository(cfg.db_path)
    s = sup({"cam1": Cam(last=T)})
    s.check(T + timedelta(minutes=10))
    client = TestClient(base_url="http://localhost", app=create_app(cfg, repo, {}, supervisor=s))
    r = client.get("/api/health")
    assert r.status_code == 503 and r.json()["problems"]
    assert "injoignable" in client.get("/").text
    repo.close()


def test_system_event_notification(monkeypatch):
    from depotwatch.config import NotificationsConfig
    from depotwatch.services.notifier import Notifier

    sent = []
    n = Notifier(
        NotificationsConfig.model_validate({"webhook": {"enabled": True, "url": "http://hook.invalid/x"}}), None, None
    )
    monkeypatch.setattr(n, "_webhook", lambda payload: sent.append(payload))
    assert n.notify_system_event("problème", "caméra Bulle injoignable depuis 5 min") == {"webhook": True}
    assert sent[0]["event"] == "system.problème" and "injoignable" in sent[0]["text"]
    off = Notifier(
        NotificationsConfig.model_validate(
            {"system_events": False, "webhook": {"enabled": True, "url": "http://hook.invalid/x"}}
        ),
        None,
        None,
    )
    assert off.notify_system_event("problème", "x") == {}
