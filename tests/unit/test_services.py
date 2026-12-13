import json
import socket
import threading
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from depotwatch.config import AppConfig, NotificationsConfig, load_config
from depotwatch.models.domain import Deposit, DepositStatus
from depotwatch.models.repository import DepositRepository
from depotwatch.services.evidence import EvidenceStore
from depotwatch.services.frame_buffer import FrameBuffer
from depotwatch.services.notifier import Notifier
from depotwatch.services.retention import purge
from depotwatch.services.video_source import redact_url
from tests.conftest import background

NOW = datetime(2026, 1, 1, 22, 0).astimezone()


def deposit(**kw) -> Deposit:
    base = dict(
        camera_id="cam1",
        status=DepositStatus.CONFIRMED,
        appeared_at=NOW,
        confirmed_at=NOW,
        bbox=[0.1, 0.1, 0.2, 0.2],
        area_ratio=0.01,
        updated_at=NOW,
    )
    base.update(kw)
    return Deposit(**base)


def test_webhook_payload_is_sent():
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            received.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(204)
            self.end_headers()

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.handle_request, daemon=True).start()
    cfg = NotificationsConfig.model_validate(
        {"webhook": {"enabled": True, "url": f"http://127.0.0.1:{srv.server_port}/hook"}}
    )
    results = []
    n = Notifier(cfg, evidence_root=None, public_url="http://srv:8080", on_result=lambda *a: results.append(a))
    dep = deposit(id=7, label="suitcase")
    assert n.notify(dep, "Bulle") == {"webhook": True}
    assert received[0]["deposit_id"] == 7
    assert received[0]["url"] == "http://srv:8080/deposits/7"
    assert "valise" in received[0]["text"]
    assert results == [(7, "webhook", True, None)]
    srv.server_close()


def test_tcp_event_is_sent():
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    got = []

    def accept():
        conn, _ = srv.accept()
        got.append(conn.recv(100).decode())
        conn.close()

    t = threading.Thread(target=accept, daemon=True)
    t.start()
    cfg = NotificationsConfig.model_validate(
        {"tcp": {"enabled": True, "host": "127.0.0.1", "port": srv.getsockname()[1]}}
    )
    assert Notifier(cfg, None, None).notify(deposit(id=3), "Bulle") == {"tcp": True}
    t.join(2)
    assert got == ["DEPOT_cam1"]
    srv.close()


def test_disabled_notifier_sends_nothing():
    n = Notifier(NotificationsConfig(), None, None)
    assert not n.enabled
    assert n.notify(deposit(id=1), "Bulle") == {}


def test_retention_purges_old_deposits(tmp_path):
    repo = DepositRepository(tmp_path / "db.sqlite3")
    store = EvidenceStore(tmp_path / "evidence")
    old_folder = store.folder_for("cam1", NOW - timedelta(days=40))
    old_rel = store.save_jpeg(old_folder, "apres.jpg", background())
    repo.add(
        deposit(
            confirmed_at=NOW - timedelta(days=40),
            after_path=old_rel,
            status=DepositStatus.REMOVED,
            removed_at=NOW - timedelta(days=39),
        )
    )  # résolu : purgé ; un dépôt encore au sol est gardé
    repo.add(deposit(confirmed_at=NOW - timedelta(days=2)))
    assert purge(repo, store, 30, now=NOW) == 1
    assert len(repo.list()) == 1
    assert not (store.root / old_rel).exists()


def test_frame_buffer_rate_and_lookup():
    buf = FrameBuffer(minutes=1, fps=1)
    img = background()
    for i in range(0, 200):  # 100 s à 2 images/s
        buf.push(img, NOW + timedelta(seconds=i / 2))
    assert 55 <= len(buf) <= 62  # 1 image/s, 60 s max
    found = buf.at_or_before(NOW + timedelta(seconds=80.5))
    assert found and found[0] == NOW + timedelta(seconds=80)
    assert buf.at_or_before(NOW) is None


def test_redact_url():
    assert redact_url("rtsp://user:pw@10.0.0.1/x") == "rtsp://***@10.0.0.1/x"


def test_config_env_expansion_and_validation(tmp_path, monkeypatch):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        "cameras:\n  - id: cam1\n    name: A\n    url: rtsp://${CAMU}:${CAMP}@h/x\n"
        "    zones: [{kind: watch, points: [[0,0],[1,0],[1,1]]}]\n"
    )
    monkeypatch.setenv("CAMU", "u")
    monkeypatch.setenv("CAMP", "p")
    cfg = load_config(cfg_file)
    assert cfg.cameras[0].url == "rtsp://u:p@h/x"
    monkeypatch.delenv("CAMP")
    with pytest.raises(ValueError):
        load_config(cfg_file)


def test_config_requires_watch_zone():
    with pytest.raises(ValueError):
        AppConfig.model_validate(
            {
                "cameras": [
                    {
                        "id": "c",
                        "name": "c",
                        "url": "x",
                        "zones": [{"kind": "exclude", "points": [[0, 0], [1, 0], [1, 1]]}],
                    }
                ]
            }
        )


def test_evidence_folders_are_unique_for_same_second(tmp_path):
    from datetime import datetime

    from depotwatch.services.evidence import EvidenceStore

    store = EvidenceStore(tmp_path)
    ts = datetime(2026, 1, 1, 6, 55, 20).astimezone()
    a = store.folder_for("cam1", ts)
    (a / "apres.jpg").write_bytes(b"x")
    b = store.folder_for("cam1", ts)
    assert a != b and b.name == "065520_2"


def test_camera_event_sent_only_when_enabled():
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            received.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(204)
            self.end_headers()

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.handle_request, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}/hook"
    off = Notifier(NotificationsConfig.model_validate({"webhook": {"enabled": True, "url": url}}), None, None)
    assert off.notify_camera_event("cam1", "Bulle", "degraded", "image floue ou voilée") == {}
    on = Notifier(
        NotificationsConfig.model_validate({"camera_events": True, "webhook": {"enabled": True, "url": url}}),
        None,
        None,
    )
    assert on.notify_camera_event("cam1", "Bulle", "degraded", "image floue ou voilée") == {"webhook": True}
    assert received[0]["event"] == "camera.degraded" and "voilée" in received[0]["text"]
    srv.server_close()


def test_file_source_freeze_and_forced_fps(tmp_path):
    import cv2

    from depotwatch.services.video_source import FileSource
    from tests.conftest import background

    path = tmp_path / "v.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (640, 360))
    for _ in range(20):  # 2 s à 10 i/s
        w.write(background())
    w.release()
    start = datetime(2026, 1, 1).astimezone()
    frames = list(FileSource(str(path), start=start, freeze_s=3).frames(2))
    assert (frames[-1].ts - start).total_seconds() >= 4.4  # 2 s de vidéo + 3 s de gel
    slow = list(FileSource(str(path), start=start, fps=5).frames(2))  # la vidéo dure 4 s en réalité
    assert 3.4 <= (slow[-1].ts - start).total_seconds() < 4.1
