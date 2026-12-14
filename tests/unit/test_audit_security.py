"""Spec 012 : non-régression des failles corrigées."""

from datetime import datetime, timedelta

from depotwatch.services.snapshot import redact
from depotwatch.services.video_source import redact_url
from tests.unit.test_plates import CammraClient, FakeCamera, T, add, event, us
from tests.unit.test_plates import camera as camera  # noqa: F401  (fixture partagée)


def test_car_id_cannot_escape_storage(camera, tmp_path):  # noqa: F811
    from depotwatch.config import PlatesConfig
    from depotwatch.models.repository import DepositRepository
    from depotwatch.services.evidence import EvidenceStore
    from depotwatch.services.plates import PlateCollector

    FakeCamera.events.append((event("../../evil", T), us(T)))
    FakeCamera.events.append((event("/abs/evil", T + timedelta(seconds=1)), us(T + timedelta(seconds=1))))
    add("12345", T + timedelta(seconds=2))
    repo, store = DepositRepository(tmp_path / "db.sqlite3"), EvidenceStore(tmp_path / "ev")
    col = PlateCollector(CammraClient(camera), repo, store, PlatesConfig(enabled=True, url=camera))
    assert col.poll(T + timedelta(minutes=1)) == 1  # seuls les identifiants sûrs sont retenus
    assert not any(p.name.startswith("evil") for p in tmp_path.rglob("*"))
    repo.close()


def test_pagination_stops_when_camera_ignores_offset(camera):  # noqa: F811
    import depotwatch.services.plates as plates

    FakeCamera.cap = 50
    for i in range(50):
        add(5000 + i, T + timedelta(seconds=i))
    orig = FakeCamera.do_GET

    def same_page(self):  # caméra défaillante : renvoie toujours la première page
        self.path = self.path.replace("offset=", "ignored=")
        return orig(self)

    FakeCamera.do_GET = same_page
    try:
        reads = plates.CammraClient(camera, page=50).fetch(T - timedelta(minutes=1), T + timedelta(minutes=5))
    finally:
        FakeCamera.do_GET = orig
    assert len(reads) == 50  # terminé, sans boucle infinie


def test_redaction_with_at_sign_in_password():
    url = "rtsp://user:p@ss@w0rd@10.0.0.1/axis-media/media.amp"
    for out in (redact(url), redact_url(url)):
        assert "p@ss" not in out and "w0rd" not in out and "10.0.0.1" in out


def test_csrf_cross_origin_post_rejected(tmp_path):
    from fastapi.testclient import TestClient

    from depotwatch.controllers.web_controller import create_app
    from depotwatch.models.domain import Deposit, DepositStatus
    from depotwatch.models.repository import DepositRepository
    from tests.integration.test_web import NOW, make_cfg

    cfg = make_cfg(tmp_path)
    repo = DepositRepository(cfg.db_path)
    dep = repo.add(Deposit("cam1", DepositStatus.CONFIRMED, NOW, NOW, [0.1, 0.1, 0.2, 0.2], 0.01, NOW))
    client = TestClient(base_url="http://localhost", app=create_app(cfg, repo, {}))
    evil = client.post(
        f"/deposits/{dep.id}/status",
        data={"status": "false_positive"},
        headers={"Origin": "http://evil.example"},
        follow_redirects=False,
    )
    assert evil.status_code == 403 and repo.get(dep.id).status == DepositStatus.CONFIRMED
    ok = client.post(
        f"/deposits/{dep.id}/status",
        data={"status": "true_positive"},
        headers={"Origin": "http://localhost"},
        follow_redirects=False,
    )
    assert ok.status_code == 303
    page = client.get("/")
    assert page.headers.get("X-Frame-Options") == "DENY"
    assert client.get("/", headers={"Host": "evil.example"}).status_code == 400  # rebinding DNS
    repo.close()


def test_notification_error_does_not_leak_webhook_token():
    from depotwatch.services.notifier import safe_error

    exc = Exception("Client error '403 Forbidden' for url 'https://hooks.example/services/T0/SECRETTOKEN'")
    assert "SECRETTOKEN" not in safe_error(exc)


def test_plate_api_access_is_logged(tmp_path):
    from fastapi.testclient import TestClient

    from depotwatch.config import PlatesConfig
    from depotwatch.controllers.web_controller import create_app
    from depotwatch.models.repository import DepositRepository
    from tests.integration.test_web import make_cfg

    cfg = make_cfg(tmp_path)
    cfg.plates = PlatesConfig(enabled=True, url="http://cam", live_view=True)
    repo = DepositRepository(cfg.db_path)
    TestClient(base_url="http://localhost", app=create_app(cfg, repo, {})).get("/api/plates/latest")
    assert len(repo.plate_accesses(0)) == 1
    repo.close()


def test_download_size_is_capped(camera):  # noqa: F811
    import depotwatch.services.plates as plates

    client = plates.CammraClient(camera, max_bytes=100)
    assert client.image("tools.cgi?action=getImage&name=1/x.jpg") is None  # image de test > 100 octets
    assert datetime  # (import utilisé)
