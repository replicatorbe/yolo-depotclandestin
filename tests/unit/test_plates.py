"""Caméra de plaques : collecte, appariement, calage, discrétion (tests avec un faux serveur)."""

import threading
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import pytest

from depotwatch.config import PlatesConfig
from depotwatch.models.repository import DepositRepository
from depotwatch.services.evidence import EvidenceStore
from depotwatch.services.plates import (
    CammraClient,
    PlateCollector,
    PlateRead,
    calibrate_offset,
    candidates,
    plates_summary,
)

T = datetime(2026, 12, 13, 14, 42, 55).astimezone()
ok, JPG = cv2.imencode(".jpg", np.full((30, 120, 3), 200, np.uint8))


def us(dt):
    return int(dt.timestamp() * 1_000_000)


def event(car_id, dt, text="1ABC123", direction=2, conf=0.8):
    return (
        f"<event><TS>{us(dt)}</TS><CAR_ID>{car_id}</CAR_ID><LPR_UTF8>{text}</LPR_UTF8>"
        f"<COUNTRY>BEL</COUNTRY><DIRECTION>{direction}</DIRECTION><THRESHOLD>{conf}</THRESHOLD>"
        f"<LP_BMP>tools.cgi?action=getImage&amp;name=1/{car_id}_lp.jpg</LP_BMP>"
        f"<ROI_BMP>tools.cgi?action=getImage&amp;name=1/{car_id}_roi.jpg</ROI_BMP></event>"
    )


class FakeCamera(BaseHTTPRequestHandler):
    events: list = []
    requests: list = []
    cap = 1000

    def do_GET(self):  # noqa: N802
        u = urlparse(self.path)
        FakeCamera.requests.append(u.path)
        q = parse_qs(u.query)
        if u.path.endswith("search.cgi"):
            lo, hi = int(q["timestampfrom"][0]), int(q["timestampto"][0])
            sel = [e for e in FakeCamera.events if lo <= e[1] <= hi]
            off, lim = int(q.get("offset", ["0"])[0]), int(q.get("limit", ["100"])[0])
            lim = min(lim, FakeCamera.cap)  # la vraie caméra plafonne le nombre de résultats par page
            body = "<events>" + "".join(e[0] for e in sel[off : off + lim]) + "</events>"
            data, ctype = body.encode(), "text/xml"
        elif u.path.endswith("tools.cgi"):
            data, ctype = JPG.tobytes(), "image/jpeg"
        else:
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


@pytest.fixture
def camera():
    srv = HTTPServer(("127.0.0.1", 0), FakeCamera)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    FakeCamera.events, FakeCamera.requests, FakeCamera.cap = [], [], 1000
    yield f"http://user:secret@127.0.0.1:{srv.server_port}"
    srv.shutdown()


def add(car_id, dt, **kw):
    FakeCamera.events.append((event(car_id, dt, **kw), us(dt)))


def test_client_parses_and_paginates(camera):
    for i in range(7):
        add(100 + i, T + timedelta(seconds=i))
    client = CammraClient(camera, page=3)
    reads = client.fetch(T - timedelta(minutes=1), T + timedelta(minutes=1))
    assert len(reads) == 7 and reads[0].car_id == "100" and reads[0].country == "BEL"
    assert reads[0].direction == 2 and reads[0].confidence == pytest.approx(0.8)
    assert client.image(reads[0].plate_image) == JPG.tobytes()
    assert "secret" not in repr(client)


def test_collector_no_duplicates_catch_up_and_purge(camera, tmp_path):
    repo, store = DepositRepository(tmp_path / "db.sqlite3"), EvidenceStore(tmp_path / "ev")
    cfg = PlatesConfig(enabled=True, url=camera, retention_hours=72)
    col = PlateCollector(CammraClient(camera), repo, store, cfg)
    add(1, T)
    assert col.poll(T + timedelta(minutes=1)) == 1
    assert col.poll(T + timedelta(minutes=2)) == 0  # pas de doublon
    add(2, T + timedelta(hours=1))  # pendant une « coupure »
    add(3, T + timedelta(hours=2))
    assert col.poll(T + timedelta(hours=3)) == 2  # rattrapage
    reads = repo.plates_between(T - timedelta(hours=1), T + timedelta(hours=4))
    assert len(reads) == 3 and all((store.root / r.plate_path).is_file() for r in reads)
    repo.link_plates(42, [(reads[0].id, 1, 0.9, 13.0, "départ")])
    assert col.purge(T + timedelta(hours=100)) == 2  # les deux non liées
    left = repo.plates_between(T - timedelta(hours=1), T + timedelta(hours=4))
    assert [r.car_id for r in left] == ["1"]
    repo.close()


def test_disabled_makes_no_request(camera, tmp_path):
    from depotwatch.services.plates import build_collector

    repo = DepositRepository(tmp_path / "db.sqlite3")
    assert build_collector(PlatesConfig(enabled=False, url=camera), repo, EvidenceStore(tmp_path / "ev")) is None
    assert FakeCamera.requests == []
    repo.close()


def read(dt, car="1", direction=2, conf=0.8, text="1ABC123"):
    return PlateRead("cam", car, dt, text, "BEL", direction, conf, None, None)


def test_candidates_window_direction_and_score():
    cfg = PlatesConfig(offset_s=13, tolerance_s=20, direction=2)
    reads = [
        read(T + timedelta(seconds=13), "a"),
        read(T + timedelta(seconds=30), "b", direction=1),
        read(T + timedelta(minutes=7), "c"),
    ]
    c = candidates(reads, departure=T, arrival=None, cfg=cfg)
    assert [x.read.car_id for x in c] == ["a", "b"]  # c hors fenêtre
    assert c[0].score > c[1].score and c[0].delta_s == pytest.approx(13)


def test_same_plate_at_arrival_and_departure_is_boosted():
    cfg = PlatesConfig(offset_s=13, tolerance_s=20, arrival_offset_s=-10)
    arrival = T - timedelta(minutes=2)
    reads = [
        read(arrival - timedelta(seconds=10), "x", text="SAME"),
        read(T + timedelta(seconds=13), "y", text="SAME"),
        read(T + timedelta(seconds=12), "z", text="OTHER"),
    ]
    c = candidates(reads, departure=T, arrival=arrival, cfg=cfg)
    assert c[0].read.text == "SAME"


def test_calibrate_offset_finds_peak():
    rng = np.random.default_rng(0)
    deps = [T + timedelta(minutes=10 * i) for i in range(60)]
    reads = [read(d + timedelta(seconds=float(13 + rng.normal(0, 1.5))), direction=2) for d in deps]
    reads += [read(T + timedelta(seconds=float(s)), direction=1) for s in rng.uniform(0, 36000, 200)]
    cal = calibrate_offset(deps, reads)
    assert abs(cal["offset_s"] - 13) <= 2 and cal["direction"] == 2 and cal["matches"] >= 20
    few = calibrate_offset(deps[:3], reads[:3])
    assert few["offset_s"] is None


def test_summary_never_contains_plate():
    cfg = PlatesConfig()
    c = candidates([read(T + timedelta(seconds=13), text="1XYZ999")], T, None, cfg)
    s = plates_summary(c)
    assert "1XYZ999" not in s and "1 candidat" in s


def test_notification_payload_never_contains_plate():
    from depotwatch.models.domain import Deposit, DepositStatus
    from depotwatch.services.notifier import build_payload

    c = candidates([read(T + timedelta(seconds=13), text="1XYZ999")], T, None, PlatesConfig())
    dep = Deposit(
        "cam1", DepositStatus.CONFIRMED, T, T, [0.1, 0.1, 0.2, 0.2], 0.01, T, id=5, verification=plates_summary(c)
    )
    assert "1XYZ999" not in str(build_payload(dep, "Bulle", None))


def test_client_handles_camera_page_cap(camera):
    FakeCamera.cap = 50  # observé sur la vraie caméra : au plus ~50 résultats par requête
    for i in range(120):
        add(1000 + i, T + timedelta(seconds=i))
    reads = CammraClient(camera, page=100).fetch(T - timedelta(minutes=1), T + timedelta(minutes=5))
    assert len(reads) == 120 and len({r.car_id for r in reads}) == 120
