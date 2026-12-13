import csv
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import cv2
import numpy as np

from depotwatch.datasets.compose import ComposeConfig
from depotwatch.datasets.regions import build_pair_dataset
from depotwatch.services.judge import make_pair
from depotwatch.services.snapshot import fetch_snapshot, redact

ZONE = [(0.1, 0.4), (0.9, 0.4), (0.9, 0.95), (0.1, 0.95)]


def bg(seed=1):
    rng = np.random.default_rng(seed)
    g = rng.integers(60, 140, (360, 640), dtype=np.uint8)
    return cv2.merge([g, g, g])


def obj(v=30):
    img = np.zeros((60, 50, 4), np.uint8)
    cv2.ellipse(img, (25, 30), (22, 27), 0, 0, 360, (v, v, v, 255), -1)
    return img


def test_make_pair_layers():
    before = bg()[100:200, 100:200]
    after = before.copy()
    after[30:70, 30:70] = 230
    p = make_pair(before, after, size=64)
    assert p.shape == (64, 64, 3)
    assert p[32, 32, 2] > 100 and p[2, 2, 2] < 20  # couche « différence » : forte sur l'objet, nulle ailleurs
    brighter = np.clip(before.astype(int) + 40, 0, 255).astype(np.uint8)
    assert make_pair(before, brighter, size=64)[:, :, 2].mean() < 15  # éclairage global compensé


def test_build_pair_dataset_sources_and_split(tmp_path):
    cfg = ComposeConfig(zone=ZONE, near_px=80, far_px=40)
    real = [(bg(5), bg(6), [0.4, 0.5, 0.5, 0.65], "depot", "reel")]
    stats = build_pair_dataset(
        tmp_path / "p",
        {"train": [bg(1), bg(2)], "test": [bg(3)]},
        {"train": {"box": [obj(30)]}, "test": {"box": [obj(200)]}},
        cfg,
        n_train=20,
        n_test=6,
        real=real,
        seed=0,
    )
    rows = list(csv.DictReader((tmp_path / "p" / "index.csv").open()))
    sources = {r["source"] for r in rows}
    assert {"composee", "rien", "ombre", "lumiere", "fantome", "reel"} <= sources
    assert all(r["label"] == "fond" for r in rows if r["source"] in ("rien", "ombre", "lumiere", "fantome"))
    assert stats["test"]["depot"] > 0 and stats["train"]["fond"] > 0
    img = cv2.imread(rows[0]["path"])
    assert img.shape[2] == 3


class Handler(BaseHTTPRequestHandler):
    body = b""

    def do_GET(self):  # noqa: N802
        self.send_response(200)
        self.send_header("Content-Type", "image/jpeg")
        self.end_headers()
        self.wfile.write(Handler.body)

    def log_message(self, *a):
        pass


def test_fetch_snapshot_and_failure():
    ok, buf = cv2.imencode(".jpg", np.full((216, 384, 3), 90, np.uint8))
    Handler.body = buf.tobytes()
    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.handle_request, daemon=True).start()
    img = fetch_snapshot(f"http://user:secret@127.0.0.1:{srv.server_port}/axis-cgi/jpg/image.cgi")
    assert img is not None and img.shape == (216, 384, 3)
    srv.server_close()
    assert fetch_snapshot("http://127.0.0.1:9/none", timeout=0.5) is None  # injoignable : pas d'exception
    assert "secret" not in redact("http://user:secret@cam/x")
