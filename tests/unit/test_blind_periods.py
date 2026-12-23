"""Spec 031 : temps sans surveillance (réapprentissages) mesuré, enregistré, résumé chaque matin."""

from datetime import datetime, timedelta

import numpy as np
import pytest

from depotwatch.models.repository import DepositRepository
from depotwatch.services.daily_summary import CameraStatus, build_summary
from depotwatch.services.deposit_engine import DepositEngine
from depotwatch.services.scene_monitor import SceneMonitor
from tests.conftest import T0, H, W, background, times


def bright(img, delta=70):
    return np.clip(img.astype(np.int16) + delta, 0, 255).astype(np.uint8)


class Run:
    def __init__(self, zones, rules):
        self.monitor = SceneMonitor(zones, rules, W, H)
        self.engine = DepositEngine(self.monitor, rules)
        self.t = T0
        self.blind = []
        self.rebaselined = 0

    def go(self, frame, seconds, skip=0.0):
        self.t += timedelta(seconds=skip)
        gray = self.monitor.preprocess(frame)
        for ts in times(self.t, seconds):
            res = self.engine.step(gray, ts, [])
            self.rebaselined += res.rebaselined
            if res.blind is not None:
                self.blind.append(res.blind)
        self.t += timedelta(seconds=seconds)
        return self


# -- E4 : périodes et motifs ---------------------------------------------------------------------


def test_startup_is_a_blind_period(zones, rules):
    r = Run(zones, rules).go(background(), 10)
    assert len(r.blind) == 1
    b = r.blind[0]
    assert b.reason == "startup" and b.start == T0 and 0 < (b.end - b.start).total_seconds() < 10


def test_lighting_change_period(zones, rules):
    r = Run(zones, rules).go(background(), 10)
    change_at = r.t
    r.go(bright(background()), 20)
    assert r.rebaselined == 1 and len(r.blind) == 2
    b = r.blind[1]
    assert b.reason == "lighting" and b.start == change_at
    assert rules.relearn_seconds <= (b.end - b.start).total_seconds() <= rules.relearn_seconds + 2


def test_stream_gap_period(zones, rules):
    r = Run(zones, rules).go(background(), 10)
    r.go(background(), 20, skip=rules.max_frame_gap_s + 5)
    assert [b.reason for b in r.blind] == ["startup", "gap"]


def test_no_period_while_calm(zones, rules):
    r = Run(zones, rules).go(background(), 120)
    assert len(r.blind) == 1  # seulement le démarrage


# -- E4 : base et journal, E7 : purge ------------------------------------------------------------

NOW = datetime(2026, 12, 23, 7, 0).astimezone()


@pytest.fixture
def repo(tmp_path):
    r = DepositRepository(tmp_path / "db.sqlite3")
    yield r
    r.close()


def test_repository_stores_and_purges(repo):
    t = NOW - timedelta(hours=3)
    repo.add_blind_period("cam1", t, t + timedelta(seconds=40), "lighting")
    repo.add_blind_period("cam1", NOW - timedelta(days=100), NOW - timedelta(days=100), "gap")
    rows = repo.blind_periods_between(NOW - timedelta(days=1), NOW)
    assert len(rows) == 1 and rows[0]["reason"] == "lighting" and rows[0]["camera_id"] == "cam1"
    assert repo.purge_blind_periods(NOW - timedelta(days=90)) == 1


# -- E5 : synthèse --------------------------------------------------------------------------------

CAMS = [CameraStatus("cam1", "Bulle à verre", online=True, last_frame_at=NOW)]


def test_summary_reports_blind_time_by_reason_and_worst_hour(repo):
    repo.add_crosscheck("2026-12-22", "cam1", NOW - timedelta(hours=4), 600, 0, 0, 0, None, 500.0)
    eve = NOW - timedelta(days=1)
    for i in range(6):  # 6 × 2 min à 17 h (phares, crépuscule)
        s = eve.replace(hour=17, minute=i * 8)
        repo.add_blind_period("cam1", s, s + timedelta(minutes=2), "lighting")
    s = eve.replace(hour=22)  # coupure de 3 min
    repo.add_blind_period("cam1", s, s + timedelta(minutes=3), "gap")
    out = build_summary(repo, CAMS, NOW - timedelta(days=1), NOW, None)
    assert "SURVEILLANCE" in out.text
    assert "7 réapprentissages" in out.text and "15 min" in out.text
    assert "éclairage 6 (12 min)" in out.text and "coupure du flux 1 (3 min)" in out.text
    assert "17 h" in out.text
    assert "rien à signaler" in out.subject.lower()  # information, pas un point d'attention


def test_summary_without_periods(repo):
    out = build_summary(repo, CAMS, NOW - timedelta(days=1), NOW, None)
    assert "aucun réapprentissage" in out.text.lower()


def test_period_straddling_the_start_is_clipped(repo):
    since = NOW - timedelta(days=1)
    repo.add_blind_period("cam1", since - timedelta(minutes=10), since + timedelta(minutes=2), "startup")
    out = build_summary(repo, CAMS, since, NOW, None)
    assert "1 réapprentissage" in out.text and "2 min" in out.text


def test_night_check_line_shows_known_and_transient(repo):
    repo.add_crosscheck("2026-12-22", "cam1", NOW - timedelta(hours=4), 600, 3, 0, 1, None, 500.0, known=1,
                        transient=1)  # fmt: skip
    out = build_summary(repo, CAMS, NOW - timedelta(days=1), NOW, None)
    assert "1 sur un dépôt déjà signalé" in out.text and "1 passagère" in out.text


# -- E4 : contrôleur (journal + base) ------------------------------------------------------------


def test_controller_logs_and_stores_periods(tmp_path, zones, rules, caplog):
    import logging

    from depotwatch.config import CameraConfig
    from depotwatch.controllers.camera_controller import CameraController
    from depotwatch.services.detector import NullDetector
    from depotwatch.services.evidence import EvidenceStore
    from depotwatch.services.video_source import Frame

    cfg = CameraConfig(id="cam1", name="Test", url="rtsp://x", zones=[z.model_dump() for z in zones], rules=rules)
    repo = DepositRepository(tmp_path / "db.sqlite3")
    ctrl = CameraController(cfg, None, NullDetector(), repo, EvidenceStore(tmp_path / "ev"))
    t = T0
    with caplog.at_level(logging.INFO, logger="depotwatch.controllers.camera_controller"):
        for img, seconds in ((background(), 10), (bright(background()), 20)):
            for ts in times(t, seconds):
                ctrl.process(Frame(img, ts))
            t += timedelta(seconds=seconds)
    rows = repo.blind_periods_between(T0 - timedelta(hours=1), t)
    assert [r["reason"] for r in rows] == ["startup", "lighting"]
    assert "surveillance reprise après" in caplog.text and "(éclairage)" in caplog.text
    repo.close()


def test_degraded_image_counts_until_monitoring_resumes(zones, rules):
    r = Run(zones, rules).go(background(), 10)
    lost = r.t
    r.go(np.full_like(background(), 128), 30)  # image uniforme : caméra voilée
    r.go(background(), 30)
    # l'image voilée est d'abord vue comme un changement d'éclairage, puis jugée dégradée
    assert r.blind[0].reason == "startup" and r.blind[-1].reason == "degraded"
    assert all(b.start >= lost for b in r.blind[1:])
    assert r.blind[-1].end > lost + timedelta(seconds=30)  # jusqu'à la reprise sur l'image rétablie
    assert sum((b.end - b.start).total_seconds() for b in r.blind[1:]) >= 25
