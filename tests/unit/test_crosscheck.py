"""Spec 014 : contrôle croisé nocturne (sources, comparaison, doublons, rappel estimé)."""

import shutil
import struct
import subprocess
from datetime import UTC, date, datetime, timedelta

import cv2
import numpy as np
import pytest

from depotwatch.config import CrosscheckConfig
from depotwatch.crosscheck.runner import match_alert, run_crosscheck
from depotwatch.crosscheck.sources import FolderFrames, LocalFS, MilestoneFrames
from depotwatch.models.domain import Deposit, DepositStatus
from depotwatch.models.repository import DepositRepository
from depotwatch.services.detector import NullDetector
from depotwatch.services.evidence import EvidenceStore
from tests.conftest import background, with_rect

DAY = date(2026, 12, 13)
T0 = datetime(2026, 12, 13, 8, 0).astimezone()
OBJ = (300, 250, 360, 300)
ZONES = [
    {"kind": "watch", "points": [[0.05, 0.4], [0.95, 0.4], [0.95, 0.95], [0.05, 0.95]]},
    {"kind": "exclude", "points": [[0.7, 0.4], [0.95, 0.4], [0.95, 0.6], [0.7, 0.6]]},
]
EPOCH = datetime(1601, 1, 1, tzinfo=UTC)


def write_day(folder, obj_at_min=120, minutes=360, step_min=2, box=OBJ):
    folder.mkdir(parents=True, exist_ok=True)
    bg = background()
    for m in range(0, minutes, step_min):
        img = with_rect(bg, box, 230) if m >= obj_at_min else bg
        cv2.imwrite(str(folder / f"{(T0 + timedelta(minutes=m)):%Y-%m-%d_%H-%M-%S}.jpg"), img)


def camera_cfg():
    from depotwatch.config import CameraConfig

    return CameraConfig(id="cam1", name="Test", url="rtsp://x", zones=ZONES)


def test_folder_source_filters_interval(tmp_path):
    write_day(tmp_path / "f", minutes=60)
    frames = list(FolderFrames(tmp_path / "f").frames(T0 + timedelta(minutes=10), T0 + timedelta(minutes=20)))
    assert len(frames) == 6 and all(T0 + timedelta(minutes=10) <= t <= T0 + timedelta(minutes=20) for t, _ in frames)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg absent")
def test_milestone_source_reads_block_headers_and_samples(tmp_path):
    root, dev, track = tmp_path / "MediaDatabase" / "store", "dev-guid", "track-guid"
    table = root / f"{dev}_LOCAL_2026-12-13_09-00-00" / track
    table.mkdir(parents=True)
    for i in range(6):  # 6 blocs de 30 s
        ts = (T0 + timedelta(seconds=30 * i)).astimezone(UTC)
        ft = int((ts - EPOCH).total_seconds() * 10_000_000)
        raw = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc=size=320x240:rate=4",
                "-t",
                "1",
                "-c:v",
                "libx264",
                "-f",
                "h264",
                "pipe:1",
            ],
            capture_output=True,
            check=True,
        ).stdout
        (table / f"block{i}.blk").write_bytes(struct.pack("<q", ft) + raw)
    old = root / f"{dev}_LOCAL_2026-11-20_09-00-00" / track  # table d'un autre jour : jamais listée
    old.mkdir(parents=True)
    src = MilestoneFrames(str(root), dev, track, step_s=60, fs=LocalFS())
    assert not MilestoneFrames._overlaps(f"{dev}_LOCAL_2026-11-20_09-00-00", T0, T0 + timedelta(hours=1))
    frames = list(src.frames(T0 - timedelta(minutes=1), T0 + timedelta(minutes=10)))
    assert len(frames) == 3  # un bloc sur deux (pas de 60 s)
    assert frames[0][0] == T0 and frames[0][1].shape[:2] == (240, 320)


def test_match_alert_location_and_time():
    alerts = [Deposit("cam1", DepositStatus.REMOVED, T0, T0, [0.47, 0.69, 0.56, 0.83], 0.01, T0)]
    assert match_alert(T0 + timedelta(minutes=5), [0.46, 0.68, 0.57, 0.84], alerts, 900, 3600)
    assert not match_alert(T0 + timedelta(minutes=5), [0.1, 0.45, 0.15, 0.5], alerts, 900, 3600)
    assert not match_alert(T0 + timedelta(hours=3), [0.46, 0.68, 0.57, 0.84], alerts, 900, 3600)


def run(tmp_path, repo):
    store = EvidenceStore(tmp_path / "ev")
    cfg = CrosscheckConfig(enabled=True, source="folder", folder=str(tmp_path / "f"), step_s=120)
    return run_crosscheck(DAY, camera_cfg(), FolderFrames(tmp_path / "f"), repo, store, NullDetector(), None, cfg)


def test_missed_deposit_becomes_to_review_without_duplicates(tmp_path):
    write_day(tmp_path / "f")
    repo = DepositRepository(tmp_path / "db.sqlite3")
    res = run(tmp_path, repo)
    assert res.frames > 100 and res.missed == 1 and res.matched == 0
    deps = repo.list()
    assert len(deps) == 1 and deps[0].status == DepositStatus.TO_REVIEW
    assert "contrôle croisé" in deps[0].verification and deps[0].before_path and deps[0].after_path
    again = run(tmp_path, repo)  # relancé : pas de doublon
    assert again.skipped and len(repo.list()) == 1
    assert len(repo.crosscheck_runs()) == 1
    repo.close()


def test_deposit_seen_live_is_matched(tmp_path):
    write_day(tmp_path / "f")
    repo = DepositRepository(tmp_path / "db.sqlite3")
    h, w = 360, 640
    repo.add(
        Deposit(
            "cam1",
            DepositStatus.CONFIRMED,
            T0 + timedelta(minutes=118),
            T0 + timedelta(minutes=123),
            [OBJ[0] / w, OBJ[1] / h, OBJ[2] / w, OBJ[3] / h],
            0.01,
            T0,
        )
    )
    res = run(tmp_path, repo)
    assert res.matched == 1 and res.missed == 0 and len(repo.list()) == 1
    repo.close()


def test_proposals_in_excluded_zone_are_ignored(tmp_path):
    write_day(tmp_path / "f", box=(500, 160, 560, 200))  # dans la zone d'exclusion
    repo = DepositRepository(tmp_path / "db.sqlite3")
    res = run(tmp_path, repo)
    assert res.missed == 0 and repo.list() == []
    repo.close()


def test_recall_estimate(tmp_path):
    repo = DepositRepository(tmp_path / "db.sqlite3")
    for _ in range(3):
        repo.add(Deposit("cam1", DepositStatus.TRUE_POSITIVE, T0, T0, [0, 0, 0.1, 0.1], 0.01, T0))
    repo.add(
        Deposit(
            "cam1",
            DepositStatus.TRUE_POSITIVE,
            T0,
            T0,
            [0, 0, 0.1, 0.1],
            0.01,
            T0,
            note="contrôle croisé du 13/12/2026",
        )
    )
    est = repo.recall_estimate()
    assert est["live"] == 3 and est["missed"] == 1 and est["recall"] == pytest.approx(0.75)
    repo.close()
    assert np  # import utilisé


def test_scheduler_runs_once_at_hour_and_catches_up(tmp_path):
    from depotwatch.app import Application
    from depotwatch.config import AppConfig, CameraConfig

    write_day(tmp_path / "f", minutes=30)
    cfg = AppConfig(
        data_dir=tmp_path / "data",
        crosscheck=CrosscheckConfig(enabled=True, hour=3, source="folder", folder=str(tmp_path / "f"), step_s=120),
        cameras=[CameraConfig(id="cam1", name="Test", url="rtsp://x", zones=ZONES)],
    )
    app = Application(cfg, detector=NullDetector(), sources={"cam1": object()})
    assert app.crosscheck_tick(datetime(2026, 12, 14, 2, 30).astimezone()) == []  # pas encore l'heure
    done = app.crosscheck_tick(datetime(2026, 12, 14, 3, 1).astimezone())
    assert ("2026-12-13", "cam1") in done and len(done) == 3  # veille + rattrapage des deux jours précédents
    assert app.crosscheck_tick(datetime(2026, 12, 14, 3, 30).astimezone()) == []  # une seule fois par nuit
    app.repo.close()


def test_crosscheck_page_and_api(tmp_path):
    from fastapi.testclient import TestClient

    from depotwatch.controllers.web_controller import create_app
    from tests.integration.test_web import make_cfg

    cfg = make_cfg(tmp_path)
    repo = DepositRepository(cfg.db_path)
    repo.add_crosscheck("2026-12-13", "cam1", T0, 576, 3, 2, 1, None, 42.0)
    client = TestClient(base_url="http://localhost", app=create_app(cfg, repo, {}))
    page = client.get("/controle").text
    assert "Contrôle croisé" in page and "2026-12-13" in page and "576" in page
    data = client.get("/api/crosscheck").json()
    assert data["runs"][0]["missed"] == 1 and "recall" in data["estimate"]
    repo.close()


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg absent")
@pytest.mark.parametrize(("encoder", "codec"), [("libx264", "h264"), ("libx265", "hevc")])
def test_first_frame_h264_and_h265(encoder, codec):
    """Certaines caméras enregistrent en H.265 : le format est reconnu au flux, derrière un en-tête de bloc."""
    from depotwatch.crosscheck.sources import first_frame, video_codec

    fmt = "h264" if codec == "h264" else "hevc"
    r = subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=4", "-t", "1", "-c:v", encoder]
        + (["-x265-params", "log-level=none"] if codec == "hevc" else [])
        + ["-f", fmt, "pipe:1"],
        capture_output=True,
    )
    if r.returncode or not r.stdout:
        pytest.skip(f"encodeur {encoder} absent")
    raw = b"\x00" * 40 + r.stdout  # en-tête de bloc avant le flux
    assert video_codec(raw) == codec
    img = first_frame(raw)
    assert img is not None and img.shape[:2] == (240, 320)


@pytest.mark.parametrize(
    "path,server",
    [
        (r"\\192.0.2.20\E$\MediaDatabase\x", "192.0.2.20"),
        ("//192.0.2.20/E$/x", "192.0.2.20"),
        ("/srv/milestone", None),
        ("", None),
        (None, None),
    ],
)
def test_unc_server_and_open_fs(path, server):
    from depotwatch.crosscheck.sources import LocalFS, open_fs, unc_server

    assert unc_server(path) == server
    if server is None and path is not None:
        assert isinstance(open_fs(path, None, None), LocalFS)
