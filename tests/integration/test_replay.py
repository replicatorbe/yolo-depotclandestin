"""Rejeu d'une vidéo synthétique dans le pipeline complet (sans YOLO)."""

from datetime import datetime

import cv2

from depotwatch.app import Application
from depotwatch.config import AppConfig, CameraConfig, RulesConfig, ZoneConfig
from depotwatch.models.domain import DepositStatus
from depotwatch.services.detector import NullDetector
from depotwatch.services.video_source import FileSource
from tests.conftest import H, W, background, with_rect

FPS = 4


def write_video(path, segments):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    assert writer.isOpened()
    for frame, seconds in segments:
        for _ in range(int(seconds * FPS)):
            writer.write(frame)
    writer.release()


def make_config(tmp_path) -> AppConfig:
    return AppConfig(
        data_dir=tmp_path / "data",
        cameras=[
            CameraConfig(
                id="cam1",
                name="Test",
                url="rtsp://example.invalid/stream",
                analysis_fps=2,
                zones=[ZoneConfig(kind="watch", points=[(0.05, 0.4), (0.95, 0.4), (0.95, 0.95), (0.05, 0.95)])],
                rules=RulesConfig(
                    static_seconds=30,
                    calm_seconds=2,
                    warmup_seconds=2,
                    clear_seconds=10,
                    analysis_width=640,
                    buffer_minutes=5,
                ),
            )
        ],
    )


def test_replay_creates_deposit_with_evidence_then_removed(tmp_path):
    bg = background()
    dirty = with_rect(bg, (100, 220, 170, 290), 235)
    video = tmp_path / "scene.mp4"
    write_video(video, [(bg, 10), (dirty, 45), (bg, 20)])

    cfg = make_config(tmp_path)
    source = FileSource(str(video), start=datetime(2026, 1, 1, 22, 0).astimezone())
    app = Application(cfg, detector=NullDetector(), sources={"cam1": source})
    app.cameras["cam1"].run()

    deposits = app.repo.list()
    assert len(deposits) == 1
    dep = deposits[0]
    assert dep.status == DepositStatus.REMOVED
    for rel in (dep.before_path, dep.after_path, dep.annotated_path):
        assert rel and (cfg.evidence_dir / rel).is_file()
    assert dep.clip_path and (cfg.evidence_dir / dep.clip_path).stat().st_size > 0
    x1, y1, x2, y2 = dep.bbox
    assert abs(x1 - 100 / W) < 0.03 and abs(y2 - 290 / H) < 0.03
    app.repo.close()
