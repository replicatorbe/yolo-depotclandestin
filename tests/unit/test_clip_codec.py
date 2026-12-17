"""Séquence du passage lisible dans le navigateur : H.264 même quand OpenCV n'a pas cet encodeur."""

from __future__ import annotations

import shutil
import subprocess
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pytest

from depotwatch.services import evidence
from depotwatch.services.evidence import EvidenceStore, to_browser_h264

needs_ffmpeg = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="ffmpeg absent")


def _codec(path: Path) -> str:
    out = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v",
            "-show_entries",
            "stream=codec_name",
            "-of",
            "csv=p=0",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout.strip()


def _frames(n: int = 6) -> list[tuple[datetime, bytes]]:
    t0 = datetime(2026, 1, 1, 12, 0, 0)
    out = []
    for i in range(n):
        img = np.full((120, 160, 3), 40, np.uint8)
        cv2.rectangle(img, (10 + 10 * i, 30), (50 + 10 * i, 80), (0, 200, 0), -1)
        out.append((t0 + timedelta(seconds=i), cv2.imencode(".jpg", img)[1].tobytes()))
    return out


def _mpeg4_clip(path: Path) -> Path:
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 4.0, (160, 120))
    assert w.isOpened()
    for _, data in _frames():
        w.write(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR))
    w.release()
    return path


@needs_ffmpeg
def test_mpeg4_clip_is_reencoded_to_h264(tmp_path):
    clip = _mpeg4_clip(tmp_path / "sequence.mp4")
    assert _codec(clip) == "mpeg4"
    assert to_browser_h264(clip)
    assert _codec(clip) == "h264"
    assert not list(tmp_path.glob("*.tmp.mp4"))


def test_without_ffmpeg_the_clip_is_kept(tmp_path, monkeypatch):
    clip = _mpeg4_clip(tmp_path / "sequence.mp4")
    before = clip.read_bytes()
    monkeypatch.setattr(evidence.shutil, "which", lambda _name: None)
    assert not to_browser_h264(clip)
    assert clip.read_bytes() == before


def test_failed_reencoding_keeps_the_original(tmp_path, monkeypatch):
    clip = _mpeg4_clip(tmp_path / "sequence.mp4")
    before = clip.read_bytes()
    failing = shutil.which("false") or "/usr/bin/false"
    monkeypatch.setattr(evidence.shutil, "which", lambda _name: failing)
    assert not to_browser_h264(clip)
    assert clip.read_bytes() == before
    assert not list(tmp_path.glob("*.tmp.mp4"))


@needs_ffmpeg
def test_save_clip_falls_back_to_h264_when_opencv_lacks_it(tmp_path, monkeypatch):
    real = cv2.VideoWriter

    def no_avc1(path, fourcc, fps, size):  # roue OpenCV Linux : pas d'encodeur H.264
        if fourcc == cv2.VideoWriter_fourcc(*"avc1"):
            return real()
        return real(path, fourcc, fps, size)

    monkeypatch.setattr(evidence.cv2, "VideoWriter", no_avc1)
    store = EvidenceStore(tmp_path)
    folder = store.folder_for("cam1", datetime(2026, 1, 1, 12, 0, 0))
    rel = store.save_clip(folder, _frames(), fps=1.0)
    assert rel is not None
    assert _codec(tmp_path / rel) == "h264"


@needs_ffmpeg
def test_save_clip_with_native_h264_is_not_reencoded(tmp_path, monkeypatch):
    if not cv2.VideoWriter(str(tmp_path / "probe.mp4"), cv2.VideoWriter_fourcc(*"avc1"), 4.0, (160, 120)).isOpened():
        pytest.skip("OpenCV sans encodeur H.264 ici")
    calls = []
    monkeypatch.setattr(evidence, "to_browser_h264", lambda p: calls.append(p) or True)
    store = EvidenceStore(tmp_path)
    rel = store.save_clip(store.folder_for("cam1", datetime(2026, 1, 1, 12, 0, 0)), _frames(), fps=1.0)
    assert rel is not None and not calls
