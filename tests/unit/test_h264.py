import shutil
import struct
import subprocess
from datetime import UTC, datetime

import pytest

from depotwatch.datasets.h264 import convert, filetime_start

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg absent")


def make_h264(path, seconds, fps=4):
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=size=320x240:rate={fps}",
            "-t",
            str(seconds),
            "-c:v",
            "libx264",
            "-f",
            "h264",
            str(path),
        ],
        check=True,
    )


def test_convert_uses_real_frame_rate(tmp_path):
    raw = tmp_path / "a.h264"
    make_h264(raw, 10, fps=4)  # 40 images
    out = convert([raw], tmp_path / "a.mp4", fps=2)  # en réalité 2 i/s : 20 s
    assert 19 <= out.duration_s <= 21 and out.frames == 40


def test_convert_from_start_end(tmp_path):
    raw = tmp_path / "b.h264"
    make_h264(raw, 5, fps=4)  # 20 images sur 40 s réelles → 0,5 i/s
    t0 = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    t1 = datetime(2026, 1, 1, 12, 0, 40, tzinfo=UTC)
    out = convert([raw], tmp_path / "b.mp4", start=t0, end=t1)
    assert abs(out.fps - 0.5) < 0.05


def test_filetime_header(tmp_path):
    ts = datetime(2026, 12, 12, 22, 40, 10, tzinfo=UTC)
    ft = int((ts - datetime(1601, 1, 1, tzinfo=UTC)).total_seconds() * 10_000_000)
    p = tmp_path / "block0.blk"
    p.write_bytes(struct.pack("<q", ft) + b"\x00" * 16)
    assert filetime_start(p) == ts
    (tmp_path / "x.h264").write_bytes(b"\x00\x00\x00\x01gabc")
    assert filetime_start(tmp_path / "x.h264") is None
