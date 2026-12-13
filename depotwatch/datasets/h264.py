"""Conversion d'enregistrements H.264 bruts (exports de VMS) en vidéos lisibles à la bonne cadence.

Beaucoup de VMS stockent le flux H.264 brut, sans conteneur ni cadence fiable. On décode avec
ffmpeg, on compte les images réellement décodées, puis on ré-horodate à la cadence réelle, donnée
ou calculée à partir des heures de début et de fin.
"""

from __future__ import annotations

import shutil
import struct
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

FILETIME_EPOCH = datetime(1601, 1, 1, tzinfo=UTC)


@dataclass(slots=True)
class ConvertResult:
    path: Path
    frames: int
    fps: float

    @property
    def duration_s(self) -> float:
        return self.frames / self.fps if self.fps else 0.0


def filetime_start(path: Path) -> datetime | None:
    """Horodatage FILETIME Windows en tête de fichier (certains VMS), s'il est plausible."""
    with open(path, "rb") as f:
        head = f.read(8)
    if len(head) < 8:
        return None
    (value,) = struct.unpack("<q", head)
    try:
        ts = FILETIME_EPOCH + timedelta(microseconds=value / 10)
    except (OverflowError, ValueError):
        return None
    return ts if 2000 <= ts.year <= 2100 else None


def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise FileNotFoundError("ffmpeg introuvable (apt install ffmpeg / brew install ffmpeg)")
    return exe


def count_frames(raw: Path) -> int:
    probe = shutil.which("ffprobe") or "ffprobe"
    out = subprocess.run(
        [
            probe,
            "-v",
            "error",
            "-f",
            "h264",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_read_frames",
            "-of",
            "csv=p=0",
            str(raw),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return int(out.split()[0]) if out else 0


def convert(
    paths: list[Path],
    out: Path,
    fps: float | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
    max_height: int = 720,
) -> ConvertResult:
    if fps is None and (start is None or end is None):
        raise ValueError("indiquer la cadence réelle (fps) ou les heures de début et de fin")
    with tempfile.TemporaryDirectory(prefix="depotwatch-h264-") as tmp:
        raw = Path(tmp) / "all.h264"
        with open(raw, "wb") as dst:
            for p in paths:
                with open(p, "rb") as src:
                    shutil.copyfileobj(src, dst)
        frames = count_frames(raw)
        if frames == 0:
            raise ValueError("aucune image décodable")
        if fps is None:
            fps = frames / max(1e-6, (end - start).total_seconds())
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                _ffmpeg(),
                "-v",
                "error",
                "-y",
                "-f",
                "h264",
                "-i",
                str(raw),
                "-vf",
                f"setpts=N/({fps:.6f}*TB),scale=-2:'min({max_height},ih)'",
                "-r",
                f"{fps:.6f}",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "23",
                "-pix_fmt",
                "yuv420p",
                str(out),
            ],
            check=True,
        )
    return ConvertResult(out, frames, fps)
