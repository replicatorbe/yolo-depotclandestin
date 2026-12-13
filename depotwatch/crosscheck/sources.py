"""Sources d'images pour le contrôle croisé (lecture seule des enregistrements du VMS).

- `FolderFrames` : dossier d'images horodatées `AAAA-MM-JJ_HH-MM-SS.jpg` (export de n'importe quel VMS).
- `MilestoneFrames` : blocs d'enregistrement Milestone (`…/<périphérique>_LOCAL_<date>/<piste>/blockN.blk`).
  Chaque bloc commence par un horodatage FILETIME (8 octets) puis le flux H.264 brut ; on lit l'en-tête et
  une image clé, sans rien écrire. Le stockage peut être local ou partagé en SMB (smbprotocol, optionnel).
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import struct
import subprocess
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from depotwatch.datasets.timelapse import load_frames

log = logging.getLogger(__name__)
EPOCH = datetime(1601, 1, 1, tzinfo=UTC)
HEAD_BYTES = 1_400_000  # assez pour une image clé 4K en tête de bloc
BLOCK = re.compile(r"block(\d+)\.blk$")
TABLE_TS = re.compile(r"_LOCAL_(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})")


class FolderFrames:
    def __init__(self, folder: str | Path):
        self.folder = Path(folder)

    def frames(self, start: datetime, end: datetime) -> Iterator[tuple[datetime, np.ndarray]]:
        for ts, path in load_frames(self.folder):
            if start <= ts <= end:
                img = cv2.imread(str(path))
                if img is not None:
                    yield ts, img


class LocalFS:
    def listdir(self, path: str) -> list[str]:
        return os.listdir(path)

    def read_head(self, path: str, n: int) -> bytes:
        with open(path, "rb") as f:
            return f.read(n)

    def join(self, *parts: str) -> str:
        return os.path.join(*parts)


class SmbFS:
    """Partage SMB en lecture seule (smbprotocol). Les identifiants ne sont jamais journalisés."""

    def __init__(self, server: str, username: str | None, password: str | None):
        import smbclient

        self._smb = smbclient
        smbclient.register_session(server, username=username, password=password)

    def listdir(self, path: str) -> list[str]:
        return self._smb.listdir(path)

    def read_head(self, path: str, n: int) -> bytes:
        with self._smb.open_file(path, mode="rb") as f:
            chunks, size = [], 0
            while size < n:  # par petits morceaux : le serveur limite les « crédits » SMB par requête
                data = f.read(min(262_144, n - size))
                if not data:
                    break
                chunks.append(data)
                size += len(data)
            return b"".join(chunks)

    def join(self, *parts: str) -> str:
        return "\\".join(p.rstrip("\\") for p in parts)


def filetime(head: bytes) -> datetime | None:
    if len(head) < 8:
        return None
    (value,) = struct.unpack("<q", head[:8])
    try:
        ts = EPOCH + timedelta(microseconds=value / 10)
    except (OverflowError, ValueError):
        return None
    return ts.astimezone() if 2000 <= ts.year <= 2100 else None


def first_frame(h264: bytes) -> np.ndarray | None:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise FileNotFoundError("ffmpeg introuvable")
    r = subprocess.run(
        [
            exe,
            "-v",
            "quiet",
            "-f",
            "h264",
            "-i",
            "pipe:0",
            "-frames:v",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "mjpeg",
            "pipe:1",
        ],
        input=h264,
        capture_output=True,
        timeout=60,
    )
    if not r.stdout:
        return None
    return cv2.imdecode(np.frombuffer(r.stdout, np.uint8), cv2.IMREAD_COLOR)


class MilestoneFrames:
    def __init__(self, root: str, device: str, track: str, step_s: float = 150, fs=None, max_width: int = 1280):
        self.root, self.device, self.track, self.step_s = root, device, track, step_s
        self.fs = fs or LocalFS()
        self.max_width = max_width

    @staticmethod
    def _overlaps(table: str, start: datetime, end: datetime) -> bool:
        """Le nom d'une table horaire porte son heure de fin (heure locale) : on évite de lister les autres."""
        m = TABLE_TS.search(table)
        if not m:
            return True
        try:
            t_end = datetime.strptime(m.group(1), "%Y-%m-%d_%H-%M-%S").astimezone()
        except ValueError:
            return True
        return start - timedelta(hours=2) <= t_end <= end + timedelta(hours=3)

    def frames(self, start: datetime, end: datetime) -> Iterator[tuple[datetime, np.ndarray]]:
        prefix = f"{self.device}_LOCAL_"
        tables = sorted(t for t in self.fs.listdir(self.root) if t.startswith(prefix) and self._overlaps(t, start, end))
        last: datetime | None = None
        for table in tables:
            folder = self.fs.join(self.root, table, self.track)
            try:
                names = [n for n in self.fs.listdir(folder) if BLOCK.search(n)]
            except OSError as exc:
                log.debug("table illisible %s : %s", table, type(exc).__name__)
                continue
            for name in sorted(names, key=lambda n: int(BLOCK.search(n).group(1))):
                path = self.fs.join(folder, name)
                try:
                    head = self.fs.read_head(path, 8)
                except OSError:
                    continue
                ts = filetime(head)
                if ts is None or not start <= ts <= end:
                    continue
                if last is not None and (ts - last).total_seconds() < self.step_s:
                    continue
                try:
                    data = self.fs.read_head(path, HEAD_BYTES)
                except OSError:
                    continue
                img = first_frame(data[8:])
                if img is None:
                    continue
                h, w = img.shape[:2]
                if w > self.max_width:
                    img = cv2.resize(img, (self.max_width, int(h * self.max_width / w)), interpolation=cv2.INTER_AREA)
                last = ts
                yield ts, img


def build_source(cfg, camera_id: str):
    """Source configurée pour une caméra (None si non configurée)."""
    if cfg.source == "folder":
        return FolderFrames(cfg.folder) if cfg.folder else None
    m = cfg.milestone
    dev = m.devices.get(camera_id)
    if not m.root or not dev:
        return None
    fs = LocalFS()
    if m.root.startswith("\\\\"):  # chemin UNC \\serveur\\partage…
        server = m.root.lstrip("\\").split("\\")[0]
        fs = SmbFS(server, m.username, m.password)
    return MilestoneFrames(m.root, dev["device"], dev["track"], cfg.step_s, fs)
