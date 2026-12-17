"""Écriture des preuves d'un dépôt (images et courte séquence)."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from depotwatch.services.frame_buffer import FrameBuffer

log = logging.getLogger(__name__)


def to_browser_h264(path: Path) -> bool:
    """Réencode une séquence en H.264 lisible par les navigateurs (ffmpeg système, s'il existe).

    Les roues OpenCV pour Linux n'ont souvent pas d'encodeur H.264 : elles se rabattent sur
    MPEG-4 part 2, que les navigateurs ne lisent pas. Le fichier n'est remplacé qu'en cas de réussite.
    """
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return False
    tmp = path.with_name(path.stem + ".h264.tmp.mp4")
    cmd = [ffmpeg, "-y", "-v", "error", "-i", str(path), "-an", "-c:v", "libx264", "-preset", "veryfast"]
    cmd += ["-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)]
    try:
        done = subprocess.run(cmd, capture_output=True, timeout=300, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        log.warning("réencodage H.264 de la séquence impossible : %s", exc)
        tmp.unlink(missing_ok=True)
        return False
    if done.returncode != 0 or not tmp.exists() or tmp.stat().st_size == 0:
        log.warning("réencodage H.264 de la séquence en échec : %s", done.stderr.decode(errors="replace")[-300:])
        tmp.unlink(missing_ok=True)
        return False
    os.replace(tmp, path)
    return True


class EvidenceStore:
    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def folder_for(self, camera_id: str, ts: datetime) -> Path:
        """Dossier propre au dépôt : plusieurs dépôts apparus la même seconde ne s'écrasent pas."""
        base = self.root / camera_id / ts.strftime("%Y-%m-%d")
        name, n = ts.strftime("%H%M%S"), 1
        folder = base / name
        while folder.exists() and any(folder.iterdir()):
            n += 1
            folder = base / f"{name}_{n}"
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def rel(self, path: Path) -> str:
        return path.relative_to(self.root).as_posix()

    def save_jpeg(self, folder: Path, name: str, image: np.ndarray) -> str:
        path = folder / name
        cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 88])
        return self.rel(path)

    def save_jpeg_bytes(self, folder: Path, name: str, data: bytes) -> str:
        path = folder / name
        path.write_bytes(data)
        return self.rel(path)

    def save_clip(self, folder: Path, frames: list[tuple[datetime, bytes]], fps: float) -> str | None:
        """Assemble une séquence MP4 à partir d'images du tampon."""
        if len(frames) < 2:
            return None
        first = FrameBuffer.decode(frames[0][1])
        h, w = first.shape[:2]
        path = folder / "sequence.mp4"
        writer, used = None, None
        for fourcc in ("avc1", "mp4v"):
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), max(1.0, fps * 4), (w, h))
            if writer.isOpened():
                used = fourcc
                break
            writer.release()
            writer = None
        if writer is None:
            log.warning("impossible d'écrire la séquence vidéo")
            return None
        try:
            for ts, data in frames:
                img = FrameBuffer.decode(data)
                if img.shape[:2] != (h, w):
                    img = cv2.resize(img, (w, h))
                cv2.putText(
                    img,
                    ts.strftime("%d/%m/%Y %H:%M:%S"),
                    (10, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                writer.write(img)
        finally:
            writer.release()
        if used != "avc1" and not to_browser_h264(path):
            log.warning("séquence enregistrée en MPEG-4 : téléchargeable, mais pas lisible dans le navigateur")
        return self.rel(path)

    def delete_folder_of(self, rel_path: str | None) -> None:
        if not rel_path:
            return
        folder = (self.root / rel_path).parent
        if self.root not in folder.resolve().parents:
            return
        for f in folder.glob("*"):
            f.unlink(missing_ok=True)
        try:
            folder.rmdir()
        except OSError:
            pass
