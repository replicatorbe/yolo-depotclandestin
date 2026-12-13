"""Lecture d'un flux RTSP ou d'un fichier vidéo, avec reconnexion et limitation de cadence."""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta

import cv2
import numpy as np

log = logging.getLogger(__name__)

# RTSP sur TCP : plus fiable sur les liaisons radio/MPLS que l'UDP.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|stimeout;10000000")


@dataclass(slots=True)
class Frame:
    image: np.ndarray
    ts: datetime


def redact_url(url: str) -> str:
    """Masque les identifiants d'une URL pour les journaux."""
    from depotwatch.services.snapshot import redact

    return redact(url)


class LiveSource:
    """Lit en continu un flux réseau dans un thread et garde la dernière image.

    Lire en continu évite l'accumulation de retard dans le tampon du décodeur ;
    le consommateur échantillonne à sa propre cadence.
    """

    def __init__(self, url: str, reconnect_delay: float = 5.0):
        self.url = url
        self.reconnect_delay = reconnect_delay
        self._latest: Frame | None = None
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.online = False
        self.last_error: str | None = None
        self.frames_read = 0
        self._retrieve_period = 0.0  # fixé par frames() : on ne convertit pas les images qui seront jetées

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name=f"rtsp-{redact_url(self.url)}", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread:
            self._thread.join(timeout=5)

    def _run(self) -> None:
        while not self._stop.is_set():
            cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
            if not cap.isOpened():
                self.online = False
                self.last_error = "connexion impossible"
                log.warning(
                    "flux %s : connexion impossible, nouvel essai dans %ss", redact_url(self.url), self.reconnect_delay
                )
                self._stop.wait(self.reconnect_delay)
                continue
            log.info("flux %s : connecté", redact_url(self.url))
            self.online, self.last_error = True, None
            last_retrieve = 0.0
            while not self._stop.is_set():
                # grab() lit chaque paquet (le décodeur ne prend pas de retard) ; retrieve() — conversion
                # couleur et copie — seulement à la cadence utile : la plupart des images seraient jetées
                if not cap.grab():
                    self.online = False
                    self.last_error = "flux interrompu"
                    log.warning("flux %s : interrompu", redact_url(self.url))
                    break
                now = time.monotonic()
                if now - last_retrieve < self._retrieve_period:
                    continue
                ok, img = cap.retrieve()
                if not ok or img is None:
                    continue
                last_retrieve = now
                self.frames_read += 1
                with self._cond:
                    self._latest = Frame(img, datetime.now().astimezone())
                    self._cond.notify_all()
            cap.release()
            self._stop.wait(self.reconnect_delay)

    def frames(self, fps: float) -> Iterator[Frame]:
        """Produit les images à la cadence demandée (la plus récente à chaque pas)."""
        period = 1.0 / fps
        self._retrieve_period = period / 2  # deux fois la cadence d'analyse : image toujours fraîche
        last_ts: datetime | None = None
        while not self._stop.is_set():
            t0 = time.monotonic()
            with self._cond:
                self._cond.wait_for(
                    lambda: self._stop.is_set() or (self._latest is not None and self._latest.ts != last_ts),  # noqa: B023
                    timeout=self.reconnect_delay * 2,
                )
                frame = self._latest
            if self._stop.is_set():
                return
            if frame is None or frame.ts == last_ts:
                yield None  # signale l'absence d'image (hors ligne)
                continue
            last_ts = frame.ts
            yield frame
            elapsed = time.monotonic() - t0
            if elapsed < period:
                self._stop.wait(period - elapsed)


class FileSource:
    """Rejeu d'un fichier vidéo à cadence d'analyse donnée.

    Les horodatages sont reconstruits à partir de la position dans la vidéo, ce qui
    permet de rejouer plus vite que le temps réel (`speed=0` : aussi vite que possible).
    """

    def __init__(
        self,
        path: str,
        start: datetime | None = None,
        speed: float = 0.0,
        freeze_s: float = 0.0,
        fps: float | None = None,
    ):
        """`freeze_s` : la dernière image est répétée (objet resté au sol après la fin d'un clip court) ;
        `fps` : cadence réelle de la vidéo si le fichier en annonce une fausse (export de VMS)."""
        self.path = path
        self.start_ts = start or datetime.now().astimezone()
        self.speed = speed
        self.freeze_s = freeze_s
        self.forced_fps = fps
        self.duration_s = 0.0
        self.online = True
        self.last_error: str | None = None
        self.frames_read = 0
        self._stop = threading.Event()

    def start(self) -> None:  # interface commune avec LiveSource
        pass

    def stop(self) -> None:
        self._stop.set()

    def frames(self, fps: float) -> Iterator[Frame]:
        cap = cv2.VideoCapture(self.path)
        if not cap.isOpened():
            self.online = False
            self.last_error = f"fichier illisible : {self.path}"
            raise FileNotFoundError(self.last_error)
        src_fps = self.forced_fps or cap.get(cv2.CAP_PROP_FPS) or 25.0
        step = max(1, round(src_fps / fps))
        idx = 0
        last: tuple[np.ndarray, float] | None = None
        t_wall = time.monotonic()
        try:
            while not self._stop.is_set():
                ok, img = cap.read()
                if not ok:
                    break
                if idx % step == 0:
                    video_s = idx / src_fps
                    self.frames_read += 1
                    if self.speed > 0:
                        wait = video_s / self.speed - (time.monotonic() - t_wall)
                        if wait > 0:
                            self._stop.wait(wait)
                    yield Frame(img, self.start_ts + timedelta(seconds=video_s))
                    last = (img, video_s)
                idx += 1
            self.duration_s = idx / src_fps
            if self.freeze_s > 0 and last is not None and not self._stop.is_set():
                img, t0 = last
                for k in range(1, int(self.freeze_s * fps) + 1):
                    self.frames_read += 1
                    yield Frame(img, self.start_ts + timedelta(seconds=t0 + k / fps))
                self.duration_s += self.freeze_s
        finally:
            cap.release()
            self.online = False
