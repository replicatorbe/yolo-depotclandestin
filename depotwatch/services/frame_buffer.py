"""Tampon circulaire d'images compressées (pour les preuves et la séquence du passage)."""

from __future__ import annotations

import bisect
import threading
from collections import deque
from datetime import datetime, timedelta

import cv2
import numpy as np

from depotwatch.services.images import decode_jpeg


class FrameBuffer:
    def __init__(self, minutes: float, fps: float, jpeg_quality: int = 72, max_width: int = 1280):
        self._max_age = timedelta(minutes=minutes)
        self._period = timedelta(seconds=1.0 / fps)
        self._quality = jpeg_quality
        self._max_width = max_width
        self._items: deque[tuple[datetime, bytes]] = deque()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._items)

    def push(self, image: np.ndarray, ts: datetime) -> bool:
        """Ajoute l'image si l'intervalle minimal est écoulé. Retourne True si ajoutée."""
        with self._lock:
            if self._items and ts - self._items[-1][0] < self._period:
                return False
        h, w = image.shape[:2]
        if w > self._max_width:
            image = cv2.resize(image, (self._max_width, int(h * self._max_width / w)))
        ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, self._quality])
        if not ok:
            return False
        with self._lock:
            self._items.append((ts, buf.tobytes()))
            while self._items and ts - self._items[0][0] > self._max_age:
                self._items.popleft()
        return True

    def _snapshot(self) -> list[tuple[datetime, bytes]]:
        with self._lock:
            return list(self._items)

    def range(self, start: datetime, end: datetime) -> list[tuple[datetime, bytes]]:
        return [(t, b) for t, b in self._snapshot() if start <= t <= end]

    def at_or_before(self, ts: datetime) -> tuple[datetime, bytes] | None:
        items = self._snapshot()
        keys = [t for t, _ in items]
        i = bisect.bisect_right(keys, ts)
        return items[i - 1] if i else None

    @staticmethod
    def decode(data: bytes) -> np.ndarray | None:
        return decode_jpeg(data)
