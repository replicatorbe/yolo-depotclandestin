"""Juge « dépôt / pas dépôt » : classifieur appliqué à la région suspecte au moment de confirmer.

Il répond à la question exacte du système (« cette région est-elle un dépôt ? ») et a appris
ce qui n'en est pas un : ombre, herbe, poubelle publique, bulle, gravier… Entraîné par
scripts/experiment.py sur des régions découpées comme en production (classification_region).
"""

from __future__ import annotations

import logging
import threading
from typing import Protocol

import cv2
import numpy as np

from depotwatch.models.domain import BBox
from depotwatch.services.detector import classification_region

log = logging.getLogger(__name__)
POSITIVE = "depot"
PAIR_SIZE = 224


def _gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def make_pair(before: np.ndarray, after: np.ndarray, size: int = PAIR_SIZE) -> np.ndarray:
    """Entrée « paire » du juge : couches [avant, après, |différence|] (niveaux de gris).

    L'éclairage de l'après est accordé à l'avant sur le pourtour de la région (sol voisin), pour que
    la différence ne garde que ce qui est apparu ou a disparu. Même fonction à l'entraînement et en production.
    """
    b = cv2.resize(_gray(before), (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    a = cv2.resize(_gray(after), (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    ring = np.ones((size, size), bool)
    k = max(1, size // 7)
    ring[k:-k, k:-k] = False
    sb, sa = float(b[ring].std()), float(a[ring].std())
    gain = float(np.clip(sb / sa, 0.5, 2.0)) if sa > 2 and sb > 2 else 1.0
    a_n = (a - a[ring].mean()) * gain + b[ring].mean()
    diff = np.clip(np.abs(a_n - b) * 2, 0, 255)
    return np.dstack([b, np.clip(a_n, 0, 255), diff]).astype(np.uint8)


class JudgeProtocol(Protocol):
    def prob(self, frame: np.ndarray, bbox: BBox) -> float | None: ...


class NullJudge:
    def prob(self, frame: np.ndarray, bbox: BBox) -> float | None:
        return None


class Judge:
    def __init__(self, model: str, device: str = "cpu", mode: str = "single", tta: bool = False):
        from ultralytics import YOLO  # import tardif : lourd

        self._model = YOLO(model)
        self._device = device
        self.mode, self.tta = mode, tta
        self._lock = threading.Lock()
        names = self._model.names
        self._pos = next((i for i, n in names.items() if n == POSITIVE), None)
        if self._pos is None:
            raise ValueError(f"le modèle {model} n'a pas de classe « {POSITIVE} » : {names}")
        log.info("juge chargé : %s", model)

    def _predict_one(self, crop: np.ndarray) -> float:
        with self._lock:
            r = self._model.predict(crop, device=self._device, verbose=False)[0]
        return float(r.probs.data[self._pos])

    def prob_crop(self, crop: np.ndarray) -> float:
        """Région déjà découpée (ou paire déjà fabriquée). TTA : moyenne avec le miroir."""
        if not self.tta:
            return self._predict_one(crop)
        return (self._predict_one(crop) + self._predict_one(cv2.flip(crop, 1))) / 2

    def prob(self, frame: np.ndarray, bbox: BBox) -> float | None:
        h, w = frame.shape[:2]
        reg = classification_region(bbox, w, h)
        crop = frame[reg.y1 : reg.y2, reg.x1 : reg.x2]
        if not crop.size:
            return None
        if not self.tta:
            return self._predict_one(crop)
        # TTA : région, miroir, marge élargie (×1,3) et resserrée (×0,8)
        scores = [self._predict_one(crop), self._predict_one(cv2.flip(crop, 1))]
        base = max(16, bbox.width // 2)
        for k in (1.3, 0.8):
            r = bbox.expand(max(4, int(base * k)), w, h)
            c = frame[r.y1 : r.y2, r.x1 : r.x2]
            if c.size:
                scores.append(self._predict_one(c))
        return float(sum(scores) / len(scores))

    def prob_pair(self, before: np.ndarray, after: np.ndarray, bbox: BBox) -> float | None:
        """Mode « paire » : avant et après de la même région (mêmes dimensions d'image)."""
        h, w = after.shape[:2]
        if before.shape[:2] != (h, w):
            before = cv2.resize(before, (w, h))
        reg = classification_region(bbox, w, h)
        b, a = before[reg.y1 : reg.y2, reg.x1 : reg.x2], after[reg.y1 : reg.y2, reg.x1 : reg.x2]
        if not b.size or not a.size:
            return None
        return self.prob_crop(make_pair(b, a))
