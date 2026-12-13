"""Juge « dépôt / pas dépôt » : classifieur appliqué à la région suspecte au moment de confirmer.

Il répond à la question exacte du système (« cette région est-elle un dépôt ? ») et a appris
ce qui n'en est pas un : ombre, herbe, poubelle publique, bulle, gravier… Entraîné par
scripts/experiment.py sur des régions découpées comme en production (classification_region).
"""

from __future__ import annotations

import logging
import threading
from typing import Protocol

import numpy as np

from depotwatch.models.domain import BBox
from depotwatch.services.detector import classification_region

log = logging.getLogger(__name__)
POSITIVE = "depot"


class JudgeProtocol(Protocol):
    def prob(self, frame: np.ndarray, bbox: BBox) -> float | None: ...


class NullJudge:
    def prob(self, frame: np.ndarray, bbox: BBox) -> float | None:
        return None


class Judge:
    def __init__(self, model: str, device: str = "cpu"):
        from ultralytics import YOLO  # import tardif : lourd

        self._model = YOLO(model)
        self._device = device
        self._lock = threading.Lock()
        names = self._model.names
        self._pos = next((i for i, n in names.items() if n == POSITIVE), None)
        if self._pos is None:
            raise ValueError(f"le modèle {model} n'a pas de classe « {POSITIVE} » : {names}")
        log.info("juge chargé : %s", model)

    def prob_crop(self, crop: np.ndarray) -> float:
        with self._lock:
            r = self._model.predict(crop, device=self._device, verbose=False)[0]
        return float(r.probs.data[self._pos])

    def prob(self, frame: np.ndarray, bbox: BBox) -> float | None:
        h, w = frame.shape[:2]
        reg = classification_region(bbox, w, h)
        crop = frame[reg.y1 : reg.y2, reg.x1 : reg.x2]
        return self.prob_crop(crop) if crop.size else None
