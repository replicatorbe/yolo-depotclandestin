"""Qualité d'image : détecte une caméra voilée (buée), éblouie ou aveugle.

On mesure, sur une image réduite :
- la netteté (variance du Laplacien) ;
- le contraste (écart-type) ;
- la part de pixels saturés et de pixels noirs.

Netteté et contraste sont comparés à une référence apprise en conditions normales. Il y a une
référence par mode : « clair » (jour) et « sombre » (nuit, infrarouge), car une image de nuit
est naturellement moins contrastée sans être dégradée. Une hystérésis évite de réagir aux
perturbations brèves.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import cv2
import numpy as np

from depotwatch.config import RulesConfig

WIDTH = 320
DARK_MEAN = 70.0
SHARPNESS_RATIO = 0.35
CONTRAST_RATIO = 0.35
SATURATED_MAX = 0.25
BLACK_MAX = 0.95
ALPHA = 0.01


@dataclass(slots=True)
class QualityStatus:
    degraded: bool
    event: str | None = None  # « degraded » | « restored » au changement d'état
    reason: str | None = None
    sharpness: float = 0.0
    contrast: float = 0.0


@dataclass(slots=True)
class _Baseline:
    sharpness: float = 0.0
    contrast: float = 0.0
    samples: float = 0.0  # secondes d'apprentissage cumulées


class QualityMonitor:
    def __init__(self, rules: RulesConfig):
        self.rules = rules
        self.degraded = False
        self.reason: str | None = None
        self._base = {"clair": _Baseline(), "sombre": _Baseline()}
        self._since: datetime | None = None  # début de l'état contraire à l'état courant
        self._last: datetime | None = None

    @staticmethod
    def measure(gray: np.ndarray) -> tuple[float, float, float, float, float]:
        h, w = gray.shape[:2]
        small = cv2.resize(gray, (WIDTH, max(1, round(h * WIDTH / w))), interpolation=cv2.INTER_AREA)
        small = small.astype(np.float32)
        sharp = float(cv2.Laplacian(small, cv2.CV_32F).var())
        return sharp, float(small.std()), float(small.mean()), float((small > 250).mean()), float((small < 8).mean())

    def _judge(self, base: _Baseline, sharp: float, contrast: float, sat: float, black: float) -> str | None:
        if black > BLACK_MAX:
            return "image noire"
        if sat > SATURATED_MAX:
            return "éblouissement"
        if base.samples < self.rules.quality_learn_s:
            return None  # référence pas encore apprise : pas de jugement de netteté
        if sharp < SHARPNESS_RATIO * base.sharpness:
            return "image floue ou voilée"
        if contrast < CONTRAST_RATIO * base.contrast:
            return "contraste très faible"
        return None

    def update(self, gray: np.ndarray, ts: datetime) -> QualityStatus:
        dt = min(max((ts - self._last).total_seconds(), 0.0), 10.0) if self._last else 0.0
        self._last = ts
        sharp, contrast, mean, sat, black = self.measure(gray)
        base = self._base["sombre" if mean < DARK_MEAN else "clair"]
        reason = self._judge(base, sharp, contrast, sat, black)
        bad = reason is not None

        event = None
        if bad == self.degraded:
            self._since = None
        else:
            self._since = self._since or ts
            if (ts - self._since).total_seconds() >= self.rules.degraded_seconds:
                self.degraded, self._since = bad, None
                event = "degraded" if bad else "restored"
        if bad:
            self.reason = reason
        if not bad and not self.degraded:  # apprentissage en conditions normales seulement
            if base.samples == 0:
                base.sharpness, base.contrast = sharp, contrast
            else:
                base.sharpness += ALPHA * (sharp - base.sharpness)
                base.contrast += ALPHA * (contrast - base.contrast)
            base.samples += dt
        return QualityStatus(self.degraded, event, self.reason if self.degraded else None, sharp, contrast)
