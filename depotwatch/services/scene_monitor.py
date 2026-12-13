"""Référence de scène et détection des régions apparues dans la zone surveillée.

Travaille en niveaux de gris, à une résolution d'analyse réduite. Ne prend aucune
décision « dépôt » : il fournit les régions changées ; la décision est dans
`deposit_engine`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from depotwatch.config import RulesConfig, ZoneConfig
from depotwatch.models.domain import BBox
from depotwatch.models.geometry import build_masks, expanded_mask


@dataclass(slots=True)
class ChangeResult:
    blobs: list[BBox] = field(default_factory=list)
    changed_ratio: float = 0.0
    global_change: bool = False


class SceneMonitor:
    def __init__(self, zones: list[ZoneConfig], rules: RulesConfig, frame_width: int, frame_height: int):
        self.rules = rules
        self.frame_size = (frame_width, frame_height)
        aw = min(rules.analysis_width, frame_width)
        ah = round(frame_height * aw / frame_width)
        self.size = (aw, ah)
        self.sx = aw / frame_width
        self.sy = ah / frame_height
        self.mask, self.watch_mask = build_masks(zones, aw, ah)
        self.actor_mask = expanded_mask(self.watch_mask, rules.actor_margin_ratio)
        self.zone_area = max(1, int(np.count_nonzero(self.mask)))
        self.min_blob_area = max(16, int(rules.min_area_ratio * self.zone_area))
        self.reference: np.ndarray | None = None
        self._open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

    # -- conversions ----------------------------------------------------------
    def to_analysis(self, bbox: BBox) -> BBox:
        return bbox.scale(self.sx, self.sy)

    def to_frame(self, bbox: BBox) -> BBox:
        return bbox.scale(1 / self.sx, 1 / self.sy)

    def preprocess(self, frame: np.ndarray) -> np.ndarray:
        img = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        return cv2.GaussianBlur(gray, (5, 5), 0).astype(np.float32)

    # -- référence ------------------------------------------------------------
    @property
    def has_reference(self) -> bool:
        return self.reference is not None

    def set_reference(self, gray: np.ndarray) -> None:
        self.reference = gray.copy()

    def blend_reference(self, gray: np.ndarray, alpha: float, protect: list[BBox] | None = None) -> None:
        """Mise à jour lente de la référence, sauf dans les régions protégées."""
        if self.reference is None:
            self.set_reference(gray)
            return
        if not protect:
            cv2.accumulateWeighted(gray, self.reference, alpha)
            return
        update = np.full(gray.shape, 255, dtype=np.uint8)
        for b in protect:
            update[b.y1 : b.y2, b.x1 : b.x2] = 0
        cv2.accumulateWeighted(gray, self.reference, alpha, mask=update)

    def absorb(self, gray: np.ndarray, bbox: BBox) -> None:
        """Intègre immédiatement une région à la référence (fausse alerte, objet enlevé)."""
        if self.reference is None:
            return
        b = bbox.expand(4, self.size[0], self.size[1])
        self.reference[b.y1 : b.y2, b.x1 : b.x2] = gray[b.y1 : b.y2, b.x1 : b.x2]

    # -- différences ----------------------------------------------------------
    def foreground(self, gray: np.ndarray, ignore: list[BBox] | None = None) -> np.ndarray:
        assert self.reference is not None
        diff = cv2.absdiff(gray, self.reference)
        fg = (diff > self.rules.diff_threshold).astype(np.uint8) * 255
        fg = cv2.bitwise_and(fg, self.mask)
        for b in ignore or []:
            fg[b.y1 : b.y2, b.x1 : b.x2] = 0
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self._open_k)
        return cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self._close_k)

    def changed_ratio(self, gray: np.ndarray) -> float:
        """Part de la zone qui diffère de la référence (sans filtrage morphologique)."""
        assert self.reference is not None
        fg = (cv2.absdiff(gray, self.reference) > self.rules.diff_threshold).astype(np.uint8)
        return float(np.count_nonzero(fg & (self.mask > 0))) / self.zone_area

    def detect_changes(self, gray: np.ndarray, ignore: list[BBox] | None = None) -> ChangeResult:
        fg = self.foreground(gray, ignore)
        ratio = float(np.count_nonzero(fg)) / self.zone_area
        if ratio > self.rules.global_change_ratio:
            return ChangeResult([], ratio, True)
        n, _, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
        blobs = [
            BBox(int(x), int(y), int(x + w), int(y + h))
            for x, y, w, h, area in stats[1:n]
            if area >= self.min_blob_area
        ]
        return ChangeResult(blobs, ratio, False)

    @staticmethod
    def patch_difference(gray: np.ndarray, patch: np.ndarray, bbox: BBox, threshold: int) -> float:
        """Part des pixels de la région qui diffèrent d'un patch mémorisé."""
        cur = gray[bbox.y1 : bbox.y2, bbox.x1 : bbox.x2]
        if cur.shape != patch.shape or cur.size == 0:
            return 1.0
        return float(np.count_nonzero(cv2.absdiff(cur, patch) > threshold)) / cur.size

    def overlaps_actor_zone(self, bbox: BBox) -> bool:
        h, w = self.actor_mask.shape
        x1, y1, x2, y2 = max(0, bbox.x1), max(0, bbox.y1), min(w, bbox.x2), min(h, bbox.y2)
        if x2 <= x1 or y2 <= y1:
            return False
        return bool(self.actor_mask[y1:y2, x1:x2].any())
