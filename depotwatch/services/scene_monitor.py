"""Référence de scène et détection des régions apparues dans la zone surveillée.

Travaille en niveaux de gris, complétés par la couleur (chrominance) de la même image, à une résolution
d'analyse réduite. Ne prend aucune décision « dépôt » : il fournit les régions changées ; la décision est
dans `deposit_engine`.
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
    # régions au-dessus d'une fraction de la surface minimale (fortes comprises) : ne font que garder un
    # candidat déjà suivi dont la tache passe un moment sous le minimum
    weak_blobs: list[BBox] = field(default_factory=list)
    # régions entre la petite surface (`small_area_ratio`) et la surface minimale : petits candidats possibles
    small_blobs: list[BBox] = field(default_factory=list)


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
        small = int(rules.small_area_ratio * self.zone_area)
        self.small_blob_area = max(16, small) if 0 < small < self.min_blob_area else None
        self.keep_blob_area = max(16, int((self.small_blob_area or self.min_blob_area) * rules.keep_area_factor))
        self.reference: np.ndarray | None = None
        # chrominance (a, b de Lab) de la dernière image prétraitée et sa référence ; None pour une image
        # en un seul canal ou si la couleur est désactivée
        self.chroma: np.ndarray | None = None
        self.chroma_ref: np.ndarray | None = None
        # différence à la référence de la dernière image (calculée une fois, servie à la détection puis à la
        # mise à jour de la référence) ; invalidée à chaque modification de la référence (_ref_version)
        self._ref_version = 0
        self._diff_cache: tuple[np.ndarray, int, np.ndarray] | None = None
        self._open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

    # -- conversions ----------------------------------------------------------
    def to_analysis(self, bbox: BBox) -> BBox:
        return bbox.scale(self.sx, self.sy)

    def to_frame(self, bbox: BBox) -> BBox:
        return bbox.scale(1 / self.sx, 1 / self.sy)

    def preprocess(self, frame: np.ndarray) -> np.ndarray:
        """Image grise lissée de l'analyse ; retient aussi sa chrominance pour la comparaison suivante."""
        img = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        if img.ndim == 3 and self.rules.chroma_gain > 0:
            ab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 1:].astype(np.float32)
            self.chroma = cv2.GaussianBlur(ab, (5, 5), 0)
        else:
            self.chroma = None
        return cv2.GaussianBlur(gray, (5, 5), 0).astype(np.float32)

    def _chroma_for(self, gray: np.ndarray) -> np.ndarray | None:
        """Chrominance de `gray` si c'est bien la dernière image prétraitée (même taille)."""
        c = self.chroma
        return c if c is not None and c.shape[:2] == gray.shape[:2] else None

    # -- référence ------------------------------------------------------------
    @property
    def has_reference(self) -> bool:
        return self.reference is not None

    def _reference_changed(self) -> None:
        self._ref_version += 1
        self._diff_cache = None

    def set_reference(self, gray: np.ndarray) -> None:
        self.reference = gray.copy()
        c = self._chroma_for(gray)
        self.chroma_ref = c.copy() if c is not None else None
        self._reference_changed()

    def blend_reference(
        self, gray: np.ndarray, alpha: float, protect: list[BBox] | None = None, selective: bool = True
    ) -> None:
        """Mise à jour lente de la référence, sauf dans les régions protégées.

        `selective` : les pixels nettement différents (objet trop petit ou trop pâle pour être déjà candidat)
        sont adaptés `suspect_slowdown` fois plus lentement, pour ne pas se fondre dans le décor avant d'avoir
        été jugés ; un réapprentissage (selective=False) adopte au contraire toute la scène.
        """
        if self.reference is None:
            self.set_reference(gray)
            return
        chroma = self._chroma_for(gray)
        if chroma is None or self.chroma_ref is None or self.chroma_ref.shape != chroma.shape:
            if chroma is not None or self.chroma_ref is not None:  # image noir et blanc suivie : rien ne change
                self.chroma_ref = chroma.copy() if chroma is not None else None
                self._reference_changed()
            chroma = None
        normal = np.full(gray.shape, 255, dtype=np.uint8)
        slow = None
        if selective and self.rules.suspect_slowdown > 1:
            limit = self.rules.suspect_ratio * self.rules.diff_threshold
            suspect = (self._difference(gray, chroma) > limit).astype(np.uint8) * 255
            slow = cv2.morphologyEx(suspect, cv2.MORPH_OPEN, self._open_k)
            normal[slow > 0] = 0
        for b in protect or []:
            normal[b.y1 : b.y2, b.x1 : b.x2] = 0
            if slow is not None:
                slow[b.y1 : b.y2, b.x1 : b.x2] = 0
        passes = [(normal, alpha)]
        if slow is not None:
            passes.append((slow, alpha / self.rules.suspect_slowdown))
        for mask, a in passes:
            cv2.accumulateWeighted(gray, self.reference, a, mask=mask)
            if chroma is not None:
                cv2.accumulateWeighted(chroma, self.chroma_ref, a, mask=mask)
        self._reference_changed()

    def absorb(self, gray: np.ndarray, bbox: BBox) -> None:
        """Intègre immédiatement une région à la référence (fausse alerte, objet enlevé)."""
        if self.reference is None:
            return
        b = bbox.expand(4, self.size[0], self.size[1])
        self.reference[b.y1 : b.y2, b.x1 : b.x2] = gray[b.y1 : b.y2, b.x1 : b.x2]
        c = self._chroma_for(gray)
        if c is not None and self.chroma_ref is not None and self.chroma_ref.shape == c.shape:
            self.chroma_ref[b.y1 : b.y2, b.x1 : b.x2] = c[b.y1 : b.y2, b.x1 : b.x2]
        self._reference_changed()

    def _difference(self, gray: np.ndarray, chroma: np.ndarray | None = None) -> np.ndarray:
        """Écart à la référence, mémorisé pour l'image en cours tant que la référence ne change pas.

        Ne pas modifier le tableau rendu (il est partagé). Toute modification de la référence passe par
        set_reference / blend_reference / absorb, qui invalident la mémoire."""
        cache = self._diff_cache
        if cache is not None and cache[0] is gray and cache[1] == self._ref_version:
            return cache[2]
        diff = self._compute_difference(gray, chroma)
        self._diff_cache = (gray, self._ref_version, diff)
        return diff

    def _compute_difference(self, gray: np.ndarray, chroma: np.ndarray | None) -> np.ndarray:
        """Écart à la référence : gris, ou couleur pondérée si elle ressort davantage (objet pâle et coloré)."""
        assert self.reference is not None
        diff = cv2.absdiff(gray, self.reference)
        if chroma is None:
            chroma = self._chroma_for(gray)
        if chroma is not None and self.chroma_ref is not None and self.chroma_ref.shape == chroma.shape:
            d = chroma - self.chroma_ref
            diff = np.maximum(diff, self.rules.chroma_gain * np.sqrt(d[..., 0] ** 2 + d[..., 1] ** 2))
        return diff

    # -- différences ----------------------------------------------------------
    def foreground(self, gray: np.ndarray, ignore: list[BBox] | None = None) -> np.ndarray:
        fg = (self._difference(gray) > self.rules.diff_threshold).astype(np.uint8) * 255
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
        blobs, weak, small = [], [], []
        for x, y, w, h, area in stats[1:n]:
            box = BBox(int(x), int(y), int(x + w), int(y + h))
            if area >= self.keep_blob_area:
                weak.append(box)
            if area >= self.min_blob_area:
                blobs.append(box)
            elif self.small_blob_area is not None and area >= self.small_blob_area:
                small.append(box)
        return ChangeResult(blobs, ratio, False, weak_blobs=weak, small_blobs=small)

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
