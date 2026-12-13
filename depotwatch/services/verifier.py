"""Vérifications d'un candidat avant confirmation.

Un candidat n'est qu'une région qui diffère de la référence depuis un certain temps. Avant d'en
faire un dépôt, on vérifie par correspondance d'image qu'un objet est réellement apparu :

1. **historique** : la région ressemble-t-elle à ce qu'on voyait avant son apparition ?
   (instantanés réguliers de la scène, corrélation normalisée, insensible à la luminosité) ;
2. **contour** : les bords de la région sont-ils dans l'image actuelle (objet présent) ou
   seulement dans la référence (« fantôme » : quelque chose a disparu, ou la référence a été
   apprise sous un éclairage passager) ?

Les instantanés restent en mémoire : rien n'est écrit sur disque.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta

import cv2
import numpy as np

from depotwatch.config import VerificationConfig
from depotwatch.models.domain import BBox

FLAT_STD = 4.0  # en deçà : région uniforme, corrélation non significative
EDGE_DIFF = 20  # différence de niveau de gris délimitant la région changée
MIN_REF_EDGE = 4.0  # contour de référence minimal pour conclure à un fantôme
CONTEXT = 0.25  # agrandissement de la boîte pour la correspondance (texture du sol)


@dataclass(slots=True, frozen=True)
class Snapshot:
    ts: datetime
    gray: np.ndarray  # uint8, résolution d'analyse


class SceneHistory:
    """Instantanés réguliers de la scène calme (en mémoire, profondeur bornée)."""

    def __init__(self, interval_s: float, depth_s: float):
        self.interval = timedelta(seconds=interval_s)
        self.depth = timedelta(seconds=depth_s)
        self.snapshots: deque[Snapshot] = deque()

    def __len__(self) -> int:
        return len(self.snapshots)

    def maybe_add(self, gray: np.ndarray, ts: datetime) -> bool:
        if self.snapshots and ts - self.snapshots[-1].ts < self.interval:
            return False
        self.snapshots.append(Snapshot(ts, np.clip(gray, 0, 255).astype(np.uint8)))
        while self.snapshots and ts - self.snapshots[0].ts > self.depth:
            self.snapshots.popleft()
        return True

    def before(self, ts: datetime) -> list[Snapshot]:
        return [s for s in self.snapshots if s.ts <= ts]


def _crop(img: np.ndarray, box: BBox, ratio: float) -> np.ndarray:
    h, w = img.shape[:2]
    b = box.expand(max(2, int(max(box.width, box.height) * ratio)), w, h)
    return img[b.y1 : b.y2, b.x1 : b.x2].astype(np.float32)


def similarity(cur: np.ndarray, other: np.ndarray, box: BBox) -> float:
    """Part des pixels de la région restés identiques entre deux images, dans [0, 1].

    L'éclairage peut différer (autre heure, infrarouge) : gain et décalage sont estimés sur le
    pourtour de la région (sol voisin, supposé inchangé) puis appliqués avant la comparaison.
    On compare donc le contenu de la région elle-même, sans que le décor alentour ne dilue
    la différence (un objet ajouté sur un tas existant reste visible).
    """
    h, w = cur.shape[:2]
    m = max(4, int(max(box.width, box.height) * CONTEXT))
    outer = box.expand(m, w, h)
    a = cur[outer.y1 : outer.y2, outer.x1 : outer.x2].astype(np.float32)
    b = other[outer.y1 : outer.y2, outer.x1 : outer.x2].astype(np.float32)
    if a.shape != b.shape or a.size == 0:
        return 0.0
    inner = np.zeros(a.shape, dtype=bool)
    inner[box.y1 - outer.y1 : box.y2 - outer.y1, box.x1 - outer.x1 : box.x2 - outer.x1] = True
    ring = ~inner
    if not inner.any():
        return 0.0
    if ring.any() and float(b[ring].std()) >= FLAT_STD and float(a[ring].std()) >= FLAT_STD:
        gain = float(np.clip(a[ring].std() / b[ring].std(), 0.5, 2.0))
    else:
        gain = 1.0
    offset = float(a[ring].mean() - gain * b[ring].mean()) if ring.any() else 0.0
    changed = np.abs(a[inner] - (gain * b[inner] + offset)) > EDGE_DIFF
    return 1.0 - float(changed.mean())


def _edges(img: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy) / 8.0


def _contour_strength(cur: np.ndarray, ref: np.ndarray, box: BBox) -> tuple[float, float]:
    """Force moyenne des bords le long du contour de la région changée (actuelle, référence)."""
    c, r = _crop(cur, box, 0.15), _crop(ref, box, 0.15)
    if c.shape != r.shape or c.size == 0:
        return 0.0, 0.0
    mask = (cv2.absdiff(c, r) > EDGE_DIFF).astype(np.uint8)
    if not mask.any():
        return 0.0, 0.0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    contour = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, k).astype(bool)
    if not contour.any():
        return 0.0, 0.0
    return float(_edges(c)[contour].mean()), float(_edges(r)[contour].mean())


def edge_ratio(cur: np.ndarray, ref: np.ndarray, box: BBox) -> float:
    """> 1 : contour présent maintenant (objet) ; < 1 : contour seulement dans la référence."""
    ce, re_ = _contour_strength(cur, ref, box)
    return (ce + 1.0) / (re_ + 1.0)


@dataclass(slots=True)
class Verification:
    ok: bool
    reason: str  # new | already_there | ghost | skipped
    similarity: float | None = None
    snapshots: int = 0
    edge_ratio: float | None = None

    def summary(self) -> str:
        parts = []
        if self.reason == "already_there":
            parts.append(f"déjà ainsi avant (similarité {self.similarity:.2f})")
        elif self.snapshots:
            parts.append(f"nouveau (similarité max {self.similarity:.2f} sur {self.snapshots} instantanés)")
        else:
            parts.append("pas d'historique")
        if self.edge_ratio is not None:
            kind = "fantôme" if self.reason == "ghost" else "objet"
            parts.append(f"contour {kind} (×{self.edge_ratio:.1f})")
        return " · ".join(parts)


def verify_candidate(
    cur: np.ndarray, ref: np.ndarray, box: BBox, snapshots: list[Snapshot], cfg: VerificationConfig
) -> Verification:
    sim = max((similarity(cur, s.gray, box) for s in snapshots), default=None)
    if sim is not None and sim >= cfg.match_similarity:
        return Verification(False, "already_there", sim, len(snapshots))
    ce, re_ = _contour_strength(cur, ref, box)
    ratio = (ce + 1.0) / (re_ + 1.0)
    if re_ > MIN_REF_EDGE and ratio < 1.0 / cfg.ghost_ratio:
        return Verification(False, "ghost", sim, len(snapshots), ratio)
    return Verification(True, "new", sim, len(snapshots), ratio)
