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
TEXTURE_STD = 2.0  # texture minimale pour juger « ombre » (une ombre réduit aussi le contraste)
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


def _outer(box: BBox, w: int, h: int) -> BBox:
    return box.expand(max(4, int(max(box.width, box.height) * CONTEXT)), w, h)


def crop_for(img: np.ndarray, box: BBox) -> np.ndarray:
    """Région élargie (boîte + pourtour) utilisée pour les comparaisons."""
    h, w = img.shape[:2]
    o = _outer(box, w, h)
    return img[o.y1 : o.y2, o.x1 : o.x2].astype(np.float32).copy()


def _inner_mask(box: BBox, shape: tuple[int, ...], img_w: int, img_h: int) -> np.ndarray:
    o = _outer(box, img_w, img_h)
    inner = np.zeros(shape[:2], dtype=bool)
    inner[box.y1 - o.y1 : box.y2 - o.y1, box.x1 - o.x1 : box.x2 - o.x1] = True
    return inner


def _compare(a: np.ndarray, b: np.ndarray, inner: np.ndarray) -> float:
    """Part des pixels de la boîte inchangés, après compensation d'éclairage estimée sur le pourtour."""
    if a.shape != b.shape or a.size == 0 or not inner.any():
        return 0.0
    ring = ~inner
    # éclairage : rapport des luminosités moyennes du pourtour (multiplicatif). Le rapport des écarts-types était
    # faussé par le grain : la compression JPEG du tampon le lisse, et deux images identiques semblaient différentes.
    if ring.any() and float(b[ring].mean()) > 8 and float(a[ring].mean()) > 8:
        ma, mb = float(np.median(a[ring])), float(np.median(b[ring]))
        gain = float(np.clip(ma / max(1.0, mb), 0.5, 2.0))
        offset = ma - gain * mb  # nul sauf si le gain est borné (très grand écart d'éclairage)
    else:
        gain = 1.0
        offset = float(a[ring].mean() - b[ring].mean()) if ring.any() else 0.0
    changed = np.abs(a[inner] - (gain * b[inner] + offset)) > EDGE_DIFF
    return 1.0 - float(changed.mean())


def similarity(cur: np.ndarray, other: np.ndarray, box: BBox) -> float:
    """Part des pixels de la région restés identiques entre deux images, dans [0, 1].

    L'éclairage peut différer (autre heure, infrarouge) : gain et décalage sont estimés sur le
    pourtour de la région (sol voisin, supposé inchangé) puis appliqués avant la comparaison.
    On compare donc le contenu de la région elle-même, sans que le décor alentour ne dilue
    la différence (un objet ajouté sur un tas existant reste visible).
    """
    h, w = cur.shape[:2]
    a, b = crop_for(cur, box), crop_for(other, box)
    return _compare(a, b, _inner_mask(box, a.shape, w, h))


def texture_similarity(cur: np.ndarray, ref: np.ndarray, box: BBox) -> float | None:
    """Corrélation de texture dans la boîte (insensible à la luminosité) ; None si une région est uniforme.

    Une ombre ou une tache de lumière garde le motif du sol (corrélation élevée) ; un objet le masque.
    """
    a = cur[box.y1 : box.y2, box.x1 : box.x2].astype(np.float32)
    b = ref[box.y1 : box.y2, box.x1 : box.x2].astype(np.float32)
    if a.shape != b.shape or a.size == 0:
        return None
    sa, sb = float(a.std()), float(b.std())
    if sa < TEXTURE_STD or sb < TEXTURE_STD:
        return None
    return float(((a - a.mean()) * (b - b.mean())).mean() / (sa * sb))


UNSTABLE_SHARE = 0.3  # part maximale de contrôles où le contenu diffère de l'image témoin
MIN_CHECKS = 3


@dataclass(slots=True)
class Probe:
    """Image témoin d'un candidat, prise peu après son apparition, et contrôles réguliers.

    Le contenu d'un objet immobile reste identique à l'image témoin ; un reflet, du feuillage
    ou une flaque qui évolue s'en écarte souvent.
    """

    box: BBox
    crop: np.ndarray
    checks: int = 0
    mismatches: int = 0

    def score(self, gray: np.ndarray) -> float:
        h, w = gray.shape[:2]
        now = crop_for(gray, self.box)
        return _compare(now, self.crop, _inner_mask(self.box, now.shape, w, h))

    def record(self, gray: np.ndarray, threshold: float) -> None:
        self.checks += 1
        self.mismatches += int(self.score(gray) < threshold)

    @property
    def unstable_share(self) -> float:
        return self.mismatches / self.checks if self.checks else 0.0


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
    reason: str  # new | already_there | lighting | ghost | unstable
    similarity: float | None = None
    snapshots: int = 0
    edge_ratio: float | None = None
    texture: float | None = None
    stability: float | None = None

    def summary(self) -> str:
        parts = []
        if self.reason == "already_there":
            parts.append(f"déjà ainsi avant (similarité {self.similarity:.2f})")
        elif self.snapshots:
            parts.append(f"nouveau (similarité max {self.similarity:.2f} sur {self.snapshots} instantanés)")
        else:
            parts.append("pas d'historique")
        if self.reason == "lighting":
            parts.append(f"ombre ou reflet (texture du sol conservée {self.texture:.2f})")
        if self.edge_ratio is not None:
            kind = "fantôme" if self.reason == "ghost" else "objet"
            parts.append(f"contour {kind} (×{self.edge_ratio:.1f})")
        if self.stability is not None:
            kind = "instable" if self.reason == "unstable" else "stable"
            parts.append(f"contenu {kind} ({self.stability:.2f})")
        return " · ".join(parts)


def verify_candidate(
    cur: np.ndarray,
    ref: np.ndarray,
    box: BBox,
    snapshots: list[Snapshot],
    cfg: VerificationConfig,
    probe: Probe | None = None,
) -> Verification:
    sim = max((similarity(cur, s.gray, box) for s in snapshots), default=None)
    if sim is not None and sim >= cfg.match_similarity:
        return Verification(False, "already_there", sim, len(snapshots))
    dx, dy = box.width // 5, box.height // 5  # intérieur de la boîte : sans le bord flou d'une ombre
    inner = BBox(box.x1 + dx, box.y1 + dy, box.x2 - dx, box.y2 - dy) if box.width > 10 and box.height > 10 else box
    tex = texture_similarity(cur, ref, inner)
    if tex is not None and tex >= cfg.shadow_texture_similarity:
        a = cur[inner.y1 : inner.y2, inner.x1 : inner.x2]
        b = ref[inner.y1 : inner.y2, inner.x1 : inner.x2]
        if abs(float(a.mean()) - float(b.mean())) > 5:
            return Verification(False, "lighting", sim, len(snapshots), texture=tex)
    ce, re_ = _contour_strength(cur, ref, box)
    ratio = (ce + 1.0) / (re_ + 1.0)
    if re_ > MIN_REF_EDGE and ratio < 1.0 / cfg.ghost_ratio:
        return Verification(False, "ghost", sim, len(snapshots), ratio, texture=tex)
    stab = None
    if probe is not None:
        stab = probe.score(cur)
        flickers = probe.checks >= MIN_CHECKS and probe.unstable_share > UNSTABLE_SHARE
        if stab < cfg.stability_similarity or flickers:
            return Verification(False, "unstable", sim, len(snapshots), ratio, texture=tex, stability=stab)
    return Verification(True, "new", sim, len(snapshots), ratio, texture=tex, stability=stab)
