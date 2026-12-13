"""Repérage des dépôts dans un time-lapse (≈ 1 image par minute tirée d'enregistrements).

Un dépôt reste des heures : une image par minute suffit pour le voir apparaître. On cherche les
régions **nouvelles qui persistent** :
- absentes de la scène récente (médiane glissante des dernières images, éclairage compensé) ;
- présentes plusieurs images de suite au même endroit, avec un contenu stable ;
- jamais touchées par une personne ou un véhicule pendant ce temps ;
- et pas des « fantômes » (objet enlevé : le contour est dans la référence, pas dans l'image).
Chaque région retenue devient une proposition, avec l'image d'avant et l'image d'après, à valider.
"""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from depotwatch.config import VerificationConfig
from depotwatch.models.domain import BBox, DetectionKind
from depotwatch.services.detector import classification_region
from depotwatch.services.verifier import edge_ratio, similarity, texture_similarity

NAME = re.compile(r"(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})")


@dataclass(slots=True)
class TimelapseProposal:
    ts: datetime  # première image où la région apparaît
    bbox: BBox  # coordonnées de l'image d'origine
    before: np.ndarray
    after: np.ndarray


def load_frames(folder: Path) -> list[tuple[datetime, Path]]:
    out = []
    for p in Path(folder).iterdir():
        m = NAME.search(p.name)
        if m and p.suffix.lower() in (".jpg", ".jpeg", ".png"):
            out.append((datetime.strptime(m.group(1), "%Y-%m-%d_%H-%M-%S").astimezone(), p))
    return sorted(out)


@dataclass(slots=True)
class _Pending:
    bbox: BBox
    first_ts: datetime
    before: np.ndarray
    first_gray: np.ndarray
    count: int = 1


class TimelapseMiner:
    def __init__(
        self,
        zone: list[tuple[float, float]],
        detector,
        history: int = 8,
        persist: int = 3,
        gap_reset_s: float = 600,
        diff_threshold: int = 30,
        min_area_ratio: float = 0.002,
        global_ratio: float = 0.3,
        analysis_width: int = 960,
        judge=None,
        judge_min: float = 0.05,
        shadow_texture: float = 0.8,
    ):
        self.zone, self.detector = zone, detector
        self.history_n, self.persist, self.gap_reset_s = history, persist, gap_reset_s
        self.thr, self.min_area_ratio, self.global_ratio = diff_threshold, min_area_ratio, global_ratio
        self.width = analysis_width
        self.history: deque[tuple[np.ndarray, np.ndarray]] = deque(maxlen=history)  # (gris, couleur)
        self.pending: list[_Pending] = []
        self.frozen: list[list] = []  # [bbox, images sans correspondance]
        self.last_ts: datetime | None = None
        self.mask: np.ndarray | None = None
        self.scale = 1.0
        self.ghost = VerificationConfig().ghost_ratio
        self.judge, self.judge_min, self.shadow_texture = judge, judge_min, shadow_texture

    # -- préparation ---------------------------------------------------------------
    def _prep(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        if self.mask is None:
            aw = min(self.width, w)
            self.scale = aw / w
            ah = round(h * self.scale)
            self.mask = np.zeros((ah, aw), np.uint8)
            pts = np.array([[x * aw, y * ah] for x, y in self.zone], np.int32)
            cv2.fillPoly(self.mask, [pts], 255)
        small = cv2.resize(img, (self.mask.shape[1], self.mask.shape[0]), interpolation=cv2.INTER_AREA)
        g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
        return cv2.GaussianBlur(g, (5, 5), 0).astype(np.float32)

    def _reset(self) -> None:
        self.history.clear()
        self.pending.clear()
        self.frozen.clear()

    # -- analyse -------------------------------------------------------------------
    def feed(self, ts: datetime, img: np.ndarray) -> list[TimelapseProposal]:
        if self.last_ts is not None and (ts - self.last_ts).total_seconds() > self.gap_reset_s:
            self._reset()
        self.last_ts = ts
        gray = self._prep(img)
        if len(self.history) < max(3, self.history_n // 2):
            self.history.append((gray, img))
            return []

        ref = np.median(np.stack([g for g, _ in self.history]), axis=0).astype(np.float32)
        m = self.mask > 0
        mc, sc = float(gray[m].mean()), float(gray[m].std()) + 1e-3
        mr, sr = float(ref[m].mean()), float(ref[m].std()) + 1e-3
        cur = (gray - mc) * (sr / sc) + mr  # éclairage accordé à la référence
        fg = ((np.abs(cur - ref) > self.thr) & m).astype(np.uint8) * 255
        zone_area = int(m.sum())
        if fg.sum() / 255 > self.global_ratio * zone_area:  # changement global (bascule jour/nuit…)
            self._reset()
            self.history.append((gray, img))
            return []
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        n, _, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
        min_area = max(12, int(self.min_area_ratio * zone_area))
        blobs = [BBox(int(x), int(y), int(x + w), int(y + h)) for x, y, w, h, a in stats[1:n] if a >= min_area]

        h, w = gray.shape
        actors = [
            d.bbox.scale(self.scale, self.scale).expand(6, w, h)
            for d in self.detector.detect(img)
            if d.kind in (DetectionKind.PERSON, DetectionKind.VEHICLE)
        ]
        out: list[TimelapseProposal] = []
        matched: list[_Pending] = []
        for b in blobs:
            if any(b.intersection(a) > 0 for a in actors):
                continue  # touché par un acteur : on ne juge pas (et on oublie l'attente)
            fz = next((f for f in self.frozen if b.iou(f[0]) > 0.3 or b.intersection(f[0]) >= 0.8 * b.area), None)
            if fz is not None:
                fz[1] = 0
                continue
            p = next((p for p in self.pending if p not in matched and b.iou(p.bbox) > 0.3), None)
            if p is None:
                p = _Pending(b, ts, self.history[-1][1], cur.copy())
                self.pending.append(p)
            else:
                p.bbox, p.count = b, p.count + 1
            matched.append(p)
            if p.count >= self.persist:
                self.frozen.append([p.bbox, 0])
                stable = similarity(cur, p.first_gray, p.bbox) >= 0.6
                ghost = edge_ratio(cur, ref, p.bbox) < 1.0 / self.ghost
                bw, bh = p.bbox.width // 5, p.bbox.height // 5  # intérieur : sans le bord flou de l'ombre
                inner = BBox(p.bbox.x1 + bw, p.bbox.y1 + bh, p.bbox.x2 - bw, p.bbox.y2 - bh)
                tex = texture_similarity(cur, ref, inner) if inner.width > 4 and inner.height > 4 else None
                shadow = tex is not None and tex >= self.shadow_texture  # ombre ou tache de lumière
                if stable and not ghost and not shadow:
                    inv = 1.0 / self.scale
                    ih, iw = img.shape[:2]
                    full = BBox(
                        int(p.bbox.x1 * inv),
                        int(p.bbox.y1 * inv),
                        min(iw, int(p.bbox.x2 * inv)),
                        min(ih, int(p.bbox.y2 * inv)),
                    )
                    if self.judge is not None:
                        reg = classification_region(full, iw, ih)
                        if self.judge.score(img[reg.y1 : reg.y2, reg.x1 : reg.x2]) < self.judge_min:
                            continue
                    out.append(TimelapseProposal(p.first_ts, full, p.before, img))
        self.pending = [p for p in matched if p.count < self.persist]
        for f in self.frozen:
            f[1] += 1
        self.frozen = [f for f in self.frozen if f[1] <= self.persist + self.history_n]
        self.history.append((gray, img))
        return out
