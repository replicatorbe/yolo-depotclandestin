"""Propositions automatiques de boîtes d'objets déposés, à valider par un humain.

On compare une image d'avant le dépôt à une image d'après. Les régions apparues, hors
personnes et véhicules, sont proposées. Une proposition n'entre dans la banque d'images
qu'après validation dans l'interface (« Vrai dépôt »), puis `export-dataset`.
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from depotwatch.models.domain import BBox, Deposit, DepositStatus
from depotwatch.models.repository import DepositRepository
from depotwatch.services.evidence import EvidenceStore
from depotwatch.views.renderer import render_deposit

log = logging.getLogger(__name__)


def _gray(img: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return cv2.GaussianBlur(g, (5, 5), 0).astype(np.float32)


def _merge(boxes: list[BBox]) -> list[BBox]:
    boxes = list(boxes)
    merged = True
    while merged:
        merged = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                if a.intersection(b) > 0:
                    boxes[i] = BBox(min(a.x1, b.x1), min(a.y1, b.y1), max(a.x2, b.x2), max(a.y2, b.y2))
                    del boxes[j]
                    merged = True
                    break
            if merged:
                break
    return boxes


def propose_boxes(
    before: np.ndarray,
    after: np.ndarray,
    actors: list[BBox],
    min_area_ratio: float = 0.002,
    diff_threshold: int = 30,
    top_margin: float = 0.12,
) -> list[BBox]:
    """Régions apparues entre `before` et `after` (mêmes dimensions), hors acteurs et haut d'image."""
    a, b = _gray(before), _gray(after)
    if a.shape != b.shape:
        b = cv2.resize(b, (a.shape[1], a.shape[0]))
    h, w = a.shape
    b = b - (float(b.mean()) - float(a.mean()))  # éclairage global compensé
    fg = (cv2.absdiff(a, b) > diff_threshold).astype(np.uint8) * 255
    fg[: int(h * top_margin)] = 0
    for act in actors:
        e = act.expand(max(4, act.width // 10), w, h)
        fg[e.y1 : e.y2, e.x1 : e.x2] = 0
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    n, _, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    min_area = max(16, int(min_area_ratio * h * w))
    boxes = [BBox(int(x), int(y), int(x + bw), int(y + bh)) for x, y, bw, bh, area in stats[1:n] if area >= min_area]
    return _merge(boxes)


def frame_at(path: Path, seconds: float | None) -> np.ndarray | None:
    """Image à `seconds` (None : dernière image lisible)."""
    cap = cv2.VideoCapture(str(path))
    try:
        if seconds is not None:
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, seconds) * 1000)
            ok, img = cap.read()
            return img if ok else None
        last = None
        while True:
            ok, img = cap.read()
            if not ok:
                return last
            last = img
    finally:
        cap.release()


def import_proposals(
    repo: DepositRepository,
    store: EvidenceStore,
    source_id: str,
    before: np.ndarray,
    after: np.ndarray,
    boxes: list[BBox],
    when,
    note: str,
) -> list[int]:
    """Enregistre chaque boîte comme dépôt « à vérifier » avec ses images (base de revue)."""
    h, w = after.shape[:2]
    ids = []
    for box in boxes:
        folder = store.folder_for(source_id, when)
        dep = Deposit(
            camera_id=source_id,
            status=DepositStatus.TO_REVIEW,
            appeared_at=when,
            confirmed_at=when,
            bbox=box.to_normalized(w, h),
            area_ratio=round(box.area / (w * h), 5),
            updated_at=when,
            before_path=store.save_jpeg(folder, "avant.jpg", before) if before is not None else None,
            after_path=store.save_jpeg(folder, "apres.jpg", after),
            annotated_path=store.save_jpeg(folder, "annotee.jpg", render_deposit(after, [], box, "proposition")),
            note=note,
            verification="proposition automatique (différence avant / après), à valider",
        )
        repo.add(dep)
        ids.append(dep.id)
    return ids
