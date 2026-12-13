"""Objets détourés (PNG RGBA) à partir de boîtes, par segmentation automatique (SAM).

Toute boîte annotée devient un objet réutilisable dans les images composées : banque Open Images,
jeux Roboflow, dépôts réels qualifiés « vrai dépôt ». SAM ne sert qu'ici, hors ligne.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from depotwatch.models.domain import BBox, DepositStatus

log = logging.getLogger(__name__)
MIN_COVER, MAX_COVER = 0.2, 0.95  # part de la boîte couverte par le masque


class Segmenter(Protocol):
    def mask(self, image: np.ndarray, box: BBox) -> np.ndarray: ...


class SamSegmenter:
    def __init__(self, model: str = "mobile_sam.pt", device: str = "cpu"):
        from ultralytics import SAM

        self.model, self.device = SAM(model), device

    def mask(self, image: np.ndarray, box: BBox) -> np.ndarray:
        r = self.model(image, bboxes=[[box.x1, box.y1, box.x2, box.y2]], verbose=False, device=self.device)[0]
        if r.masks is None or not len(r.masks.data):
            return np.zeros(image.shape[:2], bool)
        m = r.masks.data[0].cpu().numpy().astype(bool)
        if m.shape != image.shape[:2]:
            m = cv2.resize(m.astype(np.uint8), (image.shape[1], image.shape[0])) > 0
        return m


def cutout(image: np.ndarray, box: BBox, seg: Segmenter, min_px: int = 40) -> np.ndarray | None:
    """RGBA de l'objet dans la boîte, ou None (trop petit, coupé par le bord, masque douteux)."""
    h, w = image.shape[:2]
    if min(box.width, box.height) < min_px:
        return None
    if box.x1 <= 1 or box.y1 <= 1 or box.x2 >= w - 1 or box.y2 >= h - 1:
        return None
    m = seg.mask(image, box)[box.y1 : box.y2, box.x1 : box.x2]
    cover = float(m.mean()) if m.size else 0.0
    if not MIN_COVER <= cover <= MAX_COVER:
        return None
    ys, xs = np.nonzero(m)
    y1, y2, x1, x2 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    crop = image[box.y1 : box.y2, box.x1 : box.x2][y1:y2, x1:x2]
    alpha = (m[y1:y2, x1:x2] * 255).astype(np.uint8)
    return np.dstack([crop, alpha])


def _save(out: Path, cls: str, rgba: np.ndarray, prefix: str) -> Path:
    d = out / cls
    d.mkdir(parents=True, exist_ok=True)
    name = f"{prefix}_{hashlib.sha1(rgba.tobytes()).hexdigest()[:12]}.png"
    cv2.imwrite(str(d / name), rgba)
    return d / name


def from_yolo(
    images_dir: Path,
    labels_dir: Path,
    names: list[str],
    out: Path,
    seg: Segmenter,
    max_per_class: int = 200,
    skip: tuple[str, ...] = ("waste_container",),
    min_px: int = 40,
    prefix: str = "sam",
) -> dict[str, int]:
    counts: dict[str, int] = {}
    for lab in sorted(Path(labels_dir).glob("*.txt")):
        img_path = next(
            (
                Path(images_dir) / f"{lab.stem}{e}"
                for e in (".jpg", ".png", ".jpeg")
                if (Path(images_dir) / f"{lab.stem}{e}").is_file()
            ),
            None,
        )
        if img_path is None:
            continue
        image = None
        for line in lab.read_text().split("\n"):
            parts = line.split()
            if len(parts) != 5:
                continue
            cls = names[int(parts[0])]
            if cls in skip or counts.get(cls, 0) >= max_per_class:
                continue
            if image is None:
                image = cv2.imread(str(img_path))
                if image is None:
                    break
            h, w = image.shape[:2]
            cx, cy, bw, bh = map(float, parts[1:])
            box = BBox(int((cx - bw / 2) * w), int((cy - bh / 2) * h), int((cx + bw / 2) * w), int((cy + bh / 2) * h))
            rgba = cutout(image, box, seg, min_px)
            if rgba is not None:
                _save(out, cls, rgba, prefix)
                counts[cls] = counts.get(cls, 0) + 1
    return counts


def from_deposits(repos, evidence_dirs, out: Path, seg: Segmenter, default_class: str = "garbage_bag") -> int:
    """Objets des dépôts qualifiés « vrai dépôt » (le plus précieux : vus par la caméra du site)."""
    from depotwatch.dataset_export import class_for

    n = 0
    for repo, ev in zip(repos, evidence_dirs, strict=True):
        for dep in repo.list(limit=100000, status=DepositStatus.TRUE_POSITIVE.value):
            img = cv2.imread(str(Path(ev) / dep.after_path)) if dep.after_path else None
            if img is None:
                continue
            h, w = img.shape[:2]
            rgba = cutout(img, BBox.from_normalized(dep.bbox, w, h), seg, min_px=20)
            if rgba is not None:
                _save(out, class_for(dep.label, default_class), rgba, "reel")
                n += 1
    return n
