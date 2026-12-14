"""Lecture de la plaque d'un dépôt sur l'enregistrement HD de sa caméra (spec 018).

Pour chaque image du stationnement : véhicules détectés (YOLO), celui le plus proche de l'objet déposé est
recadré en pleine résolution (une plaque de ~45 px sur une image 4K disparaît si l'image est réduite), sa
plaque est cherchée et lue ; les lectures sont ensuite votées (hd_plate.vote).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from depotwatch.models.domain import BBox, DetectionKind
from depotwatch.services.hd_plate import HdPlate, PlateReading, vote

log = logging.getLogger(__name__)

MARGIN = 0.12  # marge autour du véhicule recadré
MAX_DIST = 1.5  # distance maximale véhicule – objet, en largeurs de véhicule


class AlprReader:
    """Détecteur de plaque + OCR locaux (fast-alpr, modèles ouverts, CPU). Chargé à la première lecture."""

    def __init__(
        self,
        detector_model: str = "yolo-v9-s-608-license-plate-end2end",
        ocr_model: str = "cct-s-v2-global-model",
        min_conf: float = 0.3,
    ):
        self.detector_model, self.ocr_model, self.min_conf = detector_model, ocr_model, min_conf
        self._alpr = None

    def _load(self):
        if self._alpr is None:
            from fast_alpr import ALPR  # dépendance optionnelle « alpr »

            cpu = ["CPUExecutionProvider"]  # le fournisseur CoreML échoue sur les sorties vides
            self._alpr = ALPR(
                detector_model=self.detector_model,
                ocr_model=self.ocr_model,
                detector_providers=cpu,
                ocr_providers=cpu,
                ocr_device="cpu",
                detector_conf_thresh=self.min_conf,
            )
        return self._alpr

    def read(self, img: np.ndarray) -> list[tuple[PlateReading, BBox]]:
        out = []
        for r in self._load().predict(img):
            if r.ocr is None or not r.ocr.text:
                continue
            conf = r.ocr.confidence
            conf = list(conf) if isinstance(conf, (list, tuple, np.ndarray)) else [float(conf)] * len(r.ocr.text)
            text = r.ocr.text.replace("_", "")
            b = r.detection.bounding_box
            out.append((PlateReading(text, [float(c) for c in conf[: len(text)]], width_px=b.x2 - b.x1),
                        BBox(b.x1, b.y1, b.x2, b.y2)))  # fmt: skip
        return out


@dataclass(slots=True)
class HdResult:
    plate: HdPlate | None
    frames: int = 0  # images examinées
    readings: list[PlateReading] = field(default_factory=list)
    crop: np.ndarray | None = None  # meilleure vignette de la plaque (preuve)
    vehicle: np.ndarray | None = None  # le véhicule lu, recadré


def nearest_vehicle(detections, region: BBox) -> BBox | None:
    cx, cy = (region.x1 + region.x2) / 2, (region.y1 + region.y2) / 2
    best = None
    for d in detections:
        if d.kind != DetectionKind.VEHICLE:
            continue
        b = d.bbox
        dist = math.hypot((b.x1 + b.x2) / 2 - cx, (b.y1 + b.y2) / 2 - cy)
        if dist <= MAX_DIST * max(b.width, 1) and (best is None or dist < best[0]):
            best = (dist, b)
    return best[1] if best else None


def read_frames(frames, region_norm: list[float], detector, reader, during=None) -> HdResult:
    """`frames` : (heure, image pleine résolution) ; `region_norm` : bbox normalisée de l'objet déposé ;
    `during` : (début, fin) de la visite — le véhicule lu le plus pendant la visite est celui de l'auteur."""
    from depotwatch.services.hd_plate import main_vehicle

    res = HdResult(None)
    for ts, img in frames:
        res.frames += 1
        h, w = img.shape[:2]
        x1, y1, x2, y2 = region_norm
        region = BBox(int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h))
        v = nearest_vehicle(detector.detect(img), region)
        if v is None:
            continue
        mx, my = int(v.width * MARGIN), int(v.height * MARGIN)
        ox, oy = max(0, v.x1 - mx), max(0, v.y1 - my)
        crop = img[oy : min(h, v.y2 + my), ox : min(w, v.x2 + mx)]
        small = cv2.resize(crop, (480, max(1, int(crop.shape[0] * 480 / max(1, crop.shape[1])))))
        for reading, pb in reader.read(crop):
            reading.ts = ts
            pad = max(4, pb.height // 2)
            reading.plate_img = crop[max(0, pb.y1 - pad) : pb.y2 + pad, max(0, pb.x1 - pad) : pb.x2 + pad].copy()
            reading.vehicle_img = small
            res.readings.append(reading)
    res.plate = vote(res.readings, during=during)
    # vignettes prises UNIQUEMENT parmi les lectures du véhicule retenu (jamais un autre véhicule)
    kept = main_vehicle(res.readings, during=during) if res.plate is not None else []
    if kept:
        best = max(kept, key=lambda r: sum(r.char_conf) / max(1, len(r.char_conf)))
        res.crop, res.vehicle = best.plate_img, best.vehicle_img
    for r in res.readings:  # libère les images
        r.plate_img = r.vehicle_img = None
    return res


def save_crop(crop: np.ndarray | None, folder: Path, name: str = "plaque_hd.jpg") -> str | None:
    if crop is None or crop.size == 0:
        return None
    folder.mkdir(parents=True, exist_ok=True)
    big = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC) if crop.shape[1] < 200 else crop
    path = folder / name
    cv2.imwrite(str(path), big)
    return path.name


VISIT_BEFORE_S = 30.0
VISIT_AFTER_S = 120.0
ANPR_BEFORE_S = 600.0  # lectures de la caméra de plaques « autour de la visite » (aller ou retour)
ANPR_AFTER_S = 900.0


def visit_window(deposit) -> tuple[datetime, datetime]:
    from datetime import timedelta

    t0 = deposit.visit_start or deposit.appeared_at
    t1 = max(deposit.visit_end or deposit.appeared_at, deposit.appeared_at)
    return t0 - timedelta(seconds=VISIT_BEFORE_S), t1 + timedelta(seconds=VISIT_AFTER_S)


def identify_deposit(repo, store, deposit, frames, detector, reader, retention_reads=None) -> dict:
    """Lit la plaque HD du dépôt, la croise avec la caméra de plaques, enregistre le résultat (sans journaliser
    la plaque) et renvoie la ligne enregistrée."""
    from datetime import timedelta

    from depotwatch.services.hd_plate import fuse

    now = datetime.now().astimezone()
    during = (deposit.visit_start or deposit.appeared_at, max(deposit.visit_end or deposit.appeared_at,
                                                              deposit.appeared_at))  # fmt: skip
    res = read_frames(frames, deposit.bbox, detector, reader, during=during)
    a, b = visit_window(deposit)
    near = repo.plates_between(a - timedelta(seconds=ANPR_BEFORE_S), b + timedelta(seconds=ANPR_AFTER_S))
    allr = retention_reads if retention_reads is not None else repo.plates_between(now - timedelta(days=30), now)
    v = fuse(res.plate, near, allr)
    folder = store.root / Path(deposit.after_path).parent if deposit.after_path else None
    crop = save_crop(res.crop, folder) if folder is not None and res.plate is not None else None
    if folder is not None and res.plate is not None:
        save_crop(res.vehicle, folder, "vehicule_hd.jpg")
    row = {
        "status": "ok" if res.plate is not None else "none",
        "pattern": res.plate.pattern if res.plate else None,
        "fmt": res.plate.fmt if res.plate else None,
        "frames": res.frames,
        "readings": len(res.readings),
        "agree": res.plate.agree if res.plate else 0,
        "level": v.level,
        "reason": v.reason,
        "crop_path": str(Path(deposit.after_path).parent / crop) if crop else None,
    }
    repo.save_hd_plate(deposit.id, row, now)
    links = []
    if v.best is not None:
        links.append((v.best.id, 1, 9.0, 0.0, "hd-départ", {"vidéo_hd": "✓", "motif": "concordant"}))
    links += [
        (r.id, 10 + i, 1.0, round((r.ts - deposit.appeared_at).total_seconds()), "hd-passage", {"vidéo_hd": "≈"})
        for i, r in enumerate(v.passages[:5])
        if r.id is not None
    ]
    if links:
        repo.link_plates(deposit.id, links)
    if v.level == "identifié-2" and deposit.plate_verdict not in ("confirmé", "rejeté"):
        deposit.plate_verdict = "identifié"
    parts = [p for p in (deposit.verification or "").split(" · ") if p and not p.startswith("vidéo HD :")]
    parts.append(f"vidéo HD : {hd_summary(row)}")  # jamais la plaque elle-même
    deposit.verification = " · ".join(parts)
    repo.update(deposit)
    log.info("dépôt %d : lecture HD %s (%d images, %d lectures)", deposit.id, v.level, res.frames, len(res.readings))
    return row


def hd_summary(row: dict) -> str:
    """Résumé SANS plaque."""
    if row["status"] != "ok":
        return f"plaque non lue ({row['frames']} images examinées)"
    unk = (row["pattern"] or "").count("?")
    detail = f"{row['agree']}/{row['readings']} lectures concordantes" + (
        f", {unk} caractère(s) incertain(s)" if unk else ""
    )
    return {
        "identifié-2": f"plaque lue et confirmée par la caméra de plaques ({detail})",
        "lue-hd": f"plaque lue ({detail}), non vue par la caméra de plaques",
        "partielle": f"plaque partielle ({detail}) — {row['reason']}",
        "aucune": f"plaque illisible ({detail})",
    }.get(row["level"], row["level"])
