"""Détection des personnes, véhicules et objets (interface + implémentation YOLO)."""

from __future__ import annotations

import logging
import threading
from typing import Protocol

import numpy as np

from depotwatch.models.domain import BBox, Detection, DetectionKind

log = logging.getLogger(__name__)

PERSON_LABELS = {"person"}
VEHICLE_LABELS = {"bicycle", "car", "motorcycle", "bus", "truck"}
# Classes COCO pouvant correspondre à un objet déposé (qualification seulement).
OBJECT_LABELS = {
    "backpack",
    "handbag",
    "suitcase",
    "chair",
    "couch",
    "bed",
    "dining table",
    "tv",
    "microwave",
    "oven",
    "refrigerator",
    "toilet",
    "potted plant",
    "bench",
    "umbrella",
    "sports ball",
    "bottle",
    "vase",
    "laptop",
    "sink",
    "book",
}

# Classes du modèle spécialisé « dépôts » (scripts/prepare_dataset.py). « waste_container » (la
# poubelle publique elle-même) n'en fait pas partie : ce n'est pas un dépôt.
DEPOSIT_MODEL_LABELS = {
    "tire",
    "plastic_bag",
    "box",
    "furniture",
    "mattress",
    "appliance",
    "garbage_bag",
    "cardboard",
}

LABELS_FR = {
    "person": "personne",
    "bicycle": "vélo",
    "car": "voiture",
    "motorcycle": "moto",
    "bus": "bus",
    "truck": "camionnette/camion",
    "backpack": "sac à dos",
    "handbag": "sac",
    "suitcase": "valise",
    "chair": "chaise",
    "couch": "canapé",
    "bed": "lit/matelas",
    "dining table": "table",
    "tv": "télévision",
    "microwave": "micro-ondes",
    "oven": "four",
    "refrigerator": "frigo",
    "toilet": "WC",
    "potted plant": "plante",
    "bench": "banc",
    "umbrella": "parapluie",
    "bottle": "bouteille",
    "vase": "vase",
    "laptop": "ordinateur",
    "sink": "évier",
    "book": "livre",
    # classes du modèle spécialisé (scripts/prepare_dataset.py)
    "tire": "pneu",
    "plastic_bag": "sac plastique",
    "box": "carton",
    "furniture": "meuble",
    "mattress": "matelas",
    "appliance": "électroménager",
    "garbage_bag": "sac-poubelle",
    "cardboard": "carton",
    "waste_container": "conteneur",
}


def label_fr(label: str | None) -> str:
    if not label:
        return "objet"
    return LABELS_FR.get(label, label.replace("_", " "))


def classify_label(label: str) -> DetectionKind:
    if label in PERSON_LABELS:
        return DetectionKind.PERSON
    if label in VEHICLE_LABELS:
        return DetectionKind.VEHICLE
    if label in OBJECT_LABELS or label in DEPOSIT_MODEL_LABELS:
        return DetectionKind.OBJECT
    return DetectionKind.OTHER


def classification_region(bbox: BBox, w: int, h: int) -> BBox:
    """Région soumise aux modèles d'objets : boîte + marge de contexte (identique à l'entraînement)."""
    return bbox.expand(max(16, bbox.width // 2), w, h)


class Detector(Protocol):
    def detect(self, frame: np.ndarray) -> list[Detection]: ...

    def classify_region(self, frame: np.ndarray, bbox: BBox) -> tuple[str | None, float | None]: ...


class NullDetector:
    """Détecteur vide (tests, ou fonctionnement en mode « différence de scène seule »)."""

    def detect(self, frame: np.ndarray) -> list[Detection]:
        return []

    def classify_region(self, frame: np.ndarray, bbox: BBox) -> tuple[str | None, float | None]:
        return None, None


class YoloDetector:
    """Détecteur ultralytics. Un verrou protège le modèle (partagé entre caméras)."""

    def __init__(
        self,
        model: str,
        device: str = "cpu",
        confidence: float = 0.35,
        imgsz: int = 640,
        object_model: str | None = None,
    ):
        from ultralytics import YOLO  # import tardif : lourd

        self._model = YOLO(model)
        self._object_model = YOLO(object_model) if object_model else None
        self._device = device
        self._conf = confidence
        self._imgsz = imgsz
        self._lock = threading.Lock()
        log.info("modèle chargé : %s%s", model, f" + {object_model}" if object_model else "")

    def _predict(self, model, frame: np.ndarray, conf: float) -> list[tuple[str, float, BBox]]:
        with self._lock:
            results = model.predict(frame, device=self._device, conf=conf, imgsz=self._imgsz, verbose=False)
        out = []
        for r in results:
            names = r.names
            for box in r.boxes:
                x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
                out.append((names[int(box.cls[0])], float(box.conf[0]), BBox(x1, y1, x2, y2)))
        return out

    def detect(self, frame: np.ndarray) -> list[Detection]:
        return [
            Detection(label, conf, bbox, classify_label(label))
            for label, conf, bbox in self._predict(self._model, frame, self._conf)
        ]

    def classify_region(self, frame: np.ndarray, bbox: BBox) -> tuple[str | None, float | None]:
        """Cherche l'objet le plus probable dans la région (avec marge)."""
        h, w = frame.shape[:2]
        region = classification_region(bbox, w, h)
        crop = frame[region.y1 : region.y2, region.x1 : region.x2]
        if crop.size == 0:
            return None, None
        best: tuple[str | None, float | None] = (None, None)
        models = [m for m in (self._object_model, self._model) if m is not None]
        for model in models:
            for label, conf, _ in self._predict(model, crop, max(0.2, self._conf - 0.1)):
                if classify_label(label) != DetectionKind.OBJECT:
                    continue
                if best[1] is None or conf > best[1]:
                    best = (label, conf)
            if best[0] is not None:
                break  # le modèle spécialisé a priorité
        return best
