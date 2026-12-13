"""Modèle à vocabulaire ouvert (YOLOE / YOLO-World) : trouver des déchets décrits par du texte.

Outil de préparation des données, jamais requis par la détection :
- pré-étiqueter et trier les propositions à valider (`depotwatch prelabel`) ;
- donner un avis indépendant au banc d'essai (`benchmark-model --openvocab`).
Ultralytics installe à la demande l'encodeur de texte (paquets clip / ftfy), sur le poste de préparation.
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from depotwatch.models.domain import BBox, DepositStatus
from depotwatch.services.detector import classification_region

log = logging.getLogger(__name__)

PROMPTS: dict[str, str] = {
    "garbage bag": "garbage_bag",
    "trash bag": "garbage_bag",
    "pile of rubbish": "garbage_bag",
    "plastic bag": "plastic_bag",
    "cardboard box": "box",
    "mattress": "mattress",
    "tire": "tire",
    "sofa": "furniture",
    "armchair": "furniture",
    "chair": "furniture",
    "refrigerator": "appliance",
    "washing machine": "appliance",
    "television": "appliance",
}


class OpenVocab:
    def __init__(
        self,
        model: str = "yoloe-26s-seg.pt",
        prompts: dict[str, str] | None = None,
        conf: float = 0.1,
        device: str = "cpu",
    ):
        from ultralytics import YOLO, YOLOE, YOLOWorld

        self.prompts = prompts or PROMPTS
        names = list(self.prompts)
        if "world" in model.lower():
            self.model = YOLOWorld(model)
            self.model.set_classes(names)
        elif "yoloe" in model.lower():
            self.model = YOLOE(model)
            self.model.set_classes(names, self.model.get_text_pe(names))
        else:
            self.model = YOLO(model)
        self.conf, self.device = conf, device

    def detect(self, img: np.ndarray) -> list[tuple[str, float, BBox]]:
        r = self.model.predict(img, conf=self.conf, verbose=False, device=self.device)[0]
        out = []
        for k, c, b in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist(), strict=True):
            out.append((r.names[int(k)], float(c), BBox(*(int(v) for v in b))))
        return out


def best_in_region(dets: list[tuple[str, float, BBox]], region: BBox) -> tuple[str, float] | None:
    touching = [(t, c) for t, c, b in dets if b.intersection(region) > 0]
    return max(touching, key=lambda x: x[1]) if touching else None


def prelabel(repo, evidence_dir: Path, ov, context: float = 1.0) -> int:
    """Pré-étiquette les dépôts « à vérifier » (étiquette, confiance, résumé) sans changer leur statut."""
    n = 0
    for dep in repo.list(limit=100000, status=DepositStatus.TO_REVIEW.value):
        img = cv2.imread(str(Path(evidence_dir) / dep.after_path)) if dep.after_path else None
        if img is None:
            continue
        h, w = img.shape[:2]
        box = BBox.from_normalized(dep.bbox, w, h)
        reg = classification_region(box.expand(int(max(box.width, box.height) * context), w, h), w, h)
        crop = img[reg.y1 : reg.y2, reg.x1 : reg.x2]
        local = BBox(box.x1 - reg.x1, box.y1 - reg.y1, box.x2 - reg.x1, box.y2 - reg.y1)
        ov_prompts = getattr(ov, "prompts", PROMPTS)
        best = best_in_region(ov.detect(crop), local)
        base = (dep.verification or "").split(" · vocabulaire ouvert")[0]
        if best:
            text, conf = best
            dep.label, dep.label_confidence = ov_prompts.get(text, PROMPTS.get(text, text)), round(conf, 3)
            dep.verification = f"{base} · vocabulaire ouvert : {text} {conf:.2f}"
        else:
            dep.label, dep.label_confidence = None, None
            dep.verification = f"{base} · vocabulaire ouvert : rien trouvé"
        repo.update(dep)
        n += 1
    return n


class OpenVocabScorer:
    kind = "vocabulaire ouvert"

    def __init__(self, model: str, threshold: float = 0.25):
        self.ov, self.name, self.threshold = OpenVocab(model), Path(model).name, threshold

    def score(self, crop: np.ndarray) -> float:
        return max((c for _, c, _ in self.ov.detect(crop)), default=0.0)
