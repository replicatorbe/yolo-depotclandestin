"""Export des dépôts qualifiés vers la banque d'images (format YOLO).

- « vrai dépôt » (ou dépôt enlevé après qualification) → image positive : boîte de l'objet ;
- « fausse alerte » → image de fond (étiquette vide) : apprend au modèle ce qui n'est PAS un dépôt.

Les images réelles restent locales (dossier `datasets/`, ignoré par git).
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

import yaml

from depotwatch.models.domain import DepositStatus
from depotwatch.models.repository import DepositRepository

# Mêmes classes, dans le même ordre, que scripts/prepare_dataset.py (vérifié par les tests).
DATASET_CLASSES = [
    "appliance",
    "box",
    "furniture",
    "garbage_bag",
    "mattress",
    "plastic_bag",
    "tire",
    "waste_container",
]

# Étiquettes du modèle générique → classes de la banque.
COCO_TO_CLASS = {
    "backpack": "plastic_bag",
    "handbag": "plastic_bag",
    "suitcase": "plastic_bag",
    "chair": "furniture",
    "couch": "furniture",
    "bench": "furniture",
    "dining table": "furniture",
    "bed": "mattress",
    "tv": "appliance",
    "microwave": "appliance",
    "oven": "appliance",
    "refrigerator": "appliance",
    "toilet": "appliance",
    "sink": "appliance",
}


@dataclass(slots=True)
class ExportResult:
    positives: int = 0
    negatives: int = 0
    skipped: int = 0


def class_for(label: str | None, default: str) -> str:
    if label in DATASET_CLASSES:
        return label
    return COCO_TO_CLASS.get(label or "", default)


def yolo_line(class_id: int, bbox: list[float]) -> str:
    x1, y1, x2, y2 = (min(1.0, max(0.0, v)) for v in bbox)
    return f"{class_id} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}"


def export_deposits(
    repo: DepositRepository,
    evidence_dir: Path,
    out: Path,
    default_class: str = "garbage_bag",
    prefix: str = "local",
    merge_with: Path | None = None,
) -> ExportResult:
    if default_class not in DATASET_CLASSES:
        raise ValueError(f"classe inconnue : {default_class}")
    images, labels = out / "images" / "train", out / "labels" / "train"
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    res = ExportResult()
    for status in (DepositStatus.TRUE_POSITIVE, DepositStatus.FALSE_POSITIVE):
        for dep in repo.list(limit=100000, status=status.value):
            src = evidence_dir / dep.after_path if dep.after_path else None
            if src is None or not src.is_file():
                res.skipped += 1
                continue
            name = f"{prefix}_{dep.camera_id}_{dep.id}"
            shutil.copyfile(src, images / f"{name}.jpg")
            if status == DepositStatus.TRUE_POSITIVE:
                cid = DATASET_CLASSES.index(class_for(dep.label, default_class))
                (labels / f"{name}.txt").write_text(yolo_line(cid, dep.bbox) + "\n")
                res.positives += 1
            else:
                (labels / f"{name}.txt").write_text("")
                res.negatives += 1
    names = dict(enumerate(DATASET_CLASSES))
    (out / "data.yaml").write_text(
        yaml.safe_dump({"path": str(out.resolve()), "train": "images/train", "val": "images/train", "names": names})
    )
    if merge_with is not None:
        base = yaml.safe_load(merge_with.read_text())
        root = Path(base.get("path", merge_with.parent))
        combined = {
            "train": [str((root / base["train"]).resolve()), str(images.resolve())],
            "val": str((root / base["val"]).resolve()),
            "names": names,
        }
        (out.parent / "combined.yaml").write_text(yaml.safe_dump(combined, allow_unicode=True))
    return res
