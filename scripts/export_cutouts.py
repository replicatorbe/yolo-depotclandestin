"""Exporte des objets détourés (PNG RGBA) depuis les masques de segmentation d'Open Images V7.

    uvx --with fiftyone python scripts/export_cutouts.py --out datasets/cutouts --max-per-class 150

Classes Open Images → classes de la banque : voir OPEN_IMAGES_MAP dans scripts/prepare_dataset.py.
Les objets trop petits ou coupés par le bord de l'image sont ignorés.
Licence : annotations CC BY 4.0, images CC BY 2.0 (Open Images).
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def class_map() -> dict[str, str]:
    spec = importlib.util.spec_from_file_location("prep", ROOT / "scripts" / "prepare_dataset.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return {k: v for k, v in mod.OPEN_IMAGES_MAP.items() if v != "waste_container"}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="datasets/cutouts", type=Path)
    p.add_argument("--max-per-class", type=int, default=150)
    p.add_argument("--split", default="validation", choices=["train", "validation", "test"])
    p.add_argument("--min-px", type=int, default=60, help="taille minimale de l'objet (px)")
    args = p.parse_args()

    import fiftyone.zoo as foz

    written: dict[str, int] = {}
    for oi_label, target in class_map().items():
        ds = foz.load_zoo_dataset(
            "open-images-v7",
            split=args.split,
            label_types=["segmentations"],
            classes=[oi_label],
            max_samples=args.max_per_class * 2,
            dataset_name=f"cutouts-{args.split}-{oi_label.replace(' ', '_')}",
        )
        out = args.out / target
        out.mkdir(parents=True, exist_ok=True)
        for sample in ds:
            img = cv2.imread(sample.filepath)
            if img is None or not sample.ground_truth:
                continue
            h, w = img.shape[:2]
            for det in sample.ground_truth.detections:
                if det.label != oi_label or det.mask is None or written.get(target, 0) >= args.max_per_class:
                    continue
                x, y, bw, bh = det.bounding_box
                x1, y1 = int(x * w), int(y * h)
                x2, y2 = min(w, x1 + det.mask.shape[1]), min(h, y1 + det.mask.shape[0])
                if x1 <= 1 or y1 <= 1 or x2 >= w - 1 or y2 >= h - 1 or min(x2 - x1, y2 - y1) < args.min_px:
                    continue  # coupé par le bord ou trop petit
                mask = det.mask[: y2 - y1, : x2 - x1].astype(np.uint8) * 255
                rgba = np.dstack([img[y1:y2, x1:x2], mask])
                n = written.get(target, 0)
                cv2.imwrite(str(out / f"{target}_{n:04d}.png"), rgba)
                written[target] = n + 1
        print(f"{oi_label} → {target} : {written.get(target, 0)}", flush=True)
    print(f"objets détourés : {written}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
