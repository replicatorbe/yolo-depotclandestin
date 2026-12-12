#!/usr/bin/env python3
"""Prépare un jeu de données « objets de dépôt » au format YOLO à partir de sources publiques.

Sources :
- Open Images V7 (Google) — sans compte. Annotations CC BY 4.0, images CC BY 2.0.
  Téléchargement via FiftyOne, à lancer dans un environnement séparé :
  `uvx --with fiftyone --with pyyaml python scripts/prepare_dataset.py`.
- Roboflow Universe (optionnel) — nécessite une clé API (variable ROBOFLOW_API_KEY) et
  l'identifiant du jeu (espace/projet/version). Vérifier la licence de chaque jeu.

Les images ne sont jamais versionnées : elles vont dans `datasets/` (ignoré par git).

Exemples :
    python scripts/prepare_dataset.py --max-per-class 300
    python scripts/prepare_dataset.py --roboflow project-elevate-aogxn/illegal-dumping-detection-2-jslqb/1
"""

from __future__ import annotations

import argparse
import os
import random
import shutil
import sys
from pathlib import Path

# Classes Open Images → classes du modèle spécialisé (plusieurs sources peuvent fusionner).
OPEN_IMAGES_MAP: dict[str, str] = {
    "Tire": "tire",
    "Plastic bag": "plastic_bag",
    "Box": "box",
    "Couch": "furniture",
    "Sofa bed": "furniture",
    "Studio couch": "furniture",
    "Chair": "furniture",
    "Table": "furniture",
    "Cabinetry": "furniture",
    "Bed": "mattress",
    "Refrigerator": "appliance",
    "Washing machine": "appliance",
    "Television": "appliance",
    "Suitcase": "plastic_bag",
    "Luggage and bags": "plastic_bag",
    "Waste container": "waste_container",
}

# Noms fréquents dans les jeux Roboflow « illegal dumping » → classes du modèle.
ROBOFLOW_ALIASES: dict[str, str] = {
    "garbage bag": "garbage_bag",
    "garbage_bag": "garbage_bag",
    "trash bag": "garbage_bag",
    "trash_bags": "garbage_bag",
    "plastic bag": "plastic_bag",
    "cardboard": "box",
    "box": "box",
    "mattress": "mattress",
    "sofa": "furniture",
    "furniture": "furniture",
    "chair": "furniture",
    "table": "furniture",
    "tire": "tire",
    "tyre": "tire",
    "electronics": "appliance",
    "luggage and bags": "plastic_bag",
}


def target_classes() -> list[str]:
    names = sorted(set(OPEN_IMAGES_MAP.values()) | set(ROBOFLOW_ALIASES.values()))
    return names


def export_open_images(out: Path, max_per_class: int, split: str, classes: list[str]) -> int:
    try:
        import fiftyone.zoo as foz
    except ImportError:
        sys.exit("FiftyOne manquant : uvx --with fiftyone --with pyyaml python scripts/prepare_dataset.py ...")

    count = 0
    for oi_label in OPEN_IMAGES_MAP:
        print(f"[Open Images] {oi_label} ({split}, max {max_per_class})…")
        ds = foz.load_zoo_dataset(
            "open-images-v7",
            split=split,
            label_types=["detections"],
            classes=[oi_label],
            max_samples=max_per_class,
            shuffle=True,
            seed=42,
            dataset_name=f"depotwatch-{split}-{oi_label.replace(' ', '_')}",
        )
        for sample in ds:
            dets = sample["ground_truth"].detections if sample["ground_truth"] else []
            lines = []
            for d in dets:
                mapped = OPEN_IMAGES_MAP.get(d.label)
                if mapped is None:
                    continue
                x, y, w, h = d.bounding_box  # relatif, coin haut-gauche
                lines.append(f"{classes.index(mapped)} {x + w / 2:.6f} {y + h / 2:.6f} {w:.6f} {h:.6f}")
            if lines:
                count += write_sample(out, Path(sample.filepath), lines, prefix="oi")
        ds.delete()
    return count


def import_roboflow(out: Path, ref: str, classes: list[str]) -> int:
    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key:
        sys.exit("ROBOFLOW_API_KEY non défini")
    try:
        from roboflow import Roboflow
    except ImportError:
        sys.exit("paquet roboflow manquant : uv pip install roboflow")
    workspace, project, version = ref.split("/")
    tmp = out.parent / f"_rf_{project}"
    Roboflow(api_key=key).workspace(workspace).project(project).version(int(version)).download(
        "yolov8", location=str(tmp)
    )
    import yaml

    meta = yaml.safe_load((tmp / "data.yaml").read_text())
    src_names = meta["names"] if isinstance(meta["names"], list) else list(meta["names"].values())
    count = 0
    for label_file in tmp.rglob("labels/*.txt"):
        img = next((p for p in label_file.parent.parent.joinpath("images").glob(label_file.stem + ".*")), None)
        if img is None:
            continue
        lines = []
        for row in label_file.read_text().splitlines():
            parts = row.split()
            if len(parts) != 5:
                continue  # segmentation ou ligne invalide : ignorée
            mapped = ROBOFLOW_ALIASES.get(src_names[int(parts[0])].lower())
            if mapped:
                lines.append(" ".join([str(classes.index(mapped)), *parts[1:]]))
        if lines:
            count += write_sample(out, img, lines, prefix="rf")
    shutil.rmtree(tmp, ignore_errors=True)
    return count


def write_sample(out: Path, image: Path, lines: list[str], prefix: str) -> int:
    split = "val" if random.random() < 0.15 else "train"
    stem = f"{prefix}_{image.stem}"
    (out / "images" / split).mkdir(parents=True, exist_ok=True)
    (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    shutil.copy2(image, out / "images" / split / f"{stem}{image.suffix}")
    (out / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + "\n")
    return 1


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="datasets/depots", type=Path)
    p.add_argument("--max-per-class", type=int, default=300)
    p.add_argument(
        "--split",
        default="validation",
        choices=["train", "validation", "test"],
        help="validation : métadonnées légères (conseillé pour démarrer) ; train : ~2 Go de métadonnées",
    )
    p.add_argument("--skip-open-images", action="store_true")
    p.add_argument("--roboflow", action="append", default=[], help="espace/projet/version (répétable)")
    args = p.parse_args()

    random.seed(42)
    classes = target_classes()
    args.out.mkdir(parents=True, exist_ok=True)
    total = 0
    if not args.skip_open_images:
        total += export_open_images(args.out, args.max_per_class, args.split, classes)
    for ref in args.roboflow:
        total += import_roboflow(args.out, ref, classes)

    data_yaml = args.out / "data.yaml"
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(classes))
    data_yaml.write_text(f"path: {args.out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n{names}\n")
    print(f"{total} images écrites dans {args.out} — description : {data_yaml}")


if __name__ == "__main__":
    main()
