#!/usr/bin/env python3
"""Entraîne le modèle spécialisé « objets de dépôt » à partir du jeu préparé.

    python scripts/train.py --data datasets/depots/data.yaml --epochs 50
    python scripts/train.py --data datasets/depots/data.yaml --export openvino   # serveur Intel

Le meilleur modèle est copié dans `models/depots.pt` ; le déclarer ensuite dans la
configuration : `detector.object_model: models/depots.pt`.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--base", default="yolo26n.pt", help="modèle de départ (pré-entraîné COCO)")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default=None, help="cpu | mps | cuda:0 (auto par défaut)")
    p.add_argument("--export", choices=["openvino", "onnx"], default=None)
    p.add_argument("--out", default="models/depots.pt", type=Path)
    args = p.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.base)
    kwargs = dict(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project="runs",
        name="depots",
        exist_ok=True,
        patience=15,
    )
    if args.device:
        kwargs["device"] = args.device
    results = model.train(**kwargs)
    best = Path(results.save_dir) / "weights" / "best.pt"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, args.out)
    print(f"Modèle : {args.out}")
    if args.export:
        exported = YOLO(str(args.out)).export(format=args.export, imgsz=args.imgsz)
        print(f"Export {args.export} : {exported}")


if __name__ == "__main__":
    main()
