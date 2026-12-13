"""Compose des images d'entraînement : objets détourés posés sur des images vides de la scène.

    python scripts/compose_cctv.py --backgrounds fonds/ --cutouts datasets/cutouts \\
        --config config/config.yaml --camera cam1 --n 1000 --out datasets/composees

- fonds : images JPEG/PNG de la scène sans déchet (choisies à la main) ;
- objets : PNG RGBA par classe (`<cutouts>/<classe>/*.png`, voir scripts/export_cutouts.py) ;
- zone : polygone « watch » de la caméra dans la configuration (ou --zone x1,y1,x2,y2,…).
Ensuite : python scripts/train.py --data datasets/combined.yaml (après export-dataset --merge-with).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from depotwatch.datasets.compose import ComposeConfig, load_cutouts, write_dataset  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backgrounds", required=True, type=Path)
    p.add_argument("--cutouts", required=True, type=Path)
    p.add_argument("--out", default="datasets/composees", type=Path)
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--config", help="configuration DepotWatch (zone de la caméra)")
    p.add_argument("--camera", help="identifiant de la caméra")
    p.add_argument("--zone", help="polygone normalisé x1,y1,x2,y2,…")
    p.add_argument("--near", type=float, default=110, help="hauteur d'un objet au bas de la zone (px)")
    p.add_argument("--far", type=float, default=30, help="hauteur d'un objet en haut de la zone (px)")
    p.add_argument("--night", type=float, default=0.4, help="part d'images rendues « nuit infrarouge »")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    if args.zone:
        v = [float(x) for x in args.zone.split(",")]
        zone = list(zip(v[::2], v[1::2], strict=True))
    else:
        from depotwatch.config import load_config

        cam = load_config(args.config).camera(args.camera)
        zone = next(z.points for z in cam.zones if z.kind == "watch")
    bgs = [cv2.imread(str(f)) for f in sorted(args.backgrounds.iterdir()) if f.suffix.lower() in (".jpg", ".png")]
    bgs = [b for b in bgs if b is not None]
    cut = load_cutouts(args.cutouts)
    if not bgs or not cut:
        print("il faut au moins une image de fond et un objet détouré")
        return 2
    cfg = ComposeConfig(zone=zone, near_px=args.near, far_px=args.far, p_night=args.night)
    n = write_dataset(bgs, cut, args.out, args.n, cfg, seed=args.seed)
    print(f"{n} images composées dans {args.out} ({', '.join(f'{k}: {len(v)}' for k, v in cut.items())} objets)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
