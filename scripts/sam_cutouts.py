"""Détoure automatiquement (SAM) les objets des boîtes annotées : banque YOLO et dépôts réels.

    python scripts/sam_cutouts.py --yolo datasets/depots --out datasets/cutouts-sam --max-per-class 250
    python scripts/sam_cutouts.py --deposits data --out datasets/cutouts-sam

SAM (Segment Anything, version mobile, Apache 2.0) est téléchargé par Ultralytics au premier lancement.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from depotwatch.datasets.cutouts import SamSegmenter, from_deposits, from_yolo  # noqa: E402
from depotwatch.models.repository import DepositRepository  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--yolo", help="banque YOLO (data.yaml + images/ + labels/)")
    p.add_argument("--deposits", action="append", help="data_dir : dépôts qualifiés « vrai dépôt »")
    p.add_argument("--out", default="datasets/cutouts-sam", type=Path)
    p.add_argument("--max-per-class", type=int, default=250)
    p.add_argument("--model", default="mobile_sam.pt")
    args = p.parse_args()
    seg = SamSegmenter(args.model)
    if args.yolo:
        root = Path(args.yolo)
        names = yaml.safe_load((root / "data.yaml").read_text())["names"]
        names = [names[i] for i in sorted(names)] if isinstance(names, dict) else names
        total: dict[str, int] = {}
        for split in ("train", "val"):
            got = from_yolo(
                root / "images" / split,
                root / "labels" / split,
                names,
                args.out,
                seg,
                max(0, args.max_per_class),
                prefix=f"sam-{split}",
            )
            for k, v in got.items():
                total[k] = total.get(k, 0) + v
        print(f"banque YOLO : {total}")
    if args.deposits:
        repos = [DepositRepository(Path(d) / "depotwatch.sqlite3") for d in args.deposits]
        n = from_deposits(repos, [Path(d) / "evidence" for d in args.deposits], args.out, seg)
        print(f"dépôts réels détourés : {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
