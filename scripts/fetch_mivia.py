"""Télécharge le jeu public Mivia-IWDD-500 (vidéos de vidéosurveillance de dépôts clandestins).

    uvx gdown --version   # gdown est lancé dans un environnement éphémère (uvx)
    python scripts/fetch_mivia.py [--out datasets/mivia] [--only test]

Source : https://github.com/MiviaLab/IllegalWasteDumping — Greco A., Ricciardi A. V., Sansone C.,
Vento B., « Benchmarking illegal waste dumping detection: a public video dataset and a reference
baseline », Image and Vision Computing 174 (2026) 106125. Licence pas encore fixée par les
auteurs : usage local d'évaluation et d'entraînement, citer l'article.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

FOLDERS = {
    "train": "https://drive.google.com/drive/folders/1DgXQnvK3keGP9BKB-cqpixnKaNLl2746",
    "test": "https://drive.google.com/drive/folders/1OnA3rHn5uKAMEuHsQc11oxueTT-TQQwJ",
}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="datasets/mivia", type=Path)
    p.add_argument("--only", choices=sorted(FOLDERS), action="append")
    args = p.parse_args()
    for name in args.only or sorted(FOLDERS):
        dest = args.out / name
        print(f"→ {name} dans {dest} (les fichiers déjà présents sont conservés)")
        r = subprocess.run(["uvx", "gdown", "--folder", FOLDERS[name], "-O", str(dest)])
        if r.returncode != 0:
            return r.returncode
    print("Index et manifeste : depotwatch mivia-manifest datasets/mivia/test")
    return 0


if __name__ == "__main__":
    sys.exit(main())
