"""Convertit des fichiers H.264 bruts (exports de VMS) en MP4 lisible, à la cadence réelle.

    python scripts/h264_to_mp4.py block*.blk -o sortie.mp4 --fps 1.43
    python scripts/h264_to_mp4.py block*.blk -o sortie.mp4 --start 2026-12-12T23:40:10 --end 2026-12-12T23:54:05

Sans --start, l'heure de début est lue dans l'en-tête FILETIME du premier fichier si elle existe.
La vidéo produite se rejoue avec `depotwatch replay … --start <heure>` ou dans un manifeste d'évaluation.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from depotwatch.datasets.h264 import convert, filetime_start  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("-o", "--out", required=True, type=Path)
    p.add_argument("--fps", type=float)
    p.add_argument("--start", type=datetime.fromisoformat)
    p.add_argument("--end", type=datetime.fromisoformat)
    args = p.parse_args()
    files = sorted(args.files, key=lambda f: (len(f.name), f.name))
    start = args.start or filetime_start(files[0])
    res = convert(files, args.out, fps=args.fps, start=start, end=args.end)
    print(
        f"{res.path} : {res.frames} images, {res.fps:.3f} i/s, {res.duration_s:.0f} s"
        + (f", début {start}" if start else "")
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
