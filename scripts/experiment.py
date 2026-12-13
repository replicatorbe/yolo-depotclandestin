"""Entraîne plusieurs variantes de modèles, les passe au banc d'essai et installe les meilleures.

    python scripts/experiment.py --regions datasets/regions --det-data datasets/combined-v3.yaml \\
        --variants judge-n,judge-s,det-s,det-m --baseline models/depots-v2.pt --epochs 60

- judge-n / judge-s : classifieur « dépôt / pas dépôt » (YOLO26 classification, 224 px) sur le jeu de régions ;
- det-n / det-s / det-m : détecteur d'objets de dépôt (YOLO26, 640 px) sur la banque combinée.
Règle de choix : rappel maximal à précision ≥ 90 % sur les régions de test, départage par l'AUC puis
le temps ; un modèle qui se trompe sur un cas réel est disqualifié (depotwatch.model_benchmark).
Les gagnants sont copiés dans models/judge-best.pt et models/depots-best.pt, le rapport dans bench/experiment.json.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from depotwatch.model_benchmark import (  # noqa: E402
    DetectorScorer,
    JudgeScorer,
    benchmark,
    pick_winner,
    report_text,
)


def train(variant: str, args) -> Path:
    from ultralytics import YOLO

    kind, size = variant.split("-")
    project = Path(args.runs).resolve()
    if kind == "judge":
        model = YOLO(args.init or f"yolo26{size}-cls.pt")
        extra = {}
        if args.pair:  # couches [avant, après, différence] : pas de retouche de couleur qui les mélangerait
            extra = {"hsv_h": 0.0, "hsv_s": 0.0, "hsv_v": 0.0, "auto_augment": None}
        model.train(
            **extra,
            data=str(Path(args.regions).resolve()),
            epochs=args.epochs,
            imgsz=224,
            batch=64,
            device=args.device,
            patience=args.patience,
            project=str(project),
            name=variant,
            exist_ok=True,
            verbose=False,
            plots=False,
        )
    else:
        model = YOLO(f"yolo26{size}.pt")
        model.train(
            data=str(Path(args.det_data).resolve()),
            epochs=args.epochs,
            imgsz=640,
            batch=16,
            device=args.device,
            patience=args.patience,
            copy_paste=0.3,
            project=str(project),
            name=variant,
            exist_ok=True,
            verbose=False,
            plots=False,
        )
    best = project / variant / "weights" / "best.pt"
    if not best.is_file():
        raise FileNotFoundError(best)
    return best


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--regions", default="datasets/regions")
    p.add_argument("--det-data", default="datasets/combined-v3.yaml")
    p.add_argument("--variants", default="judge-n,judge-s,det-s")
    p.add_argument("--baseline", action="append", default=[], help="détecteur existant à comparer")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--device", default="mps")
    p.add_argument("--runs", default="runs/experiment")
    p.add_argument("--skip-train", action="store_true", help="réutiliser les poids déjà entraînés")
    p.add_argument("--init", help="poids de départ du juge (affiner un juge existant)")
    p.add_argument("--pair", action="store_true", help="jeu de paires avant / après (juge « paire »)")
    p.add_argument("--best-name", default="judge-best.pt", help="nom du meilleur juge copié dans models/")
    args = p.parse_args()

    trained = {}
    for v in [x for x in args.variants.split(",") if x]:
        best = Path(args.runs) / v / "weights" / "best.pt"
        trained[v] = best if args.skip_train and best.is_file() else train(v, args)
        print(f"{v} : {trained[v]}", flush=True)

    scorers = []
    for v, w in trained.items():
        sc = JudgeScorer(str(w)) if v.startswith("judge") else DetectorScorer(str(w))
        sc.name = v
        scorers.append(sc)
    scorers += [DetectorScorer(b) for b in args.baseline]
    index = Path(args.regions) / "index.csv"
    scores = benchmark(index, scorers)
    print(report_text(scores))

    out = {"scores": [s.to_dict() for s in scores]}
    Path("models").mkdir(exist_ok=True)
    groups = {"judge": [s for s in scores if s.kind == "juge"], "det": [s for s in scores if s.kind == "détecteur"]}
    for kind, group in groups.items():
        w = pick_winner(group)
        if w is None:
            continue
        out[f"best_{kind}"] = w.name
        src = trained.get(w.name) or next((Path(b) for b in args.baseline if Path(b).name == w.name), None)
        if src is not None:
            dst = Path("models") / (args.best_name if kind == "judge" else "depots-best.pt")
            shutil.copyfile(src, dst)
            print(f"meilleur {kind} : {w.name} → {dst}")
    Path("bench").mkdir(exist_ok=True)
    Path(f"bench/experiment{'-pair' if args.pair else ''}.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False)
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
