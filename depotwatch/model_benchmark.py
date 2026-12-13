"""Banc d'essai des modèles de reconnaissance sur un jeu de régions « dépôt / pas dépôt ».

Chaque modèle donne un score par région. On calcule :
- précision et rappel au seuil de production ;
- AUC, c'est-à-dire la probabilité qu'un dépôt ait un score plus haut qu'un non-dépôt ;
- rappel à précision ≥ 90 % (critère principal) ;
- temps par région ;
- les mêmes indicateurs par source.
Règle de choix (`pick_winner`) : rappel à P90 maximal, départage par AUC puis par temps. Un modèle
qui se trompe sur les cas réels est disqualifié.
"""

from __future__ import annotations

import csv
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from depotwatch.models.domain import DetectionKind
from depotwatch.services.detector import classify_label


class Scorer(Protocol):
    name: str
    kind: str
    threshold: float

    def score(self, crop: np.ndarray) -> float: ...


class DetectorScorer:
    """Détecteur YOLO : confiance maximale d'une étiquette d'objet de dépôt sur la région."""

    kind = "détecteur"

    def __init__(self, path: str, threshold: float = 0.25, device: str = "cpu"):
        from ultralytics import YOLO

        self.name, self.threshold, self.device = Path(path).name, threshold, device
        self.model = YOLO(path)

    def score(self, crop: np.ndarray) -> float:
        r = self.model.predict(crop, conf=0.05, verbose=False, device=self.device)[0]
        best = 0.0
        for k, c in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), strict=True):
            if classify_label(r.names[int(k)]) == DetectionKind.OBJECT:
                best = max(best, float(c))
        return best


class JudgeScorer:
    kind = "juge"

    def __init__(self, path: str, threshold: float = 0.5, device: str = "cpu", tta: bool = False):
        from depotwatch.services.judge import Judge

        self.name, self.threshold = Path(path).name + (" +TTA" if tta else ""), threshold
        self.judge = Judge(path, device, tta=tta)

    def score(self, crop: np.ndarray) -> float:
        return self.judge.prob_crop(crop)


def _auc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    pos, neg = scores[labels == 1], scores[labels == 0]
    if not len(pos) or not len(neg):
        return None
    # Mann-Whitney : part des paires (positif, négatif) bien ordonnées, ex aequo = 1/2
    greater = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(greater / (len(pos) * len(neg)))


def _pr(labels: np.ndarray, pred: np.ndarray) -> tuple[float | None, float | None]:
    tp = int(((pred == 1) & (labels == 1)).sum())
    fp = int(((pred == 1) & (labels == 0)).sum())
    fn = int(((pred == 0) & (labels == 1)).sum())
    return (tp / (tp + fp) if tp + fp else None), (tp / (tp + fn) if tp + fn else None)


def evaluate_scores(labels, scores, sources, threshold: float, min_precision: float = 0.9) -> dict:
    y, s, src = np.asarray(labels, int), np.asarray(scores, float), np.asarray(sources)
    precision, recall = _pr(y, (s >= threshold).astype(int))
    best = 0.0
    for t in np.unique(s):
        p, r = _pr(y, (s >= t).astype(int))
        if p is not None and r is not None and p >= min_precision:
            best = max(best, r)
    by_source = {}
    for name in sorted(set(src.tolist())):
        m = src == name
        p, r = _pr(y[m], (s[m] >= threshold).astype(int))
        by_source[name] = {"n": int(m.sum()), "precision": p, "recall": r}
    return {
        "precision": precision,
        "recall": recall,
        "auc": _auc(y, s),
        "recall_at_p90": best,
        "by_source": by_source,
    }


@dataclass(slots=True)
class ModelScore:
    name: str
    kind: str
    threshold: float
    n: int
    metrics: dict
    ms: float
    real_ok: bool = True
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "kind": self.kind,
            "threshold": self.threshold,
            "n": self.n,
            "ms": round(self.ms, 1),
            "real_ok": self.real_ok,
            **self.metrics,
        }


def load_index(index_csv: Path, split: str = "test") -> list[dict]:
    with open(index_csv, newline="") as f:
        return [r for r in csv.DictReader(f) if r["split"] == split]


def benchmark(index_csv: Path, scorers: list, split: str = "test", real_sources=("reel",)) -> list[ModelScore]:
    rows = load_index(Path(index_csv), split)
    crops = [cv2.imread(r["path"]) for r in rows]
    keep = [(r, c) for r, c in zip(rows, crops, strict=True) if c is not None]
    labels = [1 if r["label"] == "depot" else 0 for r, _ in keep]
    sources = [r["source"] for r, _ in keep]
    out = []
    for sc in scorers:
        t0 = time.perf_counter()
        scores = [sc.score(c) for _, c in keep]
        ms = (time.perf_counter() - t0) * 1000 / max(1, len(keep))
        m = evaluate_scores(labels, scores, sources, sc.threshold)
        # cas réels : aucun non-dépôt réel accepté, aucun dépôt réel rejeté au seuil
        real = [(y, s) for y, s, src in zip(labels, scores, sources, strict=True) if src in real_sources]
        real_ok = all((s >= sc.threshold) == bool(y) for y, s in real)
        out.append(
            ModelScore(
                sc.name, sc.kind, sc.threshold, len(keep), m, ms, real_ok, {"real": [(y, round(s, 3)) for y, s in real]}
            )
        )
    return out


def pick_winner(scores: list[ModelScore]) -> ModelScore | None:
    ok = [s for s in scores if s.real_ok] or scores
    if not ok:
        return None
    return max(ok, key=lambda s: (s.metrics.get("recall_at_p90") or 0, s.metrics.get("auc") or 0, -s.ms))


def report_text(scores: list[ModelScore]) -> str:
    def f(v, pct=True):
        return "—" if v is None else (f"{v * 100:.0f} %" if pct else f"{v:.3f}")

    lines = [
        f"{'modèle':28s} {'type':10s} {'n':>5s} {'préc.':>6s} {'rappel':>6s} {'AUC':>6s} {'R@P90':>6s} {'ms':>5s} réels"
    ]
    for s in scores:
        m = s.metrics
        lines.append(
            f"{s.name:28s} {s.kind:10s} {s.n:5d} {f(m['precision']):>6s} {f(m['recall']):>6s} "
            f"{f(m['auc'], False):>6s} {f(m['recall_at_p90']):>6s} {s.ms:5.1f} {'ok' if s.real_ok else 'ÉCHEC'}"
        )
        for src, v in m["by_source"].items():
            lines.append(f"    {src:24s} n={v['n']:4d}  préc. {f(v['precision']):>6s}  rappel {f(v['recall']):>6s}")
    w = pick_winner(scores)
    if w:
        lines.append(f"meilleur : {w.name} ({w.kind})")
    return "\n".join(lines)


def calibrate(labels, scores, target_precision: float = 0.95, max_miss: float = 0.02) -> dict:
    """Seuils du juge : `accept` = plus petit seuil atteignant la précision cible ;
    `reject` = plus grand seuil sous lequel tombent au plus `max_miss` des dépôts."""
    y, s = np.asarray(labels, int), np.asarray(scores, float)
    accept, prec, rec = None, None, None
    for t in np.unique(s):
        p, r = _pr(y, (s >= t).astype(int))
        if p is not None and p >= target_precision:
            accept, prec, rec = float(t), p, r
            break
    if accept is None:  # précision cible inatteignable : seuil le plus exigeant
        accept = float(s.max())
        prec, rec = _pr(y, (s >= accept).astype(int))
    pos = np.sort(s[y == 1])
    reject = float(pos[int(np.floor(max_miss * len(pos)))]) if len(pos) else 0.0
    reject = min(reject, accept)
    missed = float((pos < reject).mean()) if len(pos) else 0.0
    rejected_neg = float((s[y == 0] < reject).mean()) if (y == 0).any() else 0.0
    return {
        "accept": accept,
        "reject": reject,
        "precision": prec,
        "recall": rec,
        "missed_below_reject": missed,
        "negatives_rejected": rejected_neg,
    }
