import csv

import numpy as np

from depotwatch.model_benchmark import ModelScore, benchmark, evaluate_scores, pick_winner


def test_metrics_perfect_and_random():
    labels = [1, 1, 0, 0]
    m = evaluate_scores(labels, [0.9, 0.8, 0.2, 0.1], ["a", "b", "a", "b"], threshold=0.5)
    assert m["auc"] == 1.0 and m["precision"] == 1.0 and m["recall"] == 1.0
    assert m["recall_at_p90"] == 1.0
    assert m["by_source"]["a"] == {"n": 2, "precision": 1.0, "recall": 1.0}
    always = evaluate_scores(labels, [1, 1, 1, 1], ["a"] * 4, threshold=0.5)
    assert always["recall"] == 1.0 and always["precision"] == 0.5 and always["auc"] == 0.5


class Fake:
    name = "fake"
    kind = "test"
    threshold = 0.5

    def score(self, crop):
        return float(crop.mean() > 100)


def test_benchmark_reads_index(tmp_path):
    import cv2

    rows = []
    for i, (val, label) in enumerate([(200, "depot"), (220, "depot"), (20, "fond"), (30, "fond")]):
        p = tmp_path / f"{i}.jpg"
        cv2.imwrite(str(p), np.full((32, 32, 3), val, np.uint8))
        rows.append({"path": str(p), "label": label, "source": "x", "split": "test"})
    rows.append({"path": str(tmp_path / "0.jpg"), "label": "depot", "source": "x", "split": "train"})
    idx = tmp_path / "index.csv"
    with idx.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "label", "source", "split"])
        w.writeheader()
        w.writerows(rows)
    [s] = benchmark(idx, [Fake()])
    assert s.n == 4 and s.metrics["precision"] == 1.0 and s.metrics["recall"] == 1.0


def score(name, r90, auc, ms=1.0, real_ok=True):
    return ModelScore(name, "x", 0.5, 10, {"recall_at_p90": r90, "auc": auc}, ms, real_ok)


def test_pick_winner_rule():
    scores = [score("a", 0.8, 0.95), score("b", 0.9, 0.90), score("c", 0.95, 0.99, real_ok=False)]
    assert pick_winner(scores).name == "b"  # c disqualifié (cas réels), b meilleur rappel à P90
    assert pick_winner([score("a", 0.9, 0.95), score("b", 0.9, 0.97)]).name == "b"  # départage par AUC
