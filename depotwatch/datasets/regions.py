"""Jeu de régions « dépôt / pas dépôt » pour entraîner et évaluer le juge.

Chaque échantillon est découpé exactement comme en production (`classification_region`).
- positifs : objets composés sur la scène, objets Open Images, dépôts réels validés ;
- négatifs : régions vides des mêmes images composées (même rendu caméra), ombres synthétiques,
  structures de la scène (bulles, poubelle, poteau, herbe), fausses alertes réelles.

Pas de fuite entre entraînement et test : les fonds sont partagés par jour, les objets par
empreinte de contenu ; les cas réels ne vont qu'au test.
"""

from __future__ import annotations

import csv
import hashlib
import re
from pathlib import Path

import cv2
import numpy as np

from depotwatch.dataset_export import DATASET_CLASSES
from depotwatch.datasets.compose import ComposeConfig, compose_one
from depotwatch.models.domain import BBox
from depotwatch.services.detector import classification_region

DAY = re.compile(r"\d{4}-\d{2}-\d{2}")


def split_backgrounds(paths: list[str], test_days: list[str]) -> tuple[list[str], list[str]]:
    train, test = [], []
    for p in paths:
        m = DAY.search(Path(p).name)
        (test if m and m.group(0) in test_days else train).append(p)
    return train, test


def split_cutouts(cutouts: dict[str, list[np.ndarray]], test_share: float = 0.2):
    train: dict[str, list[np.ndarray]] = {}
    test: dict[str, list[np.ndarray]] = {}
    for cls, imgs in cutouts.items():
        keyed = sorted(imgs, key=lambda a: hashlib.sha1(a.tobytes()).hexdigest())
        n_test = max(1, round(len(keyed) * test_share)) if len(keyed) > 1 else 0
        test[cls], train[cls] = keyed[:n_test], keyed[n_test:]
    return train, test


def _crop(img: np.ndarray, box: BBox) -> np.ndarray:
    h, w = img.shape[:2]
    r = classification_region(box, w, h)
    return img[r.y1 : r.y2, r.x1 : r.x2]


def _zone_box(cfg: ComposeConfig, w: int, h: int, grow: float = 0.15) -> BBox:
    xs, ys = [p[0] for p in cfg.zone], [p[1] for p in cfg.zone]
    bw, bh = (max(xs) - min(xs)) * w, (max(ys) - min(ys)) * h
    return BBox(
        max(0, int(min(xs) * w - grow * bw)),
        max(0, int(min(ys) * h - grow * bh)),
        min(w, int(max(xs) * w + grow * bw)),
        min(h, int(max(ys) * h + grow * bh)),
    )


def _random_boxes(rng, area: BBox, sizes: list[tuple[int, int]], avoid: list[BBox], n: int) -> list[BBox]:
    out: list[BBox] = []
    for _ in range(n * 20):
        if len(out) >= n:
            break
        bw, bh = sizes[int(rng.integers(len(sizes)))]
        bw, bh = max(12, int(bw * rng.uniform(0.6, 1.4))), max(12, int(bh * rng.uniform(0.6, 1.4)))
        if area.width <= bw or area.height <= bh:
            continue
        x, y = int(rng.integers(area.x1, area.x2 - bw)), int(rng.integers(area.y1, area.y2 - bh))
        b = BBox(x, y, x + bw, y + bh)
        if all(b.intersection(a) == 0 for a in avoid):
            out.append(b)
    return out


def _shadow(img: np.ndarray, box: BBox, rng) -> np.ndarray:
    out = img.astype(np.float32)
    m = np.zeros(img.shape[:2], np.float32)
    cv2.ellipse(
        m,
        ((box.x1 + box.x2) // 2, (box.y1 + box.y2) // 2),
        (box.width // 2, box.height // 2),
        float(rng.uniform(0, 180)),
        0,
        360,
        1.0,
        -1,
    )
    m = cv2.GaussianBlur(m, (0, 0), max(1.0, box.width / 8)) * rng.uniform(0.35, 0.6)
    return np.clip(out * (1 - m[..., None]), 0, 255).astype(np.uint8)


class _Writer:
    def __init__(self, out: Path):
        self.out, self.rows, self.n = out, [], 0

    def add(self, crop: np.ndarray, label: str, source: str, split: str) -> None:
        if crop is None or crop.size == 0 or min(crop.shape[:2]) < 8:
            return
        d = self.out / split / label
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{source}_{self.n:06d}.jpg"
        cv2.imwrite(str(p), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
        self.rows.append({"path": str(p.resolve()), "label": label, "source": source, "split": split})
        self.n += 1


def _composed(writer, backs, cuts, cfg, n, split_of, rng) -> None:
    classes = [c for c in cuts if cuts[c]]
    if not backs or not classes:
        return
    for _ in range(n):
        bg = backs[int(rng.integers(len(backs)))]
        objs = []
        for _ in range(int(rng.integers(1, cfg.max_objects + 1))):
            c = classes[int(rng.integers(len(classes)))]
            objs.append((DATASET_CLASSES.index(c), cuts[c][int(rng.integers(len(cuts[c])))]))
        img, labs = compose_one(bg, objs, cfg, rng)
        h, w = img.shape[:2]
        boxes = [BBox(int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h)) for _, (x1, y1, x2, y2) in labs]
        for b in boxes:
            writer.add(_crop(img, b), "depot", "composee", split_of())
        sizes = [(b.width, b.height) for b in boxes] or [(40, 40)]
        area = _zone_box(cfg, w, h)
        for b in _random_boxes(rng, area, sizes, [x.expand(8, w, h) for x in boxes], 2):
            writer.add(_crop(img, b), "fond", "fond", split_of())
        for b in _random_boxes(rng, area, sizes, [x.expand(8, w, h) for x in boxes], 1):
            writer.add(_crop(_shadow(img, b, rng), b), "fond", "ombre", split_of())


def build_region_dataset(
    out: Path,
    backgrounds: dict[str, list[np.ndarray]],
    cutouts: dict[str, dict[str, list[np.ndarray]]],
    cfg: ComposeConfig,
    n_train: int = 3000,
    n_test: int = 600,
    openimages: list[tuple[Path, Path, str]] | None = None,
    real: list[tuple[np.ndarray, list[float], str, str]] | None = None,
    val_share: float = 0.1,
    seed: int = 0,
) -> dict:
    """`openimages` : (dossier images, dossier labels, split) ; `real` : (image, bbox normalisée, label, source)."""
    rng = np.random.default_rng(seed)
    writer = _Writer(Path(out))

    def train_or_val() -> str:
        return "val" if rng.random() < val_share else "train"

    _composed(writer, backgrounds.get("train", []), cutouts.get("train", {}), cfg, n_train, train_or_val, rng)
    _composed(writer, backgrounds.get("test", []), cutouts.get("test", {}), cfg, n_test, lambda: "test", rng)

    for images_dir, labels_dir, split in openimages or []:
        for lab in sorted(Path(labels_dir).glob("*.txt")):
            img_path = Path(images_dir) / f"{lab.stem}.jpg"
            lines = [ln.split() for ln in lab.read_text().split("\n") if len(ln.split()) == 5]
            if not lines or not img_path.is_file():
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w = img.shape[:2]
            for parts in lines:
                if DATASET_CLASSES[int(parts[0])] == "waste_container":
                    continue
                cx, cy, bw, bh = map(float, parts[1:])
                b = BBox(int((cx - bw / 2) * w), int((cy - bh / 2) * h), int((cx + bw / 2) * w), int((cy + bh / 2) * h))
                writer.add(_crop(img, b), "depot", "open-images", "test" if split == "test" else train_or_val())

    for img, bbox, label, source in real or []:
        h, w = img.shape[:2]
        writer.add(_crop(img, BBox.from_normalized(bbox, w, h)), label, source, "test")

    with open(Path(out) / "index.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["path", "label", "source", "split"])
        wr.writeheader()
        wr.writerows(writer.rows)
    stats: dict = {}
    for r in writer.rows:
        stats.setdefault(r["split"], {}).setdefault(r["label"], 0)
        stats[r["split"]][r["label"]] += 1
    return stats


# -- paires avant / après (juge « paire ») ------------------------------------------------


def _render_pair(before: np.ndarray, after: np.ndarray, cfg: ComposeConfig, seed: int):
    """Même rendu caméra pour l'avant et l'après (même graine), bruit capteur indépendant."""
    from depotwatch.datasets.compose import render_camera

    outs = []
    for img, noise_seed in ((before, seed + 1), (after, seed + 2)):
        r = render_camera(img, cfg, np.random.default_rng(seed))
        n = np.random.default_rng(noise_seed).normal(0, 2, r.shape)
        outs.append(np.clip(r.astype(np.float32) + n, 0, 255).astype(np.uint8))
    return outs


def _pair_crop(before: np.ndarray, after: np.ndarray, box: BBox) -> np.ndarray:
    from depotwatch.services.judge import make_pair

    return make_pair(_crop(before, box), _crop(after, box))


def _composed_pairs(writer, backs, cuts, cfg, n, split_of, rng) -> None:
    from depotwatch.datasets.compose import compose_one

    classes = [c for c in cuts if cuts[c]]
    if not backs or not classes:
        return
    for _ in range(n):
        bg = backs[int(rng.integers(len(backs)))]
        objs = []
        for _ in range(int(rng.integers(1, cfg.max_objects + 1))):
            c = classes[int(rng.integers(len(classes)))]
            objs.append((DATASET_CLASSES.index(c), cuts[c][int(rng.integers(len(cuts[c])))]))
        scene, labs = compose_one(bg, objs, cfg, rng, render=False)
        seed = int(rng.integers(1 << 30))
        before, after = _render_pair(bg, scene, cfg, seed)
        h, w = bg.shape[:2]
        boxes = [BBox(int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h)) for _, (x1, y1, x2, y2) in labs]
        for b in boxes:
            writer.add(_pair_crop(before, after, b), "depot", "composee", split_of())
            writer.add(_pair_crop(after, before, b), "fond", "fantome", split_of())  # objet reparti
        sizes = [(b.width, b.height) for b in boxes] or [(40, 40)]
        area = _zone_box(cfg, w, h)
        avoid = [x.expand(8, w, h) for x in boxes]
        for b in _random_boxes(rng, area, sizes, avoid, 1):
            writer.add(_pair_crop(before, before_noise(before, rng), b), "fond", "rien", split_of())
        for b in _random_boxes(rng, area, sizes, avoid, 1):
            writer.add(_pair_crop(before, _shadow(before, b, rng), b), "fond", "ombre", split_of())
        for b in _random_boxes(rng, area, sizes, avoid, 1):
            lit = np.clip(before.astype(np.float32) * rng.uniform(0.7, 1.3) + rng.uniform(-25, 25), 0, 255)
            writer.add(_pair_crop(before, lit.astype(np.uint8), b), "fond", "lumiere", split_of())


def before_noise(img: np.ndarray, rng) -> np.ndarray:
    return np.clip(img.astype(np.float32) + rng.normal(0, 2, img.shape), 0, 255).astype(np.uint8)


def build_pair_dataset(
    out: Path,
    backgrounds: dict[str, list[np.ndarray]],
    cutouts: dict[str, dict[str, list[np.ndarray]]],
    cfg: ComposeConfig,
    n_train: int = 3000,
    n_test: int = 600,
    real: list[tuple[np.ndarray, np.ndarray, list[float], str, str]] | None = None,
    val_share: float = 0.1,
    seed: int = 0,
) -> dict:
    """Paires [avant, après, différence] ; `real` : (avant, après, bbox normalisée, label, source) → test."""
    rng = np.random.default_rng(seed)
    writer = _Writer(Path(out))

    def train_or_val() -> str:
        return "val" if rng.random() < val_share else "train"

    _composed_pairs(writer, backgrounds.get("train", []), cutouts.get("train", {}), cfg, n_train, train_or_val, rng)
    _composed_pairs(writer, backgrounds.get("test", []), cutouts.get("test", {}), cfg, n_test, lambda: "test", rng)
    for before, after, bbox, label, source in real or []:
        h, w = after.shape[:2]
        if before.shape[:2] != (h, w):
            before = cv2.resize(before, (w, h))
        writer.add(_pair_crop(before, after, BBox.from_normalized(bbox, w, h)), label, source, "test")
    with open(Path(out) / "index.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["path", "label", "source", "split"])
        wr.writeheader()
        wr.writerows(writer.rows)
    stats: dict = {}
    for r in writer.rows:
        stats.setdefault(r["split"], {}).setdefault(r["label"], 0)
        stats[r["split"]][r["label"]] += 1
    return stats


# -- chasse aux pièges (hard negatives) ---------------------------------------------------


def mine_hard_negatives(
    images: list[np.ndarray],
    scorer,
    zone: list[tuple[float, float]],
    out: Path,
    index_csv: Path,
    per_image: int = 3,
    threshold: float = 0.3,
    sizes: list[tuple[int, int]] | None = None,
    n_try: int = 40,
    val_share: float = 0.1,
    seed: int = 0,
) -> int:
    """Zones d'images SANS dépôt que le juge note quand même haut → négatifs d'entraînement (« piege »)."""
    rng = np.random.default_rng(seed)
    sizes = sizes or [(30, 30), (50, 40), (70, 60), (100, 80)]
    rows = []
    for k, img in enumerate(images):
        h, w = img.shape[:2]
        cfg = ComposeConfig(zone=zone)
        area = _zone_box(cfg, w, h, grow=0.0)
        scored = []
        for b in _random_boxes(rng, area, sizes, [], n_try):
            crop = _crop(img, b)
            scored.append((scorer.score(crop), crop))
        for sc, crop in sorted(scored, key=lambda x: -x[0])[:per_image]:
            if sc < threshold:
                break
            split = "val" if rng.random() < val_share else "train"
            d = Path(out) / split / "fond"
            d.mkdir(parents=True, exist_ok=True)
            p = d / f"piege_{hashlib.sha1(crop.tobytes()).hexdigest()[:12]}_{k}.jpg"
            cv2.imwrite(str(p), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
            rows.append({"path": str(p.resolve()), "label": "fond", "source": "piege", "split": split})
    with open(index_csv, "a", newline="") as f:
        csv.DictWriter(f, fieldnames=["path", "label", "source", "split"]).writerows(rows)
    return len(rows)
