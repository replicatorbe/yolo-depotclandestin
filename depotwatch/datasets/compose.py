"""Images d'entraînement composées : objets détourés posés sur des images réelles de la scène.

C'est la technique d'augmentation par copier-coller (« copy-paste »), adaptée à la
vidéosurveillance :
- les objets sont posés au sol dans la zone surveillée, avec une taille qui suit la perspective
  (petits au loin, grands près de la caméra) ;
- leur luminosité est accordée au fond, avec une ombre portée légère ;
- l'image entière reçoit le rendu de la caméra : infrarouge de nuit, flou, bruit, compression.

Les étiquettes YOLO sont exactes par construction (boîte englobante des pixels collés).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

from depotwatch.dataset_export import DATASET_CLASSES
from depotwatch.services.images import decode_jpeg


@dataclass(slots=True)
class ComposeConfig:
    zone: list[tuple[float, float]]  # polygone normalisé de la zone surveillée
    near_px: float = 110  # hauteur d'un objet moyen au bas de la zone (près de la caméra)
    far_px: float = 30  # … en haut de la zone (loin)
    scale_jitter: float = 0.3
    max_objects: int = 3
    p_night: float = 0.4
    blur_max: float = 1.2
    jpeg_min: int = 35
    jpeg_max: int = 80

    def height_at(self, y_norm: float) -> float:
        ys = [p[1] for p in self.zone]
        top, bottom = min(ys), max(ys)
        t = 0.0 if bottom == top else min(1.0, max(0.0, (y_norm - top) / (bottom - top)))
        return self.far_px + t * (self.near_px - self.far_px)


def _polygon(zone, w: int, h: int) -> np.ndarray:
    return np.array([[x * w, y * h] for x, y in zone], dtype=np.float32)


def _inside(poly: np.ndarray, x: float, y: float) -> bool:
    return cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0


def _paste(img: np.ndarray, rgba: np.ndarray, x1: int, y1: int) -> np.ndarray | None:
    """Colle l'objet (bord haut-gauche en x1, y1) ; renvoie le masque alpha final (taille image)."""
    h, w = img.shape[:2]
    oh, ow = rgba.shape[:2]
    if x1 < 0 or y1 < 0 or x1 + ow > w or y1 + oh > h:
        return None
    alpha = cv2.GaussianBlur(rgba[:, :, 3].astype(np.float32) / 255.0, (0, 0), 1.0)[..., None]
    obj = rgba[:, :, :3].astype(np.float32)
    region = img[y1 : y1 + oh, x1 : x1 + ow].astype(np.float32)
    # accord de luminosité partiel avec le fond local (l'objet garde son propre ton)
    a = alpha[..., 0] > 0.5
    if a.any():
        gain = float(np.clip((region[a].mean() + 1) / (obj[a].mean() + 1), 0.25, 4.0)) ** 0.3
        obj = np.clip(obj * gain, 0, 255)
    # ombre portée : ellipse floue sous l'objet
    shadow = np.zeros((h, w), np.float32)
    cx, cy = x1 + ow // 2, y1 + oh
    cv2.ellipse(shadow, (cx, min(h - 1, cy)), (max(2, int(ow * 0.45)), max(1, int(oh * 0.08))), 0, 0, 360, 1.0, -1)
    shadow = cv2.GaussianBlur(shadow, (0, 0), max(1.0, ow * 0.06)) * 0.45
    out = img.astype(np.float32) * (1 - shadow[..., None])
    region = out[y1 : y1 + oh, x1 : x1 + ow]
    out[y1 : y1 + oh, x1 : x1 + ow] = region * (1 - alpha) + obj * alpha
    img[:] = np.clip(out, 0, 255).astype(np.uint8)
    mask = np.zeros((h, w), bool)
    mask[y1 : y1 + oh, x1 : x1 + ow] = a
    return mask


def render_camera(img: np.ndarray, cfg: ComposeConfig, rng: np.random.Generator) -> np.ndarray:
    out = img.astype(np.float32)
    if rng.random() < cfg.p_night:  # infrarouge : niveaux de gris, sombre, bruité
        g = cv2.cvtColor(out.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        g = (g**1.6) * 255 * 0.45 + rng.normal(0, 6, g.shape)
        out = np.repeat(np.clip(g, 0, 255)[..., None], 3, axis=2)
    sigma = rng.uniform(0, cfg.blur_max)
    if sigma > 0.2:
        out = cv2.GaussianBlur(out, (0, 0), sigma)
    if rng.random() < 0.5:  # caméra de moindre définition
        h, w = out.shape[:2]
        f = rng.uniform(0.6, 1.0)
        out = cv2.resize(cv2.resize(out, (int(w * f), int(h * f))), (w, h))
    q = int(rng.integers(cfg.jpeg_min, cfg.jpeg_max + 1))
    ok, buf = cv2.imencode(".jpg", np.clip(out, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, q])
    img = decode_jpeg(buf) if ok else None
    return img if img is not None else np.clip(out, 0, 255).astype(np.uint8)


def compose_one(
    background: np.ndarray,
    objects: list[tuple[int, np.ndarray]],
    cfg: ComposeConfig,
    rng: np.random.Generator,
    render: bool = True,
) -> tuple[np.ndarray, list[tuple[int, tuple[float, float, float, float]]]]:
    img = background.copy()
    h, w = img.shape[:2]
    poly = _polygon(cfg.zone, w, h)
    xs, ys = poly[:, 0], poly[:, 1]
    labels = []
    for cls, rgba in objects:
        for _ in range(50):  # quelques essais pour trouver une place au sol dans la zone
            bx, by = rng.uniform(xs.min(), xs.max()), rng.uniform(ys.min(), ys.max())
            target_h = cfg.height_at(by / h) * rng.uniform(1 - cfg.scale_jitter, 1 + cfg.scale_jitter)
            scale = max(4.0, target_h) / rgba.shape[0]
            obj = cv2.resize(rgba, (max(2, int(rgba.shape[1] * scale)), max(2, int(rgba.shape[0] * scale))))
            oh, ow = obj.shape[:2]
            x1, y1 = int(bx - ow / 2), int(by - oh)
            if not (_inside(poly, x1, by) and _inside(poly, x1 + ow, by)):
                continue
            mask = _paste(img, obj, x1, y1)
            if mask is None or not mask.any():
                continue
            yy, xx = np.nonzero(mask)
            labels.append((cls, (xx.min() / w, yy.min() / h, (xx.max() + 1) / w, (yy.max() + 1) / h)))
            break
    return (render_camera(img, cfg, rng) if render else img), labels


def load_cutouts(root: Path) -> dict[str, list[np.ndarray]]:
    """`root/<classe>/*.png` (RGBA) ; seules les classes de la banque sont retenues."""
    out: dict[str, list[np.ndarray]] = {}
    for d in sorted(Path(root).iterdir()):
        if d.is_dir() and d.name in DATASET_CLASSES:
            imgs = [cv2.imread(str(p), cv2.IMREAD_UNCHANGED) for p in sorted(d.glob("*.png"))]
            imgs = [i for i in imgs if i is not None and i.ndim == 3 and i.shape[2] == 4]
            if imgs:
                out[d.name] = imgs
    return out


def write_dataset(
    backgrounds: list[np.ndarray],
    cutouts: dict[str, list[np.ndarray]],
    out: Path,
    n: int,
    cfg: ComposeConfig,
    seed: int = 0,
    prefix: str = "comp",
) -> int:
    rng = np.random.default_rng(seed)
    images, labels = out / "images" / "train", out / "labels" / "train"
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    classes = [c for c in cutouts if cutouts[c]]
    written = 0
    for i in range(n):
        bg = backgrounds[int(rng.integers(len(backgrounds)))]
        objs = []
        for _ in range(int(rng.integers(1, cfg.max_objects + 1))):
            c = classes[int(rng.integers(len(classes)))]
            objs.append((DATASET_CLASSES.index(c), cutouts[c][int(rng.integers(len(cutouts[c])))]))
        img, labs = compose_one(bg, objs, cfg, rng)
        name = f"{prefix}_{i:05d}"
        cv2.imwrite(str(images / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        lines = [
            f"{c} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}" for c, (x1, y1, x2, y2) in labs
        ]
        (labels / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        written += 1
    (out / "data.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(out.resolve()),
                "train": "images/train",
                "val": "images/train",
                "names": dict(enumerate(DATASET_CLASSES)),
            }
        )
    )
    return written
