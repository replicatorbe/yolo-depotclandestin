"""Rendu des images annotées (vue « image » du MVC)."""

from __future__ import annotations

import unicodedata
from collections.abc import Iterable

import cv2
import numpy as np

from depotwatch.config import ZoneConfig
from depotwatch.models.domain import BBox, Detection, DetectionKind
from depotwatch.models.geometry import polygon_to_pixels

GREEN = (80, 200, 80)
RED = (40, 40, 230)
ORANGE = (0, 160, 255)
BLUE = (230, 150, 40)
GREY = (160, 160, 160)


def ascii_text(text: str) -> str:
    """Les polices OpenCV ne gèrent pas les accents."""
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()


def _label(img: np.ndarray, text: str, x: int, y: int, color: tuple[int, int, int]) -> None:
    text = ascii_text(text)
    font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
    (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
    y = max(th + 4, y)
    cv2.rectangle(img, (x, y - th - 4), (x + tw + 4, y), color, -1)
    cv2.putText(img, text, (x + 2, y - 3), font, scale, (255, 255, 255), thick, cv2.LINE_AA)


def draw_zones(img: np.ndarray, zones: Iterable[ZoneConfig]) -> None:
    h, w = img.shape[:2]
    overlay = img.copy()
    for z in zones:
        pts = polygon_to_pixels(z.points, w, h)
        color = GREEN if z.kind == "watch" else GREY
        cv2.fillPoly(overlay, [pts], color)
        cv2.polylines(img, [pts], True, color, 2, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.15, img, 0.85, 0, dst=img)


def draw_box(
    img: np.ndarray, box: BBox, color: tuple[int, int, int], text: str | None = None, thickness: int = 2
) -> None:
    cv2.rectangle(img, (box.x1, box.y1), (box.x2, box.y2), color, thickness, cv2.LINE_AA)
    if text:
        _label(img, text, box.x1, box.y1, color)


def render_live(
    frame: np.ndarray,
    zones: list[ZoneConfig],
    detections: list[Detection],
    candidates: list[tuple[BBox, str]],
    deposits: list[BBox],
    status: str,
) -> np.ndarray:
    """`detections`, `candidates`, `deposits` en coordonnées de l'image `frame`."""
    img = frame.copy()
    draw_zones(img, zones)
    for d in detections:
        if d.kind in (DetectionKind.PERSON, DetectionKind.VEHICLE):
            draw_box(img, d.bbox, BLUE, f"{d.label} {d.confidence:.0%}")
    for box, text in candidates:
        draw_box(img, box, ORANGE, text)
    for box in deposits:
        draw_box(img, box, RED, "DEPOT", 3)
    _label(img, status, 8, 24, (60, 60, 60))
    return img


def render_deposit(frame: np.ndarray, zones: list[ZoneConfig], box: BBox, caption: str) -> np.ndarray:
    img = frame.copy()
    draw_zones(img, zones)
    draw_box(img, box.expand(6, img.shape[1], img.shape[0]), RED, caption, 3)
    return img
