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


def mark_object(img: np.ndarray, box: BBox, caption: str) -> None:
    """Cadre rouge épais ; petit objet : cercle en plus, pour qu'il saute aux yeux sur la scène entière."""
    h, w = img.shape[:2]
    b = box.expand(6, w, h)
    cv2.rectangle(img, (b.x1, b.y1), (b.x2, b.y2), RED, 3, cv2.LINE_AA)
    small = max(24, int(0.05 * w))
    if max(b.width, b.height) < small:
        c = ((b.x1 + b.x2) // 2, (b.y1 + b.y2) // 2)
        radius = int(max(b.width, b.height) * 1.3) + max(20, w // 50)
        cv2.circle(img, c, radius, RED, 3, cv2.LINE_AA)
        top = c[1] - radius - 6
        _label(img, caption, max(0, c[0] - 50), top if top > 30 else c[1] + radius + 22, RED)
    else:
        _label(img, caption, b.x1, b.y1, RED)


def render_deposit(frame: np.ndarray, zones: list[ZoneConfig], box: BBox, caption: str) -> np.ndarray:
    img = frame.copy()
    draw_zones(img, zones)
    mark_object(img, box, caption)
    return img


# -- courriel d'alerte (spec 029) -------------------------------------------------

CARD_WIDTH = 1280
TILE = (640, 360)


def _norm_box(bbox: list[float], img: np.ndarray) -> BBox:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = bbox
    return BBox(int(x1 * w), int(y1 * h), max(int(x1 * w) + 1, int(x2 * w)), max(int(y1 * h) + 1, int(y2 * h)))


def _closeup_window(bbox: list[float], aspect: float) -> tuple[float, float, float, float]:
    """Fenêtre de gros plan (coordonnées normalisées, image 16:9) : l'objet et ses alentours."""
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    ww = min(1.0, max(0.14, 4 * (x2 - x1), 4 * (y2 - y1) * aspect))
    wh = min(1.0, ww / aspect)
    ww = wh * aspect if wh == 1.0 else ww
    left = min(max(0.0, cx - ww / 2), 1.0 - ww)
    top = min(max(0.0, cy - wh / 2), 1.0 - wh)
    return left, top, left + ww, top + wh


def _band(img: np.ndarray, text: str, height: int = 30, scale: float = 0.65) -> None:
    cv2.rectangle(img, (0, 0), (img.shape[1] - 1, height), (25, 25, 25), -1)
    cv2.putText(
        img, ascii_text(text), (10, height - 9), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA
    )


def _closeup(img: np.ndarray | None, bbox: list[float], window, caption: str) -> np.ndarray:
    tw, th = TILE
    if img is None:
        tile = np.full((th, tw, 3), 60, np.uint8)
        cv2.putText(
            tile,
            ascii_text("image d'avant indisponible"),
            (150, th // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (220, 220, 220),
            2,
            cv2.LINE_AA,
        )
    else:
        h, w = img.shape[:2]
        left, top, right, bottom = window
        crop = img[
            int(top * h) : max(int(top * h) + 2, int(bottom * h)),
            int(left * w) : max(int(left * w) + 2, int(right * w)),
        ]
        tile = cv2.resize(crop, (tw, th), interpolation=cv2.INTER_CUBIC)
        x1, y1, x2, y2 = bbox
        sx, sy = tw / (right - left), th / (bottom - top)
        box = BBox(
            int((x1 - left) * sx) - 6, int((y1 - top) * sy) - 6, int((x2 - left) * sx) + 6, int((y2 - top) * sy) + 6
        )
        cv2.rectangle(tile, (box.x1, box.y1), (box.x2, box.y2), RED, 3, cv2.LINE_AA)
    _band(tile, caption)
    return tile


def render_alert_card(
    after: np.ndarray,
    before: np.ndarray | None,
    bbox: list[float],
    title: str,
    caption_after: str,
    caption_before: str,
    overview: np.ndarray | None = None,
) -> np.ndarray:
    """Image de synthèse du courriel : bandeau, vue d'ensemble (objet entouré), gros plans avant / après.

    `bbox` normalisée (0-1). `overview` : image annotée (zones) à utiliser comme vue d'ensemble."""
    base = overview if overview is not None else after
    scale = CARD_WIDTH / base.shape[1]
    view = cv2.resize(base, (CARD_WIDTH, int(base.shape[0] * scale)))
    mark_object(view, _norm_box(bbox, view), "OBJET APPARU")

    window = _closeup_window(bbox, 16 / 9)
    row = np.hstack([_closeup(before, bbox, window, caption_before), _closeup(after, bbox, window, caption_after)])
    header = np.zeros((44, CARD_WIDTH, 3), np.uint8)
    _band(header, title, height=43, scale=0.85)
    return np.vstack([header, view, row])
