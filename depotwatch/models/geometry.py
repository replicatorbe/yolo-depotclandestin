"""Conversion des zones normalisées en masques binaires."""

from __future__ import annotations

from collections.abc import Iterable

import cv2
import numpy as np

from depotwatch.config import ZoneConfig


def polygon_to_pixels(points: Iterable[tuple[float, float]], width: int, height: int) -> np.ndarray:
    return np.array([[round(x * (width - 1)), round(y * (height - 1))] for x, y in points], dtype=np.int32)


def build_masks(zones: list[ZoneConfig], width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """Retourne (masque surveillé net, masque surveillé brut) en uint8 0/255.

    Le masque net = zones « watch » moins zones « exclude ».
    """
    watch = np.zeros((height, width), dtype=np.uint8)
    exclude = np.zeros_like(watch)
    for zone in zones:
        pts = polygon_to_pixels(zone.points, width, height)
        cv2.fillPoly(watch if zone.kind == "watch" else exclude, [pts], 255)
    net = cv2.bitwise_and(watch, cv2.bitwise_not(exclude))
    return net, watch


def expanded_mask(mask: np.ndarray, ratio: float) -> np.ndarray:
    """Élargit un masque d'une marge proportionnelle à la taille de l'image."""
    if ratio <= 0:
        return mask.copy()
    h, w = mask.shape[:2]
    k = max(3, int(max(w, h) * ratio) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.dilate(mask, kernel)


def bbox_overlaps_mask(mask: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> bool:
    h, w = mask.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return False
    return bool(mask[y1:y2, x1:x2].any())
