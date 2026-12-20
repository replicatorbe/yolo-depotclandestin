"""Décodage des images JPEG (tampon de preuves, enregistrements, fichiers de preuve)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def decode_jpeg(data: bytes | bytearray | memoryview | np.ndarray | None) -> np.ndarray | None:
    """Image couleur (BGR), ou None si la donnée est absente, vide ou illisible. Ne lève jamais."""
    if data is None or len(data) == 0:
        return None
    try:
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        return None


def read_jpeg(path: Path) -> np.ndarray | None:
    """Image d'un fichier, ou None s'il est absent ou illisible."""
    try:
        return decode_jpeg(path.read_bytes())
    except OSError:
        return None
