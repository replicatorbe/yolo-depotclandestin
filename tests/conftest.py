from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pytest

from depotwatch.config import RulesConfig, VerificationConfig, ZoneConfig
from depotwatch.models.domain import BBox, Detection, DetectionKind

W, H = 640, 360
T0 = datetime(2026, 1, 1, 22, 0, 0).astimezone()


def background(seed: int = 1) -> np.ndarray:
    """Scène de test : dégradé + texture fixe (comme un sol pavé)."""
    rng = np.random.default_rng(seed)
    base = np.tile(np.linspace(60, 140, W, dtype=np.float32), (H, 1))
    noise = rng.normal(0, 6, (H, W)).astype(np.float32)
    gray = np.clip(base + noise, 0, 255).astype(np.uint8)
    return np.dstack([gray, gray, gray])


def with_rect(img: np.ndarray, box: tuple[int, int, int, int], value: int) -> np.ndarray:
    out = img.copy()
    x1, y1, x2, y2 = box
    out[y1:y2, x1:x2] = value
    return out


def person(box: tuple[int, int, int, int]) -> Detection:
    return Detection("person", 0.9, BBox(*box), DetectionKind.PERSON)


def car(box: tuple[int, int, int, int]) -> Detection:
    return Detection("car", 0.9, BBox(*box), DetectionKind.VEHICLE)


@pytest.fixture
def zones() -> list[ZoneConfig]:
    return [
        ZoneConfig(kind="watch", points=[(0.05, 0.4), (0.95, 0.4), (0.95, 0.95), (0.05, 0.95)]),
        ZoneConfig(kind="exclude", points=[(0.7, 0.4), (0.95, 0.4), (0.95, 0.6), (0.7, 0.6)]),
    ]


@pytest.fixture
def rules() -> RulesConfig:
    return RulesConfig(
        static_seconds=60,
        calm_seconds=4,
        visit_gap_s=5,
        candidate_timeout_s=10,
        clear_seconds=10,
        warmup_seconds=2,
        analysis_width=640,
        min_area_ratio=0.004,
        relearn_seconds=5,
        relearn_max_seconds=60,
        max_frame_gap_s=20,
        degraded_seconds=20,
        quality_learn_s=10,
    )


@pytest.fixture
def verification() -> VerificationConfig:
    return VerificationConfig(history_interval_s=10, history_minutes=10, history_guard_s=5, stability_probe_s=10)


def times(start: datetime, seconds: float, fps: float = 2.0):
    n = int(seconds * fps)
    for i in range(n):
        yield start + timedelta(seconds=i / fps)
