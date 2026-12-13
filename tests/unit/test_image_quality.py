from datetime import timedelta

import cv2
import numpy as np

from depotwatch.services.image_quality import QualityMonitor
from tests.conftest import T0, background


def gray(img):
    return img[:, :, 0].astype(np.float32)


def feed(q, img, start, seconds, fps=2):
    out = []
    for i in range(int(seconds * fps)):
        out.append(q.update(img, start + timedelta(seconds=i / fps)))
    return out


def test_blur_becomes_degraded_then_recovers(rules):
    q = QualityMonitor(rules)
    sharp = gray(background())
    feed(q, sharp, T0, 30)
    blurred = cv2.GaussianBlur(sharp, (0, 0), 10)
    states = feed(q, blurred, T0 + timedelta(seconds=30), 40)
    assert not states[0].degraded and states[-1].degraded
    assert any(s.event == "degraded" for s in states)
    back = feed(q, sharp, T0 + timedelta(seconds=70), 40)
    assert not back[-1].degraded and any(s.event == "restored" for s in back)


def test_short_glitch_is_not_degraded(rules):
    q = QualityMonitor(rules)
    sharp = gray(background())
    feed(q, sharp, T0, 30)
    states = feed(q, np.zeros_like(sharp), T0 + timedelta(seconds=30), 5)  # 5 s < 20 s
    assert not any(s.degraded for s in states)


def test_dark_but_sharp_night_is_not_degraded(rules):
    q = QualityMonitor(rules)
    day = gray(background())
    feed(q, day, T0, 30)
    night = day * 0.3  # sombre mais net (infrarouge)
    states = feed(q, night, T0 + timedelta(seconds=30), 60)
    assert not states[-1].degraded


def test_black_image_is_degraded(rules):
    q = QualityMonitor(rules)
    feed(q, gray(background()), T0, 30)
    states = feed(q, np.zeros((360, 640), np.float32), T0 + timedelta(seconds=30), 40)
    assert states[-1].degraded
