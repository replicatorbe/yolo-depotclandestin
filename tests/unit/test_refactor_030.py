"""Spec 030 : différence calculée une fois par image ; envoi de courriel et décodage JPEG uniques."""

from __future__ import annotations

from email.message import EmailMessage

import cv2
import numpy as np
import pytest

from depotwatch.config import EmailConfig
from depotwatch.models.domain import BBox
from depotwatch.services import mailer
from depotwatch.services.images import decode_jpeg, read_jpeg
from depotwatch.services.scene_monitor import SceneMonitor
from tests.conftest import H, W


def scene(seed: int, level: int = 110) -> np.ndarray:
    rng = np.random.default_rng(seed)
    g = np.clip(level + rng.normal(0, 6, (H, W, 3)), 0, 255).astype(np.uint8)
    g[200:240, 100:150] = (220, 100, 62)
    return g


def fresh_difference(mon: SceneMonitor, gray: np.ndarray) -> np.ndarray:
    """Calcul de référence, sans mémoire (même formule que l'ancien code)."""
    diff = cv2.absdiff(gray, mon.reference)
    c = mon.chroma
    if c is not None and mon.chroma_ref is not None and mon.chroma_ref.shape == c.shape:
        d = c - mon.chroma_ref
        diff = np.maximum(diff, mon.rules.chroma_gain * np.sqrt(d[..., 0] ** 2 + d[..., 1] ** 2))
    return diff


@pytest.fixture
def counted(zones, rules, monkeypatch):
    mon = SceneMonitor(zones, rules, W, H)
    calls = []
    real = SceneMonitor._compute_difference

    def spy(self, gray, chroma):
        calls.append(1)
        return real(self, gray, chroma)

    monkeypatch.setattr(SceneMonitor, "_compute_difference", spy)
    mon.set_reference(mon.preprocess(scene(1, 105)))
    return mon, calls


# -- E1 : différence mémorisée ------------------------------------------------------------------


def test_difference_computed_once_per_frame(counted):
    mon, calls = counted
    g = mon.preprocess(scene(2))
    mon.detect_changes(g)
    mon.blend_reference(g, 0.02, [])
    assert len(calls) == 1


def test_new_frame_recomputes(counted):
    mon, calls = counted
    for seed in (2, 3, 4):
        g = mon.preprocess(scene(seed))
        mon.detect_changes(g)
    assert len(calls) == 3


@pytest.mark.parametrize("change", ["absorb", "blend", "set_reference"])
def test_reference_change_invalidates(counted, change):
    mon, calls = counted
    g = mon.preprocess(scene(2))
    mon.detect_changes(g)
    if change == "absorb":
        mon.absorb(g, BBox(100, 200, 150, 240))
    elif change == "blend":
        mon.blend_reference(g, 0.5, [], selective=False)
    else:
        mon.set_reference(g)
    fg = mon.foreground(g)
    assert len(calls) >= 2
    expected = (fresh_difference(mon, g) > mon.rules.diff_threshold).astype(np.uint8) * 255
    expected = cv2.bitwise_and(expected, mon.mask)
    expected = cv2.morphologyEx(expected, cv2.MORPH_OPEN, mon._open_k)
    expected = cv2.morphologyEx(expected, cv2.MORPH_CLOSE, mon._close_k)
    assert np.array_equal(fg, expected)


def test_results_identical_to_uncached_over_a_sequence(zones, rules):
    a, b = SceneMonitor(zones, rules, W, H), SceneMonitor(zones, rules, W, H)
    for mon in (a, b):
        mon.set_reference(mon.preprocess(scene(1, 105)))
    for seed in range(2, 12):
        frame = scene(seed, 105 + seed)
        ga, gb = a.preprocess(frame), b.preprocess(frame)
        ra = a.detect_changes(ga)
        b._diff_cache = None  # b recalcule toujours
        rb = b.detect_changes(gb)
        assert ra == rb
        a.blend_reference(ga, 0.05, [BBox(10, 10, 40, 40)])
        b._diff_cache = None
        b.blend_reference(gb, 0.05, [BBox(10, 10, 40, 40)])
        assert np.array_equal(a.reference, b.reference)
        assert np.array_equal(a.chroma_ref, b.chroma_ref)


def test_gray_only_frames_still_cached(zones, rules, monkeypatch):
    mon = SceneMonitor(zones, rules, W, H)
    calls = []
    real = SceneMonitor._compute_difference
    monkeypatch.setattr(SceneMonitor, "_compute_difference", lambda s, g, c: calls.append(1) or real(s, g, c))
    gray1 = np.full((H, W), 100, np.uint8)
    mon.set_reference(mon.preprocess(gray1))
    g = mon.preprocess(np.full((H, W), 140, np.uint8))
    mon.detect_changes(g)
    mon.blend_reference(g, 0.02, [])
    assert len(calls) == 1


# -- E3 : send_mail -----------------------------------------------------------------------------


class FakeSMTP:
    log: list = []

    def __init__(self, host, port, timeout):
        FakeSMTP.log.append(("connect", host, port, timeout))

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def starttls(self):
        FakeSMTP.log.append(("starttls",))

    def login(self, user, password):
        FakeSMTP.log.append(("login", user))

    def send_message(self, msg):
        FakeSMTP.log.append(("send", msg["Subject"]))


@pytest.fixture
def smtp(monkeypatch):
    FakeSMTP.log = []
    monkeypatch.setattr(mailer.smtplib, "SMTP", FakeSMTP)
    return FakeSMTP.log


def message() -> EmailMessage:
    msg = EmailMessage()
    msg["Subject"] = "essai"
    msg.set_content("x")
    return msg


def test_send_mail_with_starttls_and_login(smtp):
    cfg = EmailConfig(host="smtp.test", port=587, username="u", password="p")
    mailer.send_mail(cfg, message())
    assert smtp == [("connect", "smtp.test", 587, 20), ("starttls",), ("login", "u"), ("send", "essai")]


def test_send_mail_without_tls_or_credentials(smtp):
    mailer.send_mail(EmailConfig(host="relais", port=25, starttls=False), message())
    assert smtp == [("connect", "relais", 25, 20), ("send", "essai")]


def test_smtp_only_used_through_the_mailer():
    from pathlib import Path

    root = Path(__file__).resolve().parents[2] / "depotwatch"
    users = [p.relative_to(root).as_posix() for p in root.rglob("*.py") if "smtplib.SMTP(" in p.read_text()]
    assert users == ["services/mailer.py"]


# -- E4 : decode_jpeg ---------------------------------------------------------------------------


def test_decode_jpeg_valid_empty_and_garbage(tmp_path):
    img = np.full((20, 30, 3), 90, np.uint8)
    data = cv2.imencode(".jpg", img)[1].tobytes()
    out = decode_jpeg(data)
    assert out is not None and out.shape == (20, 30, 3)
    assert decode_jpeg(b"") is None
    assert decode_jpeg(None) is None
    assert decode_jpeg(b"pas une image") is None
    assert decode_jpeg(cv2.imencode(".jpg", img)[1]).shape == (20, 30, 3)  # tampon numpy
    p = tmp_path / "a.jpg"
    p.write_bytes(data)
    assert read_jpeg(p).shape == (20, 30, 3)
    assert read_jpeg(tmp_path / "absent.jpg") is None


def test_imdecode_only_in_images_module():
    from pathlib import Path

    root = Path(__file__).resolve().parents[2] / "depotwatch"
    users = [p.relative_to(root).as_posix() for p in root.rglob("*.py") if "cv2.imdecode(" in p.read_text()]
    assert users == ["services/images.py"]
