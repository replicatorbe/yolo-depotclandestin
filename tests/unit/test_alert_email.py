"""Courriel d'alerte : images annotées pour juger d'un coup d'œil (spec 029)."""

from __future__ import annotations

from datetime import datetime

import cv2
import numpy as np
import pytest

from depotwatch.config import NotificationsConfig
from depotwatch.models.domain import Deposit, DepositStatus
from depotwatch.services import mailer
from depotwatch.services import notifier as mod
from depotwatch.services.notifier import Notifier
from depotwatch.views.renderer import RED, render_alert_card

NOW = datetime(2026, 1, 1, 16, 40, 36).astimezone()
BOX = [0.69, 0.35, 0.72, 0.39]  # petit objet (≈ 0,1 % de l'image)


def scene(with_object: bool) -> np.ndarray:
    img = np.full((720, 1280, 3), 110, np.uint8)
    cv2.rectangle(img, (100, 500), (400, 700), (90, 90, 90), -1)
    if with_object:
        cv2.rectangle(img, (890, 255), (918, 278), (200, 200, 60), -1)
    return img


def red_pixels(img: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> int:
    part = img[y1:y2, x1:x2].astype(int)
    b, g, r = part[..., 0], part[..., 1], part[..., 2]
    return int(((r > 180) & (g < 90) & (b < 90)).sum())


# -- rendu --------------------------------------------------------------------


def test_card_shows_overview_and_before_after_closeups():
    card = render_alert_card(scene(True), scene(False), BOX, "Depot suspect n 15", "APRES 16:40:36", "AVANT")
    h, w = card.shape[:2]
    assert w == 1280 and h > 720 + 300  # bandeau + vue d'ensemble + gros plans
    assert RED == (40, 40, 230)
    # le cadre rouge apparaît dans la vue d'ensemble et dans chacun des deux gros plans
    top = card[: h - 360]
    assert red_pixels(top, 0, 0, w, top.shape[0]) > 200
    assert red_pixels(card, 0, h - 360, w // 2, h) > 100
    assert red_pixels(card, w // 2, h - 360, w, h) > 100


def test_small_object_gets_a_visible_marker():
    card = render_alert_card(scene(True), scene(False), BOX, "t", "a", "b")
    plain = render_alert_card(scene(True), scene(False), [0.1, 0.1, 0.6, 0.6], "t", "a", "b")
    # petit objet : cercle en plus du cadre, donc nettement plus de rouge que son seul contour
    x1, y1, x2, y2 = int(0.69 * 1280), int(0.35 * 720), int(0.72 * 1280), int(0.39 * 720)
    contour = 2 * ((x2 - x1) + (y2 - y1)) * 4
    assert red_pixels(card, 0, 0, 1280, 900) > 2 * contour
    assert plain.shape == card.shape


def test_card_without_before_image():
    card = render_alert_card(scene(True), None, BOX, "t", "APRES", "AVANT")
    assert card.shape[1] == 1280
    assert red_pixels(card, 0, card.shape[0] - 360, 1280, card.shape[0]) > 100


def test_card_handles_before_image_of_another_size():
    before = cv2.resize(scene(False), (640, 360))
    card = render_alert_card(scene(True), before, BOX, "t", "a", "b")
    assert red_pixels(card, 0, card.shape[0] - 360, 640, card.shape[0]) > 50


# -- courriel -----------------------------------------------------------------


class FakeSMTP:
    sent: list = []

    def __init__(self, *a, **kw):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def starttls(self):
        pass

    def login(self, *a):
        pass

    def send_message(self, msg):
        FakeSMTP.sent.append(msg)


@pytest.fixture
def smtp(monkeypatch):
    FakeSMTP.sent = []
    monkeypatch.setattr(mailer.smtplib, "SMTP", FakeSMTP)
    return FakeSMTP.sent


def email_notifier(root, **email) -> Notifier:
    cfg = NotificationsConfig.model_validate(
        {"email": {"enabled": True, "host": "smtp.test", "sender": "dw@test", "recipients": ["a@test"], **email}}
    )
    return Notifier(cfg, evidence_root=root, public_url="http://srv:8080")


def stored_deposit(root, *, before=True, timeline=True, annotated=True) -> Deposit:
    folder = root / "cam1" / "2026-01-01" / "164036"
    folder.mkdir(parents=True)
    cv2.imwrite(str(folder / "apres.jpg"), scene(True))
    if before:
        cv2.imwrite(str(folder / "avant.jpg"), scene(False))
    if annotated:
        cv2.imwrite(str(folder / "annotee.jpg"), scene(True))
    if timeline:
        cv2.imwrite(str(folder / "frise.jpg"), np.zeros((240, 960, 3), np.uint8))
    cv2.imwrite(str(folder / "auteur.jpg"), scene(True))
    rel = "cam1/2026-01-01/164036/"
    return Deposit(
        id=15,
        camera_id="cam1",
        status=DepositStatus.CONFIRMED,
        appeared_at=NOW,
        confirmed_at=NOW,
        bbox=BOX,
        area_ratio=0.008,
        updated_at=NOW,
        after_path=rel + "apres.jpg",
        before_path=rel + "avant.jpg" if before else None,
        annotated_path=rel + "annotee.jpg" if annotated else None,
        timeline_path=rel + "frise.jpg" if timeline else None,
        author_path=rel + "auteur.jpg",
        verification="nouveau · auteur probable : personne arrivée 16:40:09, au contact 16:40:24 · juge : dépôt 0.92",
    )


def attachments(msg) -> list[str]:
    return [p.get_filename() for p in msg.iter_attachments()]


def test_email_has_inline_card_and_several_images(tmp_path, smtp):
    dep = stored_deposit(tmp_path)
    assert email_notifier(tmp_path).notify(dep, "Bulles") == {"email": True}
    msg = smtp[-1]
    assert attachments(msg) == ["synthese.jpg", "annotee.jpg", "frise.jpg", "apres.jpg"]
    html = msg.get_body(("html",)).get_content()
    plain = msg.get_body(("plain",)).get_content()
    related = [p for p in msg.walk() if p.get("Content-ID")]
    assert len(related) == 1 and related[0].get("Content-ID").strip("<>") in html
    for text in (plain, html):
        assert "cadre rouge" in text
        assert "auteur probable" in text
        assert "http://srv:8080/deposits/15" in text


def test_email_with_missing_images_still_sent(tmp_path, smtp):
    dep = stored_deposit(tmp_path, before=False, timeline=False, annotated=False)
    assert email_notifier(tmp_path).notify(dep, "Bulles") == {"email": True}
    assert attachments(smtp[-1]) == ["synthese.jpg", "apres.jpg"]


def test_unreadable_after_image_falls_back_to_plain_email(tmp_path, smtp):
    dep = stored_deposit(tmp_path)
    (tmp_path / dep.after_path).write_bytes(b"pas une image")
    assert email_notifier(tmp_path).notify(dep, "Bulles") == {"email": True}
    msg = smtp[-1]
    assert "synthese.jpg" not in attachments(msg)
    assert "Dépôt suspect" in msg.get_body(("plain",)).get_content()


def test_render_error_does_not_block_the_email(tmp_path, smtp, monkeypatch):
    dep = stored_deposit(tmp_path)

    def boom(*a, **kw):
        raise ValueError("rendu")

    monkeypatch.setattr(mod, "render_alert_card", boom)
    assert email_notifier(tmp_path).notify(dep, "Bulles") == {"email": True}
    assert attachments(smtp[-1]) == ["annotee.jpg", "frise.jpg", "apres.jpg"]


def test_author_image_only_when_enabled(tmp_path, smtp):
    dep = stored_deposit(tmp_path)
    email_notifier(tmp_path).notify(dep, "Bulles")
    assert "auteur.jpg" not in attachments(smtp[-1])
    email_notifier(tmp_path, attach_author=True).notify(dep, "Bulles")
    assert attachments(smtp[-1])[-1] == "auteur.jpg"


def test_author_enabled_but_missing(tmp_path, smtp):
    dep = stored_deposit(tmp_path)
    dep.author_path = None
    assert email_notifier(tmp_path, attach_author=True).notify(dep, "Bulles") == {"email": True}
    assert "auteur.jpg" not in attachments(smtp[-1])
