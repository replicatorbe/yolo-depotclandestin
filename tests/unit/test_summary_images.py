"""Spec 032 : synthèse du matin illustrée (image de synthèse de chaque nouveau dépôt, version HTML)."""

from __future__ import annotations

import dataclasses
from datetime import timedelta

from depotwatch.services.daily_summary import summary_html
from tests.unit.test_alert_email import attachments, email_notifier, smtp, stored_deposit  # noqa: F401

TEXT = """Synthèse DepotWatch du vendredi 25/12
=====================================

Période : du 24/12 07:00 au 25/12 07:00

NOUVEAUX DÉPÔTS : 1
- n° 15 — Bulles — apparu le 24/12 16:01 — électroménager — Incertain (direct)
  http://srv:8080/deposits/15

CAMÉRAS :
- Bulles : en ligne

Interface : http://srv:8080/"""


def deposits(root, n=1):
    first = stored_deposit(root)
    out = [first]
    for i in range(1, n):
        out.append(dataclasses.replace(first, id=15 + i, appeared_at=first.appeared_at + timedelta(minutes=i)))
    return out


def text_for(deps):
    lines = [f"- n° {d.id} — Bulles — apparu le … (direct)\n  http://srv:8080/deposits/{d.id}" for d in deps]
    return TEXT.replace(TEXT.split("NOUVEAUX DÉPÔTS : 1\n")[1].split("\n\nCAMÉRAS")[0], "\n".join(lines))


# -- HTML pur ---------------------------------------------------------------------------------------


def test_html_has_sections_links_and_image_under_its_deposit():
    html = summary_html(TEXT, {15: "abc@depotwatch"})
    assert "<h3>NOUVEAUX DÉPÔTS : 1</h3>" in html and "<h3>CAMÉRAS :</h3>" in html
    assert '<a href="http://srv:8080/deposits/15">' in html
    assert html.index("n° 15") < html.index('src="cid:abc@depotwatch"') < html.index("CAMÉRAS")


def test_html_escapes_text():
    html = summary_html("- objet <script>alert(1)</script>", {})
    assert "<script>" not in html and "&lt;script&gt;" in html


# -- courriel ---------------------------------------------------------------------------------------


def test_summary_email_attaches_and_inlines_each_new_deposit(tmp_path, smtp):  # noqa: F811
    deps = deposits(tmp_path, 2)
    n = email_notifier(tmp_path)
    res = n.notify_text("[DepotWatch] Synthèse", text_for(deps), deposits=deps, camera_names={"cam1": "Bulles"},
                        max_images=6)  # fmt: skip
    assert res == {"email": True}
    msg = smtp[-1]
    assert attachments(msg) == ["depot-15.jpg", "depot-16.jpg"]
    html = msg.get_body(("html",)).get_content()
    cids = [p.get("Content-ID").strip("<>") for p in msg.walk() if p.get("Content-ID")]
    assert len(cids) == 2 and all(f"cid:{c}" in html for c in cids)
    plain = msg.get_body(("plain",)).get_content()
    assert "depot-15.jpg" in plain  # la version texte signale les images jointes


def test_cap_keeps_most_recent_and_says_how_many_remain(tmp_path, smtp):  # noqa: F811
    deps = deposits(tmp_path, 4)
    email_notifier(tmp_path).notify_text("s", text_for(deps), deposits=deps, camera_names={}, max_images=2)
    msg = smtp[-1]
    assert attachments(msg) == ["depot-17.jpg", "depot-18.jpg"]
    assert "2 autres dépôts" in msg.get_body(("plain",)).get_content()


def test_missing_image_still_sends(tmp_path, smtp):  # noqa: F811
    dep = dataclasses.replace(stored_deposit(tmp_path), after_path="cam1/absent.jpg")
    res = email_notifier(tmp_path).notify_text("s", TEXT, deposits=[dep], camera_names={}, max_images=6)
    assert res == {"email": True} and attachments(smtp[-1]) == []


def test_disabled_images_and_no_author(tmp_path, smtp):  # noqa: F811
    deps = deposits(tmp_path)
    email_notifier(tmp_path, attach_author=True).notify_text("s", TEXT, deposits=deps, camera_names={}, max_images=0)
    msg = smtp[-1]
    assert attachments(msg) == []
    email_notifier(tmp_path, attach_author=True).notify_text("s", TEXT, deposits=deps, camera_names={}, max_images=6)
    assert "auteur.jpg" not in attachments(smtp[-1])


def test_text_only_call_unchanged(tmp_path, smtp):  # noqa: F811
    email_notifier(tmp_path).notify_text("s", TEXT)
    msg = smtp[-1]
    assert attachments(msg) == [] and msg.get_body(("plain",)).get_content().startswith("Synthèse DepotWatch")


def test_summary_without_new_deposit_is_still_html(tmp_path, smtp):  # noqa: F811
    email_notifier(tmp_path).notify_text("s", TEXT, deposits=[], camera_names={}, max_images=6)
    msg = smtp[-1]
    assert attachments(msg) == [] and "<h3>CAMÉRAS :</h3>" in msg.get_body(("html",)).get_content()
