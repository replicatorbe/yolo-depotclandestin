"""Spec 026 : courriel de synthèse quotidien (contenu, sujet, une fois par jour, rattrapage, nouvel essai)."""

from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

from depotwatch.config import DailySummaryConfig, NotificationsConfig
from depotwatch.models.domain import Deposit, DepositStatus
from depotwatch.models.repository import DepositRepository
from depotwatch.services.daily_summary import CameraStatus, build_summary, summary_due
from depotwatch.services.detector import NullDetector

NOW = datetime(2026, 12, 17, 7, 0).astimezone()
CAMS = [CameraStatus("cam1", "Bulle à verre", online=True, last_frame_at=NOW - timedelta(seconds=2))]
URL = "http://serveur:8080"


def dep(repo, minutes_ago, status=DepositStatus.CONFIRMED, note=None, label="handbag", camera="cam1"):
    t = NOW - timedelta(minutes=minutes_ago)
    return repo.add(Deposit(camera, status, t - timedelta(minutes=5), t, [0.1, 0.1, 0.2, 0.2], 0.01, t, label=label,
                            note=note))  # fmt: skip


@pytest.fixture
def repo(tmp_path):
    r = DepositRepository(tmp_path / "db.sqlite3")
    yield r
    r.close()


def test_quiet_day_says_nothing_to_report(repo):
    repo.add_crosscheck("2026-12-16", "cam1", NOW - timedelta(hours=4), 616, 0, 0, 0, None, 581.6)
    s = build_summary(repo, CAMS, NOW - timedelta(days=1), NOW, URL)
    assert "rien à signaler" in s.subject.lower()
    assert "17/12" in s.subject
    assert "616 images" in s.text and "aucune proposition" in s.text.lower()
    assert "en ligne" in s.text and "aucun incident" in s.text.lower()


def test_new_live_and_night_deposits_with_links_and_pending_count(repo):
    live = dep(repo, 120)
    night = dep(repo, 240, DepositStatus.TO_REVIEW, note="contrôle croisé du 16/12/2026", label=None)
    dep(repo, 60 * 24 * 3, DepositStatus.TO_REVIEW)  # ancien, encore en attente : compté, pas listé
    dep(repo, 60 * 30, DepositStatus.FALSE_POSITIVE)  # hors période et qualifié : ignoré
    s = build_summary(repo, CAMS, NOW - timedelta(days=1), NOW, URL)
    assert "2 nouveaux dépôts" in s.subject and "3 en attente" in s.subject
    assert f"{URL}/deposits/{live.id}" in s.text and f"{URL}/deposits/{night.id}" in s.text
    assert "direct" in s.text and "contrôle de nuit" in s.text
    assert "sac" in s.text  # libellé en français
    assert s.text.count("/deposits/") == 2


def test_night_check_failure_or_missing_is_reported(repo):
    s = build_summary(repo, CAMS, NOW - timedelta(days=1), NOW, URL)
    assert "pas encore fait" in s.text
    repo.add_crosscheck("2026-12-16", "cam1", NOW - timedelta(hours=4), 0, 0, 0, 0, "ConnectionError", 3.0)
    s = build_summary(repo, CAMS, NOW - timedelta(days=1), NOW, URL)
    assert "échec" in s.text and "ConnectionError" in s.text and "rien à signaler" not in s.subject.lower()


def test_incidents_and_offline_camera(repo):
    repo.add_system_event(NOW - timedelta(hours=23), "problème", "camera:cam1:offline", "caméra Bulle injoignable")
    back = "caméra Bulle : rétabli après 1 h"
    repo.add_system_event(NOW - timedelta(hours=22), "rétabli", "camera:cam1:offline", back)
    repo.add_system_event(NOW - timedelta(days=3), "problème", "disk", "ancien incident")  # hors période
    cams = [CameraStatus("cam1", "Bulle à verre", online=False, last_frame_at=NOW - timedelta(hours=2))]
    s = build_summary(repo, cams, NOW - timedelta(days=1), NOW, URL)
    assert "injoignable" in s.text and "rétabli après 1 h" in s.text and "ancien incident" not in s.text
    assert "hors ligne" in s.text and "rien à signaler" not in s.subject.lower()


def test_no_plate_ever_in_summary(repo):
    d = dep(repo, 30)
    read = SimpleNamespace(source="anpr", car_id="1", ts=NOW, text="1ABC123", country="BEL", direction=None,
                           confidence=0.9, plate_path=None, vehicle_path=None)  # fmt: skip
    pid = repo.add_plate(read)
    repo.link_plates(d.id, [(pid, 1, 0.9, 1.0, "gauche")])
    s = build_summary(repo, CAMS, NOW - timedelta(days=1), NOW, URL)
    assert "1ABC123" not in s.text and "1ABC123" not in s.subject


def test_due_once_a_day_with_catch_up_and_retry(repo):
    cfg = DailySummaryConfig(enabled=True, hour=7)
    morning = NOW.replace(hour=6, minute=59)
    assert not summary_due(cfg, repo, morning, retry_after=None)  # trop tôt
    assert summary_due(cfg, repo, NOW, retry_after=None)
    assert summary_due(cfg, repo, NOW.replace(hour=15), retry_after=None)  # rattrapage le jour même
    assert not summary_due(cfg, repo, NOW, retry_after=NOW + timedelta(minutes=15))  # après un échec : attendre
    repo.mark_summary_sent(NOW.date().isoformat(), NOW)
    assert not summary_due(cfg, repo, NOW.replace(hour=20), retry_after=None)  # déjà envoyée
    assert summary_due(cfg, repo, NOW + timedelta(days=1), retry_after=None)  # lendemain
    assert not summary_due(DailySummaryConfig(), repo, NOW + timedelta(days=2), retry_after=None)  # désactivée


def test_period_starts_at_previous_summary_capped_to_a_week(repo, tmp_path):
    from depotwatch.services.daily_summary import period_start

    assert period_start(repo, NOW) == NOW - timedelta(days=1)  # aucune synthèse précédente
    repo.mark_summary_sent("2026-12-15", NOW - timedelta(days=2))
    assert period_start(repo, NOW) == NOW - timedelta(days=2)  # service arrêté la veille : rien de perdu
    repo.mark_summary_sent("2026-12-01", NOW - timedelta(days=16))
    assert period_start(repo, NOW) == NOW - timedelta(days=2)  # la plus récente compte
    old = DepositRepository(tmp_path / "old.sqlite3")
    old.mark_summary_sent("2026-11-01", NOW - timedelta(days=40))
    assert period_start(old, NOW) == NOW - timedelta(days=7)  # au plus une semaine
    old.close()


def test_config_defaults_and_validation():
    assert NotificationsConfig().daily_summary.enabled is False
    assert NotificationsConfig().daily_summary.hour == 7
    with pytest.raises(ValueError):
        DailySummaryConfig(hour=24)


def test_application_tick_sends_once_and_retries_after_failure(tmp_path, monkeypatch):
    """Planification réelle : envoi, pas de doublon, nouvel essai 15 min après un échec d'envoi."""
    from depotwatch.app import Application
    from tests.integration.test_web import make_cfg

    cfg = make_cfg(tmp_path)
    cfg.notifications.daily_summary = DailySummaryConfig(enabled=True, hour=7)
    app = Application(cfg, detector=NullDetector(), sources={"cam1": object()})
    sent, fail = [], {"n": 1}

    def fake(subject, text, **kw):
        if fail["n"]:
            fail["n"] -= 1
            return {"email": False}
        sent.append(subject)
        return {"email": True}

    monkeypatch.setattr(app.notifier, "notify_text", fake)
    assert app.summary_tick(NOW) is False  # échec : rien de consigné
    assert app.summary_tick(NOW + timedelta(minutes=5)) is False and not sent  # attente avant nouvel essai
    assert app.summary_tick(NOW + timedelta(minutes=16)) is True and len(sent) == 1
    assert app.summary_tick(NOW + timedelta(hours=3)) is False and len(sent) == 1  # une fois par jour
    app.repo.close()


def test_supervision_events_are_recorded(tmp_path):
    from depotwatch.app import Application
    from depotwatch.services.supervisor import SystemEvent
    from tests.integration.test_web import make_cfg

    app = Application(make_cfg(tmp_path), detector=NullDetector(), sources={"cam1": object()})
    app.record_system_events([SystemEvent("problème", "disk", "disque presque plein (5 % libre)")], NOW)
    ev = app.repo.system_events_between(NOW - timedelta(minutes=1), NOW + timedelta(minutes=1))
    assert [(e["kind"], e["label"]) for e in ev] == [("problème", "disque presque plein (5 % libre)")]
    app.repo.close()


def test_camera_not_reported_offline_right_after_service_start(tmp_path):
    """Envoi juste après un redémarrage : même délai de grâce que la supervision (pas de fausse panne)."""
    from depotwatch.app import Application
    from tests.integration.test_web import make_cfg

    app = Application(make_cfg(tmp_path), detector=NullDetector(), sources={"cam1": object()})
    start = app.supervisor.started_at
    assert app.cameras["cam1"].last_frame_at is None
    assert app.camera_statuses(start + timedelta(seconds=5))[0].online  # pas encore d'image : en démarrage
    assert not app.camera_statuses(start + timedelta(minutes=6))[0].online  # toujours rien : hors ligne
    app.repo.close()
