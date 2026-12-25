"""Assemblage de l'application : configuration → services → contrôleurs → interface web."""

from __future__ import annotations

import logging
import threading
from datetime import datetime, timedelta

from depotwatch.config import AppConfig
from depotwatch.controllers.camera_controller import CameraController
from depotwatch.controllers.web_controller import create_app
from depotwatch.models.repository import DepositRepository
from depotwatch.services.detector import Detector, NullDetector, YoloDetector
from depotwatch.services.evidence import EvidenceStore
from depotwatch.services.notifier import Notifier, record_result
from depotwatch.services.retention import purge
from depotwatch.services.video_source import LiveSource

log = logging.getLogger(__name__)


def build_detector(cfg: AppConfig, enabled: bool = True) -> Detector:
    if not enabled:
        log.warning("détecteur désactivé : les personnes/véhicules ne sont pas reconnus")
        return NullDetector()
    d = cfg.detector
    return YoloDetector(d.model, d.device, d.confidence, d.imgsz, d.object_model)


def build_judge(cfg: AppConfig):
    """Juge « dépôt / pas dépôt » optionnel (detector.judge_model)."""
    if not cfg.detector.judge_model:
        return None
    from depotwatch.services.judge import Judge

    d = cfg.detector
    return Judge(d.judge_model, d.device, mode=d.judge_mode, tta=d.judge_tta)


class Application:
    def __init__(self, cfg: AppConfig, detector: Detector | None = None, sources: dict | None = None):
        self.cfg = cfg
        cfg.data_dir.mkdir(parents=True, exist_ok=True)
        self.repo = DepositRepository(cfg.db_path)
        self.store = EvidenceStore(cfg.evidence_dir)
        self.detector = detector or build_detector(cfg)
        self.judge = build_judge(cfg) if detector is None or cfg.detector.judge_model else None
        self.notifier = Notifier(
            cfg.notifications, cfg.evidence_dir, cfg.web.public_url, on_result=record_result(self.repo)
        )
        sources = sources or {}
        self.cameras = {
            cam.id: CameraController(
                cam,
                sources.get(cam.id) or LiveSource(cam.url),
                self.detector,
                self.repo,
                self.store,
                self.notifier,
                cfg.verification,
                self.judge,
                (cfg.detector.judge_accept, cfg.detector.judge_reject, cfg.detector.judge_link_min),
                cfg.plates if cfg.plates.enabled else None,
            )
            for cam in cfg.cameras
        }
        from depotwatch.services.supervisor import Supervisor

        self.supervisor = Supervisor(
            cfg.monitoring, self.cameras, cfg.data_dir, datetime.now().astimezone(), repo=self.repo
        )
        self.web = create_app(cfg, self.repo, self.cameras, supervisor=self.supervisor)
        self._stop = threading.Event()

    def start_background(self) -> None:
        for cam in self.cameras.values():
            cam.start()
        threading.Thread(target=self._retention_loop, name="retention", daemon=True).start()
        if self.cfg.crosscheck.enabled:
            threading.Thread(target=self._crosscheck_loop, name="crosscheck", daemon=True).start()
        if self.cfg.hd_plate.enabled:
            threading.Thread(target=self._hd_plate_loop, name="hd-plate", daemon=True).start()
        from depotwatch.services.plates import build_collector

        self.plates = build_collector(self.cfg.plates, self.repo, self.store)
        if self.plates is not None:  # désactivé par défaut (cadre légal : voir README)
            threading.Thread(target=self.plates.run_forever, name="plates", daemon=True).start()
        self.supervisor.plates = self.plates
        threading.Thread(target=self._supervision_loop, name="supervision", daemon=True).start()
        if self.cfg.notifications.daily_summary.enabled:
            threading.Thread(target=self._summary_loop, name="daily-summary", daemon=True).start()
        from depotwatch.services.supervisor import sd_notify

        sd_notify("READY=1")
        self.notifier.notify_system_event("info", "service démarré")

    # -- contrôle croisé nocturne (spec 014) ------------------------------------------------
    def crosscheck_tick(self, now: datetime | None = None) -> list[tuple[str, str]]:
        """À l'heure configurée, contrôle la veille (et rattrape les deux jours précédents) ; une fois par nuit."""
        from depotwatch.crosscheck.runner import run_crosscheck
        from depotwatch.crosscheck.sources import build_source

        c = self.cfg.crosscheck
        now = now or datetime.now().astimezone()
        if not c.enabled or now.hour != c.hour or getattr(self, "_crosscheck_night", None) == now.date():
            return []
        self._crosscheck_night = now.date()
        done = []
        for back in (1, 2, 3):
            day = now.date() - timedelta(days=back)
            for cam in self.cfg.cameras:
                if self.repo.has_crosscheck(day.isoformat(), cam.id):
                    continue
                try:
                    source = build_source(c, cam.id)
                except Exception as exc:  # noqa: BLE001
                    log.warning("contrôle croisé %s : source indisponible (%s)", cam.id, type(exc).__name__)
                    continue
                if source is None:
                    continue
                run_crosscheck(day, cam, source, self.repo, self.store, self.detector, self._judge_scorer(), c)
                done.append((day.isoformat(), cam.id))
        return done

    def _judge_scorer(self):
        """Le juge comme simple fonction de score sur une région (filtre du détecteur de time-lapse)."""
        if self.judge is None:
            return None

        class _Scorer:
            def __init__(self, judge):
                self.judge = judge

            def score(self, crop):
                return self.judge.prob_crop(crop)

        return _Scorer(self.judge)

    # -- synthèse quotidienne (spec 026) ----------------------------------------------------
    def record_system_events(self, events, now: datetime | None = None) -> None:
        """Incidents de supervision gardés en base : la synthèse les relit (sinon perdus au redémarrage)."""
        now = now or datetime.now().astimezone()
        for e in events:
            self.repo.add_system_event(now, e.kind, e.key, e.label)

    def camera_statuses(self, now: datetime | None = None) -> list:
        from depotwatch.services.daily_summary import CameraStatus

        now = now or datetime.now().astimezone()
        out = []
        for cid, cam in self.cameras.items():
            last = getattr(cam, "last_frame_at", None)
            ref = last or self.supervisor.started_at  # même délai de grâce que la supervision au démarrage
            online = (now - ref).total_seconds() <= self.cfg.monitoring.offline_after_s
            out.append(CameraStatus(cid, getattr(cam.cfg, "name", cid), online, last))
        return out

    def summary_tick(self, now: datetime | None = None) -> bool:
        """Envoie la synthèse si elle est due ; consignée seulement si au moins un canal a réussi."""
        from depotwatch.services.daily_summary import build_summary, period_start, summary_due

        now = now or datetime.now().astimezone()
        if not summary_due(self.cfg.notifications.daily_summary, self.repo, now, getattr(self, "_summary_retry", None)):
            return False
        s = build_summary(self.repo, self.camera_statuses(now), period_start(self.repo, now), now,
                          self.cfg.web.public_url)  # fmt: skip
        names = {c.id: c.name for c in self.cfg.cameras}
        results = self.notifier.notify_text(s.subject, s.text, deposits=s.deposits, camera_names=names,
                                            max_images=self.cfg.notifications.daily_summary.max_images)  # fmt: skip
        if results and any(results.values()):
            self.repo.mark_summary_sent(now.date().isoformat(), now)
            self._summary_retry = None
            log.info("synthèse quotidienne envoyée : %s", s.subject)
            return True
        self._summary_retry = now + timedelta(minutes=15)
        log.warning("synthèse quotidienne non envoyée (%s) : nouvel essai dans 15 min", results or "aucun canal actif")
        return False

    def _summary_loop(self) -> None:
        self._stop.wait(60)  # laisser les caméras se connecter : la synthèse décrit leur état réel
        while not self._stop.is_set():
            try:
                self.summary_tick()
            except Exception:  # noqa: BLE001
                log.exception("synthèse quotidienne : erreur")
            self._stop.wait(60)

    def _supervision_loop(self) -> None:
        """Pannes (un message par épisode) et battement du chien de garde systemd."""
        from depotwatch.services.supervisor import sd_notify

        while not self._stop.is_set():
            try:
                events = self.supervisor.check()
                self.record_system_events(events)
                for event in events:
                    self.notifier.notify_system_event(event.kind, event.label)
                sd_notify("WATCHDOG=1")
            except Exception:  # noqa: BLE001
                log.exception("supervision : erreur")
            self._stop.wait(self.cfg.monitoring.interval_s)

    def hd_reader(self):
        if getattr(self, "_hd_reader", None) is None:
            from depotwatch.services.hd_reading import AlprReader

            c = self.cfg.hd_plate
            self._hd_reader = AlprReader(c.detector_model, c.ocr_model, c.min_conf)
        return self._hd_reader

    def hd_plate_for(self, deposit) -> dict | None:
        """Lecture HD de la plaque d'un dépôt (spec 018) ; None si sa caméra n'a pas d'enregistrement configuré."""
        from depotwatch.crosscheck.sources import build_source
        from depotwatch.services.hd_reading import identify_deposit, visit_window

        source = build_source(self.cfg.crosscheck.model_copy(update={"source": "milestone"}), deposit.camera_id)
        if source is None or not hasattr(source, "dense"):
            return None
        a, b = visit_window(deposit)
        frames = source.dense(a, b, self.cfg.hd_plate.fps)
        return identify_deposit(self.repo, self.store, deposit, frames, self.detector, self.hd_reader())

    def hd_plate_tick(self, now: datetime | None = None) -> int:
        now = now or datetime.now().astimezone()
        c = self.cfg.hd_plate
        done = 0
        for dep in self.repo.deposits_for_hd(now - timedelta(hours=c.max_age_h), now - timedelta(seconds=c.delay_s)):
            try:
                if self.hd_plate_for(dep) is None:
                    self.repo.save_hd_plate(dep.id, {"status": "none", "reason": "pas d'enregistrement"}, now)
            except Exception as exc:  # noqa: BLE001 — réseau, VMS : on consigne et on passe
                log.warning("dépôt %d : lecture HD en erreur (%s)", dep.id, type(exc).__name__)
                self.repo.save_hd_plate(dep.id, {"status": "error", "reason": type(exc).__name__}, now)
            done += 1
        return done

    def _hd_plate_loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.hd_plate_tick()
            except Exception:  # noqa: BLE001
                log.exception("lecture HD : erreur")
            self._stop.wait(60)

    def _crosscheck_loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.crosscheck_tick()
            except Exception:  # noqa: BLE001
                log.exception("contrôle croisé : erreur")
            self._stop.wait(60)

    def stop(self) -> None:
        self._stop.set()
        if getattr(self, "plates", None) is not None:
            self.plates.stop()
        for cam in self.cameras.values():
            cam.stop()
        self.repo.close()

    def purge_prospection(self) -> int:
        """Vignettes de prospection : même conservation que les preuves (spec 016)."""
        root = (self.cfg.data_dir / "prospection").resolve()
        before = datetime.now().astimezone() - timedelta(days=self.cfg.retention_days)
        n = 0
        for rel in self.repo.purge_prospect(before):
            path = (root / rel).resolve()
            if path.is_relative_to(root):
                path.unlink(missing_ok=True)
                n += 1
        return n

    def calibrate_plates(self, days: float = 3) -> dict:
        """Calage par côté de sortie de chaque caméra (spec 017), mesuré sur les derniers jours et enregistré."""
        from depotwatch.services.plate_calibration import calibrate_sides

        if not self.cfg.plates.enabled:
            return {}
        now = datetime.now().astimezone()
        since = now - timedelta(days=days)
        reads = self.repo.plates_between(since, now)
        out = {}
        for cam in self.cfg.cameras:
            cals = calibrate_sides(self.repo.departures_detail(since, now, cam.id), reads)
            if cals:
                self.repo.save_plate_calibration(cam.id, cals, now)
                out[cam.id] = cals
                log.info(
                    "calage plaques %s : %s",
                    cam.id,
                    ", ".join(
                        f"{c.side} {'calé' if c.ok else 'non calé'} ({c.offset_s:+.1f} ± {c.half_window_s:.1f} s, "
                        f"lu à {round(c.coverage * 100)} %)"
                        for c in cals.values()
                    ),
                )
        return out

    def _retention_loop(self) -> None:
        while not self._stop.is_set():
            try:
                purge(self.repo, self.store, self.cfg.retention_days)
                self.repo.purge_system_events(datetime.now().astimezone() - timedelta(days=90))
                self.repo.purge_blind_periods(datetime.now().astimezone() - timedelta(days=90))
                self.purge_prospection()
                self.calibrate_plates()
            except Exception:  # noqa: BLE001
                log.exception("purge en erreur")
            self._stop.wait(6 * 3600)

    def serve(self) -> None:
        import uvicorn

        self.start_background()
        log.info("interface web : http://%s:%d/", self.cfg.web.host, self.cfg.web.port)
        w = self.cfg.web
        if not w.is_local and not (w.public_url or "").startswith("https://"):
            log.warning(
                "interface ouverte au réseau sans HTTPS : le mot de passe et les données (plaques) circulent en "
                "clair ; placer un reverse proxy TLS devant et indiquer web.public_url en https://"
            )
        try:
            uvicorn.run(self.web, host=self.cfg.web.host, port=self.cfg.web.port, log_level="warning")
        finally:
            self.stop()
