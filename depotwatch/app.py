"""Assemblage de l'application : configuration → services → contrôleurs → interface web."""

from __future__ import annotations

import logging
import threading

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
        self.web = create_app(cfg, self.repo, self.cameras)
        self._stop = threading.Event()

    def start_background(self) -> None:
        for cam in self.cameras.values():
            cam.start()
        threading.Thread(target=self._retention_loop, name="retention", daemon=True).start()
        from depotwatch.services.plates import build_collector

        self.plates = build_collector(self.cfg.plates, self.repo, self.store)
        if self.plates is not None:  # désactivé par défaut (cadre légal : voir README)
            threading.Thread(target=self.plates.run_forever, name="plates", daemon=True).start()

    def stop(self) -> None:
        self._stop.set()
        if getattr(self, "plates", None) is not None:
            self.plates.stop()
        for cam in self.cameras.values():
            cam.stop()
        self.repo.close()

    def _retention_loop(self) -> None:
        while not self._stop.is_set():
            try:
                purge(self.repo, self.store, self.cfg.retention_days)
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
