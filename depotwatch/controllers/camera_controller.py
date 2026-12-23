"""Contrôleur d'une caméra : lit les images, appelle les services, persiste les dépôts."""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass
from datetime import datetime, timedelta

import cv2
import numpy as np

from depotwatch.config import CameraConfig, VerificationConfig
from depotwatch.models.domain import BBox, Deposit, DepositStatus, Detection, DetectionKind
from depotwatch.models.repository import DepositRepository
from depotwatch.services.deposit_engine import (
    BLIND_REASONS,
    SCENE_STATE_LABELS,
    BlindPeriod,
    DepositEngine,
    SceneState,
)
from depotwatch.services.detector import Detector, classify_label, label_fr
from depotwatch.services.evidence import EvidenceStore
from depotwatch.services.frame_buffer import FrameBuffer
from depotwatch.services.images import decode_jpeg
from depotwatch.services.notifier import Notifier
from depotwatch.services.plates import copy_to_deposit
from depotwatch.services.scene_monitor import SceneMonitor
from depotwatch.services.snapshot import fetch_snapshot
from depotwatch.services.tracker import Tracker, author_for
from depotwatch.services.vehicle_match import ReadInfo, VehicleVisit, color_signature, match_vehicle, verdict_summary
from depotwatch.services.verifier import similarity
from depotwatch.services.video_source import Frame, redact_url
from depotwatch.views.renderer import render_deposit, render_live

log = logging.getLogger(__name__)

LIVE_MAX_WIDTH = 1280
LIVE_VIEW_TTL_S = 10.0  # après une demande, l'image en direct est tenue à jour pendant ce délai
LONG_BUFFER_PERIOD_S = 30.0  # tampon long : une image toutes les 30 s


def _offset_label(seconds: float) -> str:
    return f"−{int(seconds // 60)} min" if seconds >= 60 else f"−{int(seconds)} s"


def box_in_image(box_frame: BBox, frame_wh: tuple[int, int], img: np.ndarray) -> BBox:
    """Boîte en coordonnées de l'image d'origine → coordonnées d'une image du tampon (réduite au stockage)."""
    h, w = img.shape[:2]
    sx, sy = w / frame_wh[0], h / frame_wh[1]
    return BBox(int(box_frame.x1 * sx), int(box_frame.y1 * sy), int(box_frame.x2 * sx), int(box_frame.y2 * sy))


def decide_status(
    label: str | None,
    unrecognized: str,
    judge_p: float | None = None,
    accept: float = 0.7,
    reject: float = 0.15,
    linked: bool | None = None,
    link_min: float = 0.0,
) -> DepositStatus | None:
    """Décision finale à partir de l'étiquette du détecteur et, s'il existe, de l'avis du juge.

    Sans juge : objet de dépôt reconnu → confirmé ; sinon selon `unrecognized`.
    Avec juge (probabilité « dépôt ») : confiant → confirmé ; très sûr que non → écarté, ou
    « à vérifier » si le détecteur reconnaît pourtant un objet (désaccord) ; entre les deux, l'étiquette
    du détecteur tranche.
    """
    recognized = label is not None and classify_label(label) == DetectionKind.OBJECT
    fallback = {"review": DepositStatus.TO_REVIEW, "alert": DepositStatus.CONFIRMED, "ignore": None}[unrecognized]
    if judge_p is None:
        return DepositStatus.CONFIRMED if recognized else fallback
    if judge_p >= accept:
        return DepositStatus.CONFIRMED
    if judge_p < reject:
        return DepositStatus.TO_REVIEW if recognized else None
    if recognized or (linked and judge_p >= link_min):  # zone intermédiaire : objet reconnu ou passage au contact
        return DepositStatus.CONFIRMED
    return fallback


@dataclass(slots=True)
class CameraStatus:
    camera_id: str
    name: str
    online: bool
    scene_state: str
    scene_state_label: str
    last_frame_at: str | None
    processing_ms: int
    candidates: int
    active_deposits: int
    last_error: str | None

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__slots__}


class CameraController:
    def __init__(
        self,
        cfg: CameraConfig,
        source,
        detector: Detector,
        repo: DepositRepository,
        store: EvidenceStore,
        notifier: Notifier | None = None,
        verification: VerificationConfig | None = None,
        judge=None,
        judge_thresholds: tuple[float, ...] = (0.7, 0.15, 0.25),
        plates=None,
    ):
        self.cfg = cfg
        self.verification = verification or VerificationConfig()
        self.judge = judge
        self.tracker = Tracker(max_missing_s=cfg.rules.track_max_missing_s)
        self.plates_cfg = plates  # None : lecture de plaques désactivée
        self._clip_threads: list[threading.Thread] = []
        self._departed: set[int] = set()
        self._cal_cache: tuple[float, dict] | None = None
        self.judge_accept, self.judge_reject = judge_thresholds[0], judge_thresholds[1]
        self.judge_link_min = judge_thresholds[2] if len(judge_thresholds) > 2 else 0.0
        self._started_at: datetime | None = None
        self.source = source
        self.detector = detector
        self.repo = repo
        self.store = store
        self.notifier = notifier
        self.rules = cfg.rules
        self.buffer = FrameBuffer(self.rules.buffer_minutes, self.rules.buffer_fps)
        # image d'avant un long stationnement (collecte) et image −10 min, au-delà du tampon de preuves
        self.long_buffer = (
            FrameBuffer(self.rules.long_buffer_minutes, 1 / LONG_BUFFER_PERIOD_S)
            if self.rules.long_buffer_minutes > 0
            else None
        )
        self.monitor: SceneMonitor | None = None
        self.engine: DepositEngine | None = None
        self.state = SceneState.OFFLINE
        self.last_frame_at: datetime | None = None
        self._latest_jpeg: bytes | None = None
        self._latest_lock = threading.Lock()
        self._commands: queue.Queue[tuple[str, int]] = queue.Queue()
        self._last_gray: np.ndarray | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._fps_samples: deque[float] = deque(maxlen=20)
        self._last_view = -1e9  # dernière demande de l'image en direct (horloge monotone)
        self._last_input: tuple | None = None  # (image, détections, heure) de la dernière analyse
        self._rendered_ts: datetime | None = None
        self.rejections: Counter[str] = Counter()  # candidats écartés par raison (évaluation)
        self.events: deque[tuple[str, int]] = deque(maxlen=1000)  # (« confirmed » | « removed », id) — rejeu

    # -- cycle de vie ---------------------------------------------------------
    def start(self) -> None:
        self.source.start()
        self._thread = threading.Thread(target=self.run, name=f"camera-{self.cfg.id}", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self.source.stop()
        if self._thread:
            self._thread.join(timeout=10)

    def run(self) -> None:
        log.info("caméra %s (%s) : démarrage sur %s", self.cfg.id, self.cfg.name, redact_url(self.cfg.url))
        for frame in self.source.frames(self.cfg.analysis_fps):
            if self._stop.is_set():
                break
            if frame is None:
                self.state = SceneState.OFFLINE
                continue
            try:
                self.process(frame)
            except Exception:  # noqa: BLE001 — une image en erreur ne doit pas arrêter la caméra
                log.exception("caméra %s : erreur de traitement", self.cfg.id)
        self.wait_background()
        log.info("caméra %s : arrêt", self.cfg.id)

    # -- commandes depuis l'interface ----------------------------------------
    def request_discard(self, deposit_id: int) -> None:
        """Fausse alerte / enlèvement manuel : la région rejoint la référence de scène."""
        self._commands.put(("discard", deposit_id))

    def _apply_commands(self) -> None:
        while True:
            try:
                cmd, dep_id = self._commands.get_nowait()
            except queue.Empty:
                return
            if cmd == "discard" and self.engine:
                self.engine.discard_active(dep_id, self._last_gray)

    # -- traitement -----------------------------------------------------------
    def _ensure_engine(self, frame: np.ndarray) -> None:
        if self.monitor is not None:
            return
        h, w = frame.shape[:2]
        self.monitor = SceneMonitor(self.cfg.zones, self.rules, w, h)
        self.engine = DepositEngine(self.monitor, self.rules, self.verification)
        aw, ah = self.monitor.size
        for dep in self.repo.active_for_camera(self.cfg.id):
            if dep.id is not None:
                self.engine.add_active(dep.id, BBox.from_normalized(dep.bbox, aw, ah))
        log.info(
            "caméra %s : image %dx%d, analyse %dx%d, %d dépôt(s) actif(s) repris",
            self.cfg.id,
            w,
            h,
            aw,
            ah,
            len(self.engine.active),
        )

    def _record_blind(self, b: BlindPeriod) -> None:
        """Spec 031 : période sans surveillance consignée (journal + base) à la reprise."""
        log.info(
            "caméra %s : surveillance reprise après %.0f s (%s)", self.cfg.id, b.seconds, BLIND_REASONS.get(b.reason)
        )
        try:
            self.repo.add_blind_period(self.cfg.id, b.start, b.end, b.reason)
        except Exception:  # noqa: BLE001 — une mesure ne doit jamais interrompre la détection
            log.exception("caméra %s : période sans surveillance non enregistrée", self.cfg.id)

    def process(self, frame: Frame) -> None:
        t0 = time.monotonic()
        image, ts = frame.image, frame.ts
        if self._started_at is None:
            self._started_at = ts
        self._ensure_engine(image)
        assert self.monitor and self.engine
        self.last_frame_at = ts
        self.buffer.push(image, ts)
        if self.long_buffer is not None:
            self.long_buffer.push(image, ts)
        self._apply_commands()

        detections = self.detector.detect(image)
        scaled = [Detection(d.label, d.confidence, self.monitor.to_analysis(d.bbox), d.kind) for d in detections]
        self.tracker.update(scaled, ts)
        if self.plates_cfg is not None:
            self._record_departures()
        gray = self.monitor.preprocess(image)
        self._last_gray = gray
        result = self.engine.step(gray, ts, scaled)
        self.state = result.state

        if result.rebaselined:
            log.info("caméra %s : changement d'éclairage global, réapprentissage de la référence", self.cfg.id)
        if result.blind is not None:
            self._record_blind(result.blind)
        if result.quality_event == "degraded":
            log.warning("caméra %s : image dégradée (%s), détection suspendue", self.cfg.id, result.quality_reason)
        elif result.quality_event == "restored":
            log.info("caméra %s : image rétablie, réapprentissage", self.cfg.id)
        if result.quality_event and self.notifier:
            threading.Thread(
                target=self.notifier.notify_camera_event,
                args=(self.cfg.id, self.cfg.name, result.quality_event, result.quality_reason),
                daemon=True,
            ).start()
        for rej in result.rejected:
            self.rejections[rej.reason] += 1
            log.info(
                "caméra %s : candidat écarté (%s) : %s",
                self.cfg.id,
                rej.reason,
                rej.verification.summary(),
            )
        for ev in result.confirmed:
            self._on_confirmed(ev, image, gray)
        for dep_id in result.removed:
            self._on_removed(dep_id, ts)

        self._last_input = (image, detections, ts)
        if time.monotonic() - self._last_view < LIVE_VIEW_TTL_S:  # quelqu'un regarde : image à jour
            self._render(image, detections, ts)
        self._fps_samples.append(time.monotonic() - t0)

    def _on_confirmed(self, ev, image: np.ndarray, gray: np.ndarray) -> None:
        assert self.monitor and self.engine
        cand, visit = ev.candidate, ev.visit
        box_f = self.monitor.to_frame(cand.bbox)
        before_ts = (visit.start if visit else cand.first_seen) - timedelta(seconds=3 + self.rules.calm_seconds)
        before = self.buffer.at_or_before(before_ts)
        before_img = decode_jpeg(before[1]) if before else None

        # photo HD (bonus, jamais bloquante) : l'étiquette du détecteur y est plus sûre
        hd = fetch_snapshot(self.cfg.snapshot_url) if self.cfg.snapshot_url else None
        if hd is not None:
            sy, sx = hd.shape[0] / image.shape[0], hd.shape[1] / image.shape[1]
            label, conf = self.detector.classify_region(hd, box_f.scale(sx, sy))
        else:
            label, conf = self.detector.classify_region(image, box_f)

        judge_p = None
        if self.judge is not None:
            if getattr(self.judge, "mode", "single") == "pair" and before_img is not None:
                judge_p = self.judge.prob_pair(before_img, image, box_f)
            elif getattr(self.judge, "mode", "single") != "pair":
                judge_p = self.judge.prob(image, box_f)
        author = author_for(self.tracker, cand.bbox, cand.first_seen, self.rules.link_window_s)
        vehicle_verdict = self._identify_vehicle(author)
        status = decide_status(
            label,
            self.verification.unrecognized,
            judge_p,
            self.judge_accept,
            self.judge_reject,
            author is not None,
            self.judge_link_min,
        )
        appeared = visit.end if visit and visit.end <= cand.first_seen else cand.first_seen
        befores, notes = self._befores(appeared)
        masked = self._masked_by_vehicle(cand, image, visit)
        if masked in ("déjà là", "déplacé"):
            self.rejections["masked" if masked == "déjà là" else "moved"] += 1
            self.monitor.absorb(gray, cand.bbox)
            log.info(
                "caméra %s : candidat écarté (%s)",
                self.cfg.id,
                "déjà là avant le véhicule qui le cachait"
                if masked == "déjà là"
                else "objet déjà présent avant un long stationnement, déplacé (collecte, entretien)",
            )
            return
        if cand.small and (judge_p is None or judge_p < self.rules.small_judge_min):
            self.rejections["small"] += 1  # petit objet : seulement si le juge y voit un dépôt
            self.monitor.absorb(gray, cand.bbox)
            log.info(
                "caméra %s : petit candidat écarté (juge %s)",
                self.cfg.id,
                "absent" if judge_p is None else f"{judge_p:.2f}",
            )
            return
        capped = masked in ("inconnu", "objet avant") or ev.attached_s is not None or cand.small
        if capped and status == DepositStatus.CONFIRMED:
            status = DepositStatus.TO_REVIEW  # apparition non prouvable, ou objet peut-être lié à un véhicule
        checks = [ev.verification.summary()] if ev.verification else []
        if masked == "inconnu":
            checks.append(
                "objet peut-être masqué par un véhicule avant son apparition (pas d'image d'avant ce véhicule)"
            )
        elif masked == "objet avant":
            checks.append("un objet était déjà là avant ce véhicule (peut-être déplacé ou complété)")
        if cand.small:
            checks.append("petit objet (sous la surface minimale), retenu sur l'avis du juge : à vérifier")
        if ev.attached_s is not None:
            checks.append(
                f"au contact d'un véhicule toujours présent depuis {ev.attached_s / 60:.0f} min "
                "(remorque, véhicule garé ?)"
            )
        checks += notes
        checks.append(f"auteur probable : {author.summary()}" if author else "aucun passage au contact de l'objet")
        if vehicle_verdict is not None:
            checks.append(verdict_summary(vehicle_verdict))  # jamais la plaque elle-même
        checks.append(f"modèle : {label_fr(label)} {conf:.2f}" if label else "modèle : objet non reconnu")
        if hd is not None:
            checks.append("photo HD")
        if judge_p is not None:
            checks.append(
                f"juge{' avant/après' if getattr(self.judge, 'mode', '') == 'pair' else ''} : dépôt {judge_p:.2f}"
            )
        summary = " · ".join(checks)
        if status is None:
            self.rejections["judge" if judge_p is not None else "unrecognized"] += 1
            self.monitor.absorb(gray, cand.bbox)
            log.info("caméra %s : candidat ignoré (objet non reconnu) : %s", self.cfg.id, summary)
            return
        folder = self.store.folder_for(self.cfg.id, appeared)
        main = befores.get(180.0) or next((befores[k] for k in sorted(befores) if befores[k]), None) or before

        clip_start = (visit.start if visit else cand.first_seen) - timedelta(seconds=20)
        clip = self.buffer.range(clip_start, cand.first_seen + timedelta(seconds=20))
        visit_frame = self.buffer.at_or_before(visit.best_frame_ts) if visit and visit.best_frame_ts else None

        caption = f"{label_fr(label)} - apparu {appeared:%H:%M:%S}"
        h, w = image.shape[:2]
        dep = Deposit(
            camera_id=self.cfg.id,
            status=status,
            appeared_at=appeared,
            confirmed_at=ev.ts,
            bbox=box_f.to_normalized(w, h),
            area_ratio=round(ev.area_ratio, 5),
            updated_at=ev.ts,
            visit_start=visit.start if visit else None,
            visit_end=visit.end if visit else None,
            label=label,
            label_confidence=round(conf, 3) if conf is not None else None,
            before_path=self.store.save_jpeg_bytes(folder, "avant.jpg", main[1]) if main else None,
            timeline_path=self._save_timeline(folder, befores, image, box_f, appeared),
            after_path=self.store.save_jpeg(folder, "apres.jpg", image),
            annotated_path=self.store.save_jpeg(
                folder, "annotee.jpg", render_deposit(image, self.cfg.zones, box_f, caption)
            ),
            visit_path=self.store.save_jpeg_bytes(folder, "passage.jpg", visit_frame[1]) if visit_frame else None,
            clip_path=None,  # séquence MP4 encodée en arrière-plan (voir plus bas)
            verification=summary,
            hd_path=self.store.save_jpeg(folder, "apres_hd.jpg", hd) if hd is not None else None,
            author_path=self._save_author(folder, author),
            plate_verdict=vehicle_verdict.level if vehicle_verdict is not None else None,
        )
        self.repo.add(dep)
        assert dep.id is not None
        if vehicle_verdict is not None and vehicle_verdict.matches:
            links = [
                (m.read.id, i + 1, m.score, m.evidence.get("écart_s", 0.0), "départ", m.evidence)
                for i, m in enumerate(vehicle_verdict.matches)
            ]
            self.repo.link_plates(dep.id, links)
            copy_to_deposit(self.store, folder, [m for m in vehicle_verdict.matches])
        self.engine.add_active(dep.id, cand.bbox, gray)
        self.events.append(("confirmed", dep.id))
        self._save_clip_async(dep.id, folder, clip)
        log.warning(
            "caméra %s : %s #%d (%s, apparu %s) — %s",
            self.cfg.id,
            "DÉPÔT confirmé" if status == DepositStatus.CONFIRMED else "dépôt incertain, à vérifier",
            dep.id,
            label_fr(label),
            appeared.strftime("%H:%M:%S"),
            summary,
        )
        if self.notifier and status == DepositStatus.CONFIRMED:
            self.notifier.notify_async(dep, self.cfg.name)

    def _shot_before(self, ts: datetime, tolerance_s: float | None = None) -> tuple[datetime, bytes] | None:
        """Image à `ts` ou juste avant : tampon de preuves, sinon tampon long (une image / 30 s).

        Avec `tolerance_s`, l'image doit dater d'au plus ce délai avant `ts` (élargi pour le tampon long)."""
        shot = self.buffer.at_or_before(ts)
        tol = tolerance_s
        if (shot is None or (tol is not None and (ts - shot[0]).total_seconds() > tol)) and self.long_buffer:
            shot = self.long_buffer.at_or_before(ts)
            tol = None if tolerance_s is None else max(tolerance_s, LONG_BUFFER_PERIOD_S + 5)
        if shot is not None and tol is not None and (ts - shot[0]).total_seconds() > tol:
            return None
        return shot

    def _befores(self, appeared: datetime) -> tuple[dict[float, tuple], list[str]]:
        """Images aux échéances d'avant (s avant l'apparition) et mentions des indisponibles."""
        out, missing, too_early = {}, [], False
        for off in self.rules.before_offsets_s:
            t = appeared - timedelta(seconds=off)
            shot = self._shot_before(t, max(5.0, 2.0 / self.rules.buffer_fps))
            if shot is not None:
                out[float(off)] = shot
            else:
                missing.append(_offset_label(off))
                too_early |= self._started_at is not None and t < self._started_at
        notes = []
        if missing:
            since = f" (analyse démarrée à {self._started_at:%H:%M})" if too_early and self._started_at else ""
            notes.append(f"avant : {', '.join(m + ' indisponible' for m in missing)}{since}")
        return out, notes

    def _masked_by_vehicle(self, cand, image: np.ndarray, visit=None) -> str | None:
        """Un véhicule a-t-il couvert la zone avant l'apparition ?

        - « déjà là » : même contenu au même endroit sur l'image d'avant ce véhicule ;
        - « déplacé » : le juge voyait déjà un objet à cet endroit avant le véhicule, resté longtemps sur la zone
          (collecte des bulles : objets poussés, bulles reposées ailleurs) ;
        - « objet avant » : idem, mais stationnement court (un ajout sur un tas existant reste possible) ;
        - « inconnu » : aucune image d'avant ce véhicule ;
        - None : pas de masquage, ou rien à cet endroit avant le véhicule."""
        assert self.monitor is not None
        region = cand.bbox.expand(4, *self.monitor.size)
        vehicles = [
            t
            for t in self.tracker.all_tracks()
            if t.kind == DetectionKind.VEHICLE
            and t.first <= cand.first_seen
            and any(b.intersection(region) > 0 for ts, b in t.points if ts <= cand.first_seen)
        ]
        if not vehicles:
            return None
        arrival = min(t.first for t in vehicles)
        if visit is not None and visit.start < arrival:  # pistes fragmentées : le passage a commencé avant
            arrival = visit.start
        # durée de stationnement du véhicule, pas seulement sur l'objet : le camion de collecte se déplace le long
        # des bulles et ne couvre chaque endroit qu'une partie du temps (17 min garé, 9 min sur les sacs le 17/12)
        stay_s = max((min(t.last, cand.first_seen) - t.first).total_seconds() for t in vehicles)
        shot = self._shot_before(arrival - timedelta(seconds=5))
        if shot is None:
            return "inconnu"
        prior = decode_jpeg(shot[1])
        if prior is None:
            return "inconnu"
        now = cv2.resize(image, (prior.shape[1], prior.shape[0]), interpolation=cv2.INTER_AREA)
        box = box_in_image(self.monitor.to_frame(cand.bbox), self.monitor.frame_size, prior)
        sim = similarity(
            cv2.cvtColor(now, cv2.COLOR_BGR2GRAY).astype(np.float32),
            cv2.cvtColor(prior, cv2.COLOR_BGR2GRAY).astype(np.float32),
            box,
        )
        if sim >= self.verification.match_similarity:
            return "déjà là"
        if self.judge is None or getattr(self.judge, "mode", "single") == "pair":
            return None  # sans juge « région seule », on ne devine pas qu'un objet était là
        p = self.judge.prob(prior, box)
        if p is None or p < self.verification.prior_object_min:
            return None
        return "déplacé" if stay_s >= self.rules.long_mask_s else "objet avant"

    def _save_timeline(self, folder, befores: dict, image: np.ndarray, box_f: BBox, appeared: datetime) -> str | None:
        """Frise de gros plans de la zone : −10 min, −3 min, −30 s… puis après, légendés."""
        tiles = []
        for off in sorted(befores, reverse=True):
            ts, data = befores[off]
            img = decode_jpeg(data)
            if img is not None:
                tiles.append((img, f"{_offset_label(off)}  {ts:%H:%M:%S}"))
        tiles.append((image, f"après  {appeared:%H:%M:%S}"))
        if len(tiles) < 2:
            return None
        out = []
        for img, caption in tiles:
            b = box_in_image(box_f, self.monitor.frame_size, img) if self.monitor else box_f
            h, w = img.shape[:2]
            m = max(40, int(max(b.width, b.height) * 1.5))
            crop = img[max(0, b.y1 - m) : min(h, b.y2 + m), max(0, b.x1 - m) : min(w, b.x2 + m)]
            if crop.size == 0:
                continue
            tile = cv2.resize(crop, (320, 240))
            cv2.rectangle(tile, (0, 0), (319, 22), (0, 0, 0), -1)
            cv2.putText(tile, caption, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            out.append(tile)
        return self.store.save_jpeg(folder, "frise.jpg", np.hstack(out)) if len(out) >= 2 else None

    def _save_clip_async(self, deposit_id: int, folder, clip) -> None:
        """L'encodage MP4 (des dizaines d'images) ne doit pas bloquer l'analyse vidéo."""

        def work() -> None:
            try:
                path = self.store.save_clip(folder, clip, self.rules.buffer_fps)
                if path:
                    self.repo.set_clip_path(deposit_id, path)
            except Exception:  # noqa: BLE001
                log.exception("caméra %s : séquence vidéo du dépôt #%d non enregistrée", self.cfg.id, deposit_id)

        t = threading.Thread(target=work, name=f"clip-{deposit_id}", daemon=True)
        self._clip_threads.append(t)
        t.start()

    def wait_background(self, timeout: float = 30.0) -> None:
        """Attend la fin des écritures en arrière-plan (rejeu, évaluation, tests)."""
        for t in list(self._clip_threads):
            t.join(timeout)
        self._clip_threads.clear()

    def _record_departures(self) -> None:
        """Heure et côté de sortie des véhicules (sans image) : calage avec la caméra de plaques."""
        for t in self.tracker.finished:
            if t.id in self._departed or t.kind != DetectionKind.VEHICLE or len(t.points) < 3:
                continue
            self._departed.add(t.id)
            self.repo.add_departure(self.cfg.id, t.last, self._exit_side(t), t.first, t.main_label)
        if len(self._departed) > 10000:
            self._departed = {t.id for t in self.tracker.all_tracks()}

    def _exit_side(self, track) -> str:
        """Côté par lequel le véhicule quitte l'image (dernière position) : gauche, droite ou bas."""
        w = self.monitor.size[0] if self.monitor else 1
        cx = (track.box.x1 + track.box.x2) / 2
        return "gauche" if cx < w * 0.2 else ("droite" if cx > w * 0.8 else "bas")

    def _side_calibration(self, side: str):
        """Calage du côté (recalculé chaque nuit, relu au plus une fois par heure) ; non calé par défaut."""
        from depotwatch.services.plate_calibration import SideCalibration

        now = time.monotonic()
        if self._cal_cache is None or now - self._cal_cache[0] > 3600:
            self._cal_cache = (now, self.repo.plate_calibration(self.cfg.id))
        return self._cal_cache[1].get(side) or SideCalibration(
            side, None, 0.0, 0.0, 0.0, 0.0, 0, False, "calage pas encore calculé"
        )

    def _identify_vehicle(self, author):
        """Verdict d'identification du véhicule lié au dépôt (spec 011) ; None si la fonction est désactivée."""
        if self.plates_cfg is None:
            return None
        vehicle = None
        if author is not None:
            vehicle = author.track if author.track.kind == DetectionKind.VEHICLE else author.vehicle
        if vehicle is None:
            return match_vehicle(None, [], [], self.plates_cfg, {})
        c = self.plates_cfg
        reads = self.repo.plates_between(
            vehicle.first - timedelta(seconds=900), vehicle.last + timedelta(seconds=c.offset_s + c.tolerance_s + 60)
        )
        departures = [
            (d["departure"], d["side"])
            for d in self.repo.departures_detail(
                vehicle.last - timedelta(seconds=90), vehicle.last + timedelta(seconds=90), self.cfg.id
            )
        ]
        side = self._exit_side(vehicle)
        visit = VehicleVisit(vehicle.first, vehicle.last, vehicle.main_label, self._track_color(vehicle), side)
        infos = {}
        lo = vehicle.last + timedelta(seconds=c.offset_s - c.tolerance_s)
        hi = vehicle.last + timedelta(seconds=c.offset_s + c.tolerance_s)
        for r in reads:
            if lo <= r.ts <= hi and r.vehicle_path:
                img = cv2.imread(str(self.store.root / r.vehicle_path))
                if img is not None:
                    dets = [d for d in self.detector.detect(img) if d.kind == DetectionKind.VEHICLE]
                    big = max(dets, key=lambda d: d.bbox.area) if dets else None
                    infos[r.car_id] = ReadInfo(big.label if big else None, color_signature(img))
        return match_vehicle(visit, reads, departures, c, infos, side_cal=self._side_calibration(side))

    def _track_color(self, track):
        """Couleur du véhicule au meilleur instant (image du tampon), None si noir et blanc ou indisponible."""
        if track.best_ts is None or track.best_box is None or self.monitor is None:
            return None
        shot = self.buffer.at_or_before(track.best_ts)
        img = decode_jpeg(shot[1]) if shot else None
        if img is None:
            return None
        b = box_in_image(self.monitor.to_frame(track.best_box), self.monitor.frame_size, img)
        return color_signature(img[max(0, b.y1) : b.y2, max(0, b.x1) : b.x2])

    def _save_author(self, folder, author) -> str | None:
        """Meilleure image de l'auteur probable (preuve du dépôt, même conservation que les autres)."""
        if author is None or self.monitor is None:
            return None
        shot = self.buffer.at_or_before(author.contact_ts)  # au moment du contact avec l'objet
        if shot is None:
            return None
        img = decode_jpeg(shot[1])
        if img is None:
            return None
        b = box_in_image(self.monitor.to_frame(author.contact_box), self.monitor.frame_size, img)
        cv2.rectangle(img, (b.x1, b.y1), (b.x2, b.y2), (0, 165, 255), 3)
        return self.store.save_jpeg(folder, "auteur.jpg", img)

    def _on_removed(self, dep_id: int, ts: datetime) -> None:
        dep = self.repo.get(dep_id)
        if dep is None or not dep.is_active:
            return
        dep.status, dep.removed_at, dep.updated_at = DepositStatus.REMOVED, ts, ts
        self.repo.update(dep)
        self.events.append(("removed", dep_id))
        log.info("caméra %s : dépôt #%d enlevé", self.cfg.id, dep_id)

    def _render(self, image: np.ndarray, detections: list[Detection], ts: datetime) -> None:
        assert self.monitor and self.engine
        cands = [
            (self.monitor.to_frame(c.bbox), f"objet ? {int(c.age(ts))}s/{int(self.rules.static_seconds)}s")
            for c in self.engine.candidates
        ]
        deposits = [self.monitor.to_frame(a.bbox) for a in self.engine.active.values()]
        status = f"{self.cfg.name} - {SCENE_STATE_LABELS[self.state]} - {ts:%d/%m/%Y %H:%M:%S}"
        img = render_live(image, self.cfg.zones, detections, cands, deposits, status)
        h, w = img.shape[:2]
        if w > LIVE_MAX_WIDTH:
            img = cv2.resize(img, (LIVE_MAX_WIDTH, int(h * LIVE_MAX_WIDTH / w)))
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            with self._latest_lock:
                self._latest_jpeg = buf.tobytes()
                self._rendered_ts = ts

    # -- lecture pour l'interface --------------------------------------------
    @property
    def latest_jpeg(self) -> bytes | None:
        """Image en direct annotée ; fabriquée seulement quand elle est demandée (économie de calcul)."""
        self._last_view = time.monotonic()
        last = self._last_input
        with self._latest_lock:
            stale = last is not None and self._rendered_ts != last[2]
        if stale and self.monitor is not None and self.engine is not None:
            try:
                self._render(*last)
            except Exception:  # noqa: BLE001 — image indisponible pour cette requête seulement
                log.debug("image en direct indisponible", exc_info=True)
        with self._latest_lock:
            return self._latest_jpeg

    def status(self) -> CameraStatus:
        online = bool(getattr(self.source, "online", False)) and self.state != SceneState.OFFLINE
        avg = sum(self._fps_samples) / len(self._fps_samples) if self._fps_samples else 0.0
        return CameraStatus(
            camera_id=self.cfg.id,
            name=self.cfg.name,
            online=online,
            scene_state=self.state.value,
            scene_state_label=SCENE_STATE_LABELS[self.state],
            last_frame_at=self.last_frame_at.isoformat() if self.last_frame_at else None,
            processing_ms=round(avg * 1000),
            candidates=len(self.engine.candidates) if self.engine else 0,
            active_deposits=len(self.engine.active) if self.engine else 0,
            last_error=getattr(self.source, "last_error", None),
        )
