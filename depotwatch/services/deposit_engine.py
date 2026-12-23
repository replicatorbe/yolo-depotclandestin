"""Machine à états « dépôt » pour une caméra.

Cycle :
1. apprentissage de la référence (scène sans personne) ;
2. scène « occupée » tant qu'une personne est près de la zone : aucune décision ;
3. scène « calme » : les régions apparues deviennent des candidats ; un candidat présent
   au même endroit pendant `static_seconds` est vérifié (correspondance d'image avec
   l'historique, test « fantôme ») puis devient un dépôt confirmé ;
   un changement global (phares, éclairage, jour/nuit) ou une coupure du flux fait passer en
   « réapprentissage » : la référence n'est fixée qu'une fois l'image stable ;
4. un dépôt confirmé est surveillé : s'il disparaît pendant `clear_seconds`, il est « enlevé ».
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import StrEnum

import numpy as np

from depotwatch.config import RulesConfig, VerificationConfig
from depotwatch.models.domain import BBox, Candidate, Detection, DetectionKind, Visit
from depotwatch.services.image_quality import QualityMonitor
from depotwatch.services.scene_monitor import SceneMonitor
from depotwatch.services.verifier import Probe, SceneHistory, Verification, crop_for, verify_candidate

MATCH_IOU = 0.3


def same_content(a: np.ndarray, b: np.ndarray) -> bool:
    """Même contenu malgré un changement d'éclairage (corrélation de texture), ou même niveau si uniforme."""
    if a.shape != b.shape or a.size == 0:
        return False
    a, b = a.astype(np.float32), b.astype(np.float32)
    sa, sb = float(a.std()), float(b.std())
    if sa < 3 or sb < 3:
        return sa < 3 and sb < 3 and abs(float(a.mean()) - float(b.mean())) < 40
    return float(((a - a.mean()) * (b - b.mean())).mean() / (sa * sb)) >= 0.5


OBJECT_PATCH_CHANGED = 0.5  # au-delà : l'objet n'est plus là
OBJECT_PATCH_STABLE = 0.2  # en deçà : l'objet est toujours là
PROBE_EVERY = timedelta(seconds=3)  # contrôle de stabilité d'un candidat


class SceneState(StrEnum):
    WARMING_UP = "warming_up"
    RELEARNING = "relearning"
    DEGRADED = "degraded"
    CALM = "calm"
    OCCUPIED = "occupied"
    OFFLINE = "offline"


SCENE_STATE_LABELS = {
    SceneState.WARMING_UP: "apprentissage",
    SceneState.RELEARNING: "réapprentissage",
    SceneState.DEGRADED: "image dégradée",
    SceneState.CALM: "calme",
    SceneState.OCCUPIED: "occupée",
    SceneState.OFFLINE: "hors ligne",
}


BLIND_REASONS = {
    "startup": "démarrage",
    "lighting": "éclairage",
    "gap": "coupure du flux",
    "degraded": "image dégradée",
}


@dataclass(slots=True, frozen=True)
class BlindPeriod:
    """Période sans surveillance : de la perte de la référence (ou de l'image) à la reprise (spec 031)."""

    start: datetime
    end: datetime
    reason: str  # clé de BLIND_REASONS

    @property
    def seconds(self) -> float:
        return (self.end - self.start).total_seconds()


@dataclass(slots=True)
class ConfirmedEvent:
    candidate: Candidate
    visit: Visit | None
    area_ratio: float
    ts: datetime
    verification: Verification | None = None
    attached_s: float | None = None  # transmis malgré un véhicule toujours au contact (garé durablement)


@dataclass(slots=True)
class RejectedEvent:
    candidate: Candidate
    verification: Verification
    ts: datetime

    @property
    def reason(self) -> str:
        return self.verification.reason


@dataclass(slots=True)
class ActiveDeposit:
    deposit_id: int
    bbox: BBox
    patch: np.ndarray | None = None
    absent_since: datetime | None = None


@dataclass(slots=True)
class StepResult:
    state: SceneState
    confirmed: list[ConfirmedEvent] = field(default_factory=list)
    removed: list[int] = field(default_factory=list)
    rejected: list[RejectedEvent] = field(default_factory=list)
    quality_event: str | None = None
    quality_reason: str | None = None
    rebaselined: bool = False
    blind: BlindPeriod | None = None  # rempli à la reprise de la surveillance
    actors: list[Detection] = field(default_factory=list)
    blobs: list[BBox] = field(default_factory=list)


class DepositEngine:
    def __init__(self, monitor: SceneMonitor, rules: RulesConfig, verification: VerificationConfig | None = None):
        self.monitor = monitor
        self.rules = rules
        self.verification = verification if verification is not None and verification.enabled else None
        self.history = (
            SceneHistory(self.verification.history_interval_s, self.verification.history_minutes * 60)
            if self.verification
            else None
        )
        self.candidates: list[Candidate] = []
        self.active: dict[int, ActiveDeposit] = {}
        self.visit: Visit | None = None
        self.past_visits: deque[Visit] = deque(maxlen=50)
        self.state = SceneState.WARMING_UP
        self._next_id = 1
        self.quality = QualityMonitor(rules)
        self._probes: dict[int, Probe] = {}
        self._probe_due: dict[int, datetime] = {}
        self._learn_start: datetime | None = None
        self._stable_since: datetime | None = None
        self._last_person: datetime | None = None
        self._last_vehicle: datetime | None = None  # dernier véhicule vu dans la scène
        self._last_step: datetime | None = None
        self._missed: dict[int, float] = {}
        self._blind_start: datetime | None = None
        self._blind_reason: str | None = None

    # -- API ------------------------------------------------------------------
    def add_active(self, deposit_id: int, bbox: BBox, gray: np.ndarray | None = None) -> None:
        patch = gray[bbox.y1 : bbox.y2, bbox.x1 : bbox.x2].copy() if gray is not None else None
        self.active[deposit_id] = ActiveDeposit(deposit_id, bbox, patch)

    def discard_active(self, deposit_id: int, gray: np.ndarray | None = None) -> None:
        """Retire un dépôt (fausse alerte / enlevé) et intègre sa région à la référence."""
        dep = self.active.pop(deposit_id, None)
        if dep is not None and gray is not None:
            self.monitor.absorb(gray, dep.bbox)

    def step(self, gray: np.ndarray, ts: datetime, detections: list[Detection]) -> StepResult:
        """`detections` en coordonnées d'analyse."""
        gap = (ts - self._last_step).total_seconds() if self._last_step else 0.0
        dt = min(max(gap, 0.0), 10.0)
        previous, self._last_step = self._last_step, ts

        actors = [d for d in detections if d.is_actor and self.monitor.overlaps_actor_zone(d.bbox)]
        persons = [d for d in actors if d.kind == DetectionKind.PERSON]
        vehicles = [d for d in actors if d.kind == DetectionKind.VEHICLE]
        self._track_visit(actors, ts)
        if persons:
            self._last_person = ts
        if vehicles:
            self._last_vehicle = ts

        res = StepResult(self.state, actors=actors)

        # 0. qualité d'image : caméra voilée, éblouie ou aveugle → aucune décision
        q = self.quality.update(gray, ts)
        res.quality_event, res.quality_reason = q.event, q.reason
        if q.degraded:
            self._blind_from(ts, "degraded")
            self.state = res.state = SceneState.DEGRADED
            self.candidates.clear()
            self._missed.clear()
            self._probes.clear()
            self._probe_due.clear()
            return res
        if self.state == SceneState.DEGRADED:  # retour à la normale : la scène a pu changer
            self._start_relearning(ts, "degraded")

        # 1. apprentissage initial, ou réapprentissage après une coupure du flux
        if gap > self.rules.max_frame_gap_s and self.state not in (SceneState.WARMING_UP, SceneState.RELEARNING):
            self._blind_from(previous or ts, "gap")  # sans image depuis la dernière reçue
            self._start_relearning(ts, "gap")
        if not self.monitor.has_reference or self.state in (SceneState.WARMING_UP, SceneState.RELEARNING):
            self._blind_from(ts, "startup" if self.state == SceneState.WARMING_UP else "gap")
            needed = self.rules.warmup_seconds if self.state == SceneState.WARMING_UP else self.rules.relearn_seconds
            busy = bool(actors) and not self.rules.warmup_ignore_actors
            if self._learn(gray, ts, busy, needed):
                self.state = SceneState.CALM
                res.blind = BlindPeriod(self._blind_start, ts, self._blind_reason)
                self._blind_start = self._blind_reason = None
            res.state = self.state
            return res

        # 2. occupée : personne visible ou vue récemment, ou véhicule venu avec une personne
        #    encore présent (la personne qui décharge est souvent masquée par le véhicule)
        since_person = (ts - self._last_person).total_seconds() if self._last_person else None
        unloading = (
            bool(vehicles)
            and self.visit is not None
            and self.visit.has_person
            and since_person is not None
            and since_person < self.rules.parked_vehicle_s
        )
        if persons or unloading or (since_person is not None and since_person < self.rules.calm_seconds):
            self.state = res.state = SceneState.OCCUPIED
            return res

        # 3. calme
        self.state = res.state = SceneState.CALM
        w, h = self.monitor.size
        vehicle_boxes = [v.bbox.expand(max(8, v.bbox.width // 10), w, h) for v in vehicles]
        active_boxes = [a.bbox.expand(6, w, h) for a in self.active.values()]
        change = self.monitor.detect_changes(gray, ignore=vehicle_boxes + active_boxes)

        if change.global_change:
            # phares, éclairage public, bascule jour/nuit : on n'apprend pas sur une image passagère
            self._start_relearning(ts, "lighting")
            self._learn(gray, ts, False, self.rules.relearn_seconds)
            res.state = self.state
            res.rebaselined = True
            return res

        res.blobs = change.blobs
        self._update_candidates(change.blobs, ts, dt, change.weak_blobs, change.small_blobs)
        self._note_vehicle_contacts(vehicles, ts)
        res.removed = self._check_active(gray, ts)

        for cand in list(self.candidates):
            if cand.age(ts) >= self.rules.static_seconds and cand.presence_ratio >= self.rules.min_presence_ratio:
                if cand.small and self._vehicle_recent(ts):
                    continue  # petit objet près d'un véhicule garé (ridelle, rétroviseur…) : après son départ
                attached_s = self._attached_for(cand, ts)
                if attached_s is not None and attached_s < self.rules.attached_max_s:
                    continue  # remorque, coffre de toit… : on attend le départ du véhicule
                self.candidates.remove(cand)
                self._missed.pop(cand.id, None)
                self._probe_due.pop(cand.id, None)
                check = self._verify(gray, cand, self._probes.pop(cand.id, None))
                if check is not None and not check.ok:
                    self.monitor.absorb(gray, cand.bbox)  # rien de nouveau : la référence s'aligne
                    res.rejected.append(RejectedEvent(cand, check, ts))
                    continue
                res.confirmed.append(
                    ConfirmedEvent(
                        cand, self._visit_for(cand), cand.bbox.area / self.monitor.zone_area, ts, check, attached_s
                    )
                )

        protect = [c.bbox.expand(6, w, h) for c in self.candidates] + active_boxes + vehicle_boxes
        protect += [e.candidate.bbox.expand(6, w, h) for e in res.confirmed]
        self._take_probes(gray, ts)
        self.monitor.blend_reference(gray, self.rules.background_alpha, protect)
        if self.history is not None:
            self.history.maybe_add(gray, ts)
        return res

    # -- interne --------------------------------------------------------------
    def _blind_from(self, ts: datetime, reason: str) -> None:
        """Ouvre une période sans surveillance ; une période déjà ouverte garde son début et son motif."""
        if self._blind_start is None:
            self._blind_start, self._blind_reason = ts, reason

    def _start_relearning(self, ts: datetime, reason: str) -> None:
        self._blind_from(ts, reason)
        self.state = SceneState.RELEARNING
        self._learn_start = ts
        self._stable_since = None
        self.candidates.clear()
        self._missed.clear()
        self._probes.clear()
        self._probe_due.clear()

    def _learn(self, gray: np.ndarray, ts: datetime, has_actor: bool, needed: float) -> bool:
        """(Ré)apprend la référence ; vrai quand l'image est restée stable `needed` secondes.

        Le chronomètre repart si un acteur est présent ou si l'image s'écarte encore nettement
        de la référence en construction (phares qui passent, caméra qui bascule jour/nuit).
        Au-delà de `relearn_max_seconds`, on reprend quand même pour ne pas rester aveugle.
        """
        if self._learn_start is None:
            self._learn_start = ts
        if has_actor:
            self._stable_since = None
        elif self._stable_since is None or not self.monitor.has_reference:
            self.monitor.set_reference(gray)
            self._stable_since = ts
        elif self.monitor.changed_ratio(gray) > self.rules.global_change_ratio / 2:
            self.monitor.set_reference(gray)
            self._stable_since = ts
        else:
            self.monitor.blend_reference(gray, 0.2, selective=False)
        stable = self._stable_since is not None and (ts - self._stable_since).total_seconds() >= needed
        timeout = (ts - self._learn_start).total_seconds() >= self.rules.relearn_max_seconds
        if not (stable or (timeout and self.monitor.has_reference)):
            return False
        for a in self.active.values():
            cur = gray[a.bbox.y1 : a.bbox.y2, a.bbox.x1 : a.bbox.x2].copy()
            if a.patch is not None and not same_content(cur, a.patch):
                # le contenu n'est plus le même (objet enlevé pendant la coupure ou la perturbation) : on garde
                # l'ancienne apparence pour que l'enlèvement soit constaté
                a.absent_since = a.absent_since or ts
                continue
            a.patch = cur  # même objet, autre éclairage : on réapprend son apparence
            a.absent_since = None
        self._learn_start = self._stable_since = None
        return True

    def _verify(self, gray: np.ndarray, cand: Candidate, probe: Probe | None) -> Verification | None:
        if self.verification is None or self.history is None or self.monitor.reference is None:
            return None
        guard = timedelta(seconds=self.verification.history_guard_s)
        snaps = self.history.before(cand.first_seen - guard)
        return verify_candidate(gray, self.monitor.reference, cand.bbox, snaps, self.verification, probe)

    def _take_probes(self, gray: np.ndarray, ts: datetime) -> None:
        """Image témoin de chaque candidat, prise `stability_probe_s` après son apparition."""
        if self.verification is None:
            return
        alive = {c.id for c in self.candidates}
        for cid in [k for k in self._probes if k not in alive]:
            del self._probes[cid]
            self._probe_due.pop(cid, None)
        for cand in self.candidates:
            probe = self._probes.get(cand.id)
            if probe is None:
                if cand.age(ts) >= self.verification.stability_probe_s and cand.last_seen == ts:
                    self._probes[cand.id] = Probe(cand.bbox, crop_for(gray, cand.bbox))
                    self._probe_due[cand.id] = ts + PROBE_EVERY
            elif ts >= self._probe_due.get(cand.id, ts):
                probe.record(gray, self.verification.stability_similarity)
                self._probe_due[cand.id] = ts + PROBE_EVERY

    def _track_visit(self, actors: list[Detection], ts: datetime) -> None:
        if actors:
            biggest = max(a.bbox.area for a in actors)
            if self.visit is None:
                self.visit = Visit(start=ts, end=ts)
            v = self.visit
            v.end = ts
            v.has_person |= any(a.kind == DetectionKind.PERSON for a in actors)
            v.has_vehicle |= any(a.kind == DetectionKind.VEHICLE for a in actors)
            if biggest > v.best_actor_area:
                v.best_actor_area, v.best_frame_ts = biggest, ts
        elif self.visit and (ts - self.visit.end).total_seconds() > self.rules.visit_gap_s:
            self.past_visits.append(self.visit)
            self.visit = None

    def _visit_for(self, cand: Candidate) -> Visit | None:
        visits = list(self.past_visits) + ([self.visit] if self.visit else [])
        # un passage ne compte que s'il s'est terminé peu avant l'apparition (sinon : objet sans passage connu)
        max_gap = timedelta(seconds=self.rules.visit_gap_s + self.rules.calm_seconds + self.rules.link_window_s)
        before = [v for v in visits if v.start <= cand.first_seen and cand.first_seen - v.end <= max_gap]
        return before[-1] if before else None

    def _update_candidates(
        self,
        blobs: list[BBox],
        ts: datetime,
        dt: float,
        weak: list[BBox] | None = None,
        small: list[BBox] | None = None,
    ) -> None:
        """`blobs` créent ou entretiennent des candidats ; `small` (petite surface) créent des petits candidats ;
        `weak` (sous la surface de création) ne font qu'entretenir un candidat existant, dont la tache peut
        passer un moment sous le seuil."""
        matched: set[int] = set()
        small = small or []
        kind = {id(b): "strong" for b in blobs} | {id(b): "small" for b in small}
        known = blobs + small
        for blob in known + [w for w in weak or [] if not any(w == b for b in known)]:
            if any(blob.iou(a.bbox) > MATCH_IOU for a in self.active.values()):
                continue
            best, best_iou = None, 0.0
            for cand in self.candidates:
                iou = blob.iou(cand.bbox)
                contained = blob.intersection(cand.bbox) >= 0.8 * min(blob.area, cand.bbox.area)
                score = max(iou, MATCH_IOU if contained else 0.0)
                if score >= MATCH_IOU and score > best_iou and cand.id not in matched:
                    best, best_iou = cand, score
            k = kind.get(id(blob), "weak")
            if best is None and k == "weak":
                continue  # trop petit pour créer un candidat
            if best is None:
                cand = Candidate(self._next_id, blob, ts, ts, hits=1, checks=0, small=k == "small")
                self._next_id += 1
                self.candidates.append(cand)
                matched.add(cand.id)
            else:
                if k == "strong" or (k == "small" and best.small):  # une tache faible ne réduit pas la région
                    best.bbox = blob
                if k == "strong":
                    best.small = False  # a atteint la surface minimale : candidat normal
                best.last_seen = ts
                best.hits += 1
                matched.add(best.id)
        for cand in list(self.candidates):
            cand.checks += 1
            if cand.id in matched:
                self._missed[cand.id] = 0.0
            else:
                self._missed[cand.id] = self._missed.get(cand.id, 0.0) + dt
                if self._missed[cand.id] > self.rules.candidate_timeout_s:
                    self.candidates.remove(cand)
                    self._missed.pop(cand.id, None)

    def _note_vehicle_contacts(self, vehicles: list[Detection], ts: datetime) -> None:
        """Candidats touchant un véhicule présent : une remorque attelée, un porte-vélos, une portière ouverte
        ne sont pas reconnus comme partie du véhicule ; ils repartent avec lui."""
        w, h = self.monitor.size
        for cand in self.candidates:
            m = max(8, max(cand.bbox.width, cand.bbox.height) // 4)
            zone = cand.bbox.expand(m, w, h)
            if not any(v.bbox.intersection(zone) > 0 for v in vehicles):
                continue
            if self._attached_for(cand, ts) is None:
                cand.contact_since = ts
            cand.vehicle_contact = ts

    def _vehicle_recent(self, ts: datetime) -> bool:
        last = self._last_vehicle
        return last is not None and (ts - last).total_seconds() < self.rules.attached_release_s

    def _attached_for(self, cand: Candidate, ts: datetime) -> float | None:
        """Durée du contact en cours avec un véhicule (None : pas de contact depuis `attached_release_s`)."""
        if cand.vehicle_contact is None or cand.contact_since is None:
            return None
        if (ts - cand.vehicle_contact).total_seconds() >= self.rules.attached_release_s:
            return None
        return (ts - cand.contact_since).total_seconds()

    def _check_active(self, gray: np.ndarray, ts: datetime) -> list[int]:
        removed = []
        thr = self.rules.diff_threshold
        for dep in list(self.active.values()):
            if dep.patch is None:
                dep.patch = gray[dep.bbox.y1 : dep.bbox.y2, dep.bbox.x1 : dep.bbox.x2].copy()
                continue
            changed = SceneMonitor.patch_difference(gray, dep.patch, dep.bbox, thr)
            if changed > OBJECT_PATCH_CHANGED:
                dep.absent_since = dep.absent_since or ts
                if (ts - dep.absent_since).total_seconds() >= self.rules.clear_seconds:
                    removed.append(dep.deposit_id)
                    self.discard_active(dep.deposit_id, gray)
            else:
                dep.absent_since = None
                if changed < OBJECT_PATCH_STABLE:
                    cur = gray[dep.bbox.y1 : dep.bbox.y2, dep.bbox.x1 : dep.bbox.x2]
                    dep.patch = (0.95 * dep.patch + 0.05 * cur).astype(np.float32)
        return removed
