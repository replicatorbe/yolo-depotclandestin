"""Machine à états « dépôt » pour une caméra.

Cycle :
1. apprentissage de la référence (scène sans personne) ;
2. scène « occupée » tant qu'une personne est près de la zone : aucune décision ;
3. scène « calme » : les régions apparues deviennent des candidats ; un candidat présent
   au même endroit pendant `static_seconds` devient un dépôt confirmé ;
4. un dépôt confirmé est surveillé : s'il disparaît pendant `clear_seconds`, il est « enlevé ».
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum

import numpy as np

from depotwatch.config import RulesConfig
from depotwatch.models.domain import BBox, Candidate, Detection, DetectionKind, Visit
from depotwatch.services.scene_monitor import SceneMonitor

MATCH_IOU = 0.3
OBJECT_PATCH_CHANGED = 0.5  # au-delà : l'objet n'est plus là
OBJECT_PATCH_STABLE = 0.2  # en deçà : l'objet est toujours là


class SceneState(StrEnum):
    WARMING_UP = "warming_up"
    CALM = "calm"
    OCCUPIED = "occupied"
    OFFLINE = "offline"


SCENE_STATE_LABELS = {
    SceneState.WARMING_UP: "apprentissage",
    SceneState.CALM: "calme",
    SceneState.OCCUPIED: "occupée",
    SceneState.OFFLINE: "hors ligne",
}


@dataclass(slots=True)
class ConfirmedEvent:
    candidate: Candidate
    visit: Visit | None
    area_ratio: float
    ts: datetime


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
    rebaselined: bool = False
    actors: list[Detection] = field(default_factory=list)
    blobs: list[BBox] = field(default_factory=list)


class DepositEngine:
    def __init__(self, monitor: SceneMonitor, rules: RulesConfig):
        self.monitor = monitor
        self.rules = rules
        self.candidates: list[Candidate] = []
        self.active: dict[int, ActiveDeposit] = {}
        self.visit: Visit | None = None
        self.past_visits: deque[Visit] = deque(maxlen=50)
        self.state = SceneState.WARMING_UP
        self._next_id = 1
        self._warm_start: datetime | None = None
        self._last_person: datetime | None = None
        self._last_step: datetime | None = None
        self._missed: dict[int, float] = {}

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
        dt = (ts - self._last_step).total_seconds() if self._last_step else 0.0
        dt = min(max(dt, 0.0), 10.0)
        self._last_step = ts

        actors = [d for d in detections if d.is_actor and self.monitor.overlaps_actor_zone(d.bbox)]
        persons = [d for d in actors if d.kind == DetectionKind.PERSON]
        vehicles = [d for d in actors if d.kind == DetectionKind.VEHICLE]
        self._track_visit(actors, ts)
        if persons:
            self._last_person = ts

        res = StepResult(self.state, actors=actors)

        # 1. apprentissage
        if not self.monitor.has_reference or self.state == SceneState.WARMING_UP:
            self.state = res.state = self._warm_up(gray, ts, bool(actors))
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
            self.monitor.set_reference(gray)
            self.candidates.clear()
            self._missed.clear()
            for a in self.active.values():  # l'apparence des dépôts change aussi : on la réapprend
                a.patch = gray[a.bbox.y1 : a.bbox.y2, a.bbox.x1 : a.bbox.x2].copy()
                a.absent_since = None
            res.rebaselined = True
            return res

        res.blobs = change.blobs
        self._update_candidates(change.blobs, ts, dt)
        res.removed = self._check_active(gray, ts)

        for cand in list(self.candidates):
            if cand.age(ts) >= self.rules.static_seconds and cand.presence_ratio >= self.rules.min_presence_ratio:
                self.candidates.remove(cand)
                self._missed.pop(cand.id, None)
                res.confirmed.append(
                    ConfirmedEvent(cand, self._visit_for(cand), cand.bbox.area / self.monitor.zone_area, ts)
                )

        protect = [c.bbox.expand(6, w, h) for c in self.candidates] + active_boxes + vehicle_boxes
        protect += [e.candidate.bbox.expand(6, w, h) for e in res.confirmed]
        self.monitor.blend_reference(gray, self.rules.background_alpha, protect)
        return res

    # -- interne --------------------------------------------------------------
    def _warm_up(self, gray: np.ndarray, ts: datetime, has_actor: bool) -> SceneState:
        if has_actor:
            self._warm_start = None
            return SceneState.WARMING_UP
        if self._warm_start is None or not self.monitor.has_reference:
            self._warm_start = ts
            self.monitor.set_reference(gray)
        else:
            self.monitor.blend_reference(gray, 0.2)
        if (ts - self._warm_start).total_seconds() >= self.rules.warmup_seconds:
            for a in self.active.values():
                if a.patch is None:
                    a.patch = gray[a.bbox.y1 : a.bbox.y2, a.bbox.x1 : a.bbox.x2].copy()
            return SceneState.CALM
        return SceneState.WARMING_UP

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
        before = [v for v in visits if v.start <= cand.first_seen]
        return before[-1] if before else None

    def _update_candidates(self, blobs: list[BBox], ts: datetime, dt: float) -> None:
        matched: set[int] = set()
        for blob in blobs:
            if any(blob.iou(a.bbox) > MATCH_IOU for a in self.active.values()):
                continue
            best, best_iou = None, 0.0
            for cand in self.candidates:
                iou = blob.iou(cand.bbox)
                contained = blob.intersection(cand.bbox) >= 0.8 * min(blob.area, cand.bbox.area)
                score = max(iou, MATCH_IOU if contained else 0.0)
                if score >= MATCH_IOU and score > best_iou and cand.id not in matched:
                    best, best_iou = cand, score
            if best is None:
                cand = Candidate(self._next_id, blob, ts, ts, hits=1, checks=0)
                self._next_id += 1
                self.candidates.append(cand)
                matched.add(cand.id)
            else:
                best.bbox, best.last_seen = blob, ts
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
