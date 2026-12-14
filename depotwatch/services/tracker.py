"""Suivi des acteurs (personnes, véhicules) d'image en image, propre à chaque caméra.

Association gloutonne par type : recouvrement (IoU) ou proximité des centres. Une piste survit à une
courte absence (occultation). Les pistes terminées restent en mémoire un moment, pour relier un dépôt
confirmé à l'acteur qui s'est approché de l'objet (« auteur probable »). Rien n'est écrit sur disque.
"""

from __future__ import annotations

import itertools
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime

from depotwatch.models.domain import BBox, Detection, DetectionKind

MAX_POINTS = 4000  # ≈ 33 min à 2 images/s : bien au-delà de la mémoire utile pour relier un dépôt
KIND_FR = {DetectionKind.PERSON: "personne", DetectionKind.VEHICLE: "véhicule"}


@dataclass(slots=True)
class Track:
    id: int
    kind: DetectionKind
    # bornée : une voiture garée détectée en continu ajouterait ~170 000 points par jour
    points: deque = field(default_factory=lambda: deque(maxlen=MAX_POINTS))
    first_ts: datetime | None = None
    best_area: int = 0
    best_ts: datetime | None = None
    best_box: BBox | None = None
    labels: dict = field(default_factory=dict)  # étiquette YOLO → nombre d'images

    @property
    def main_label(self) -> str | None:
        return max(self.labels, key=self.labels.get) if self.labels else None

    @property
    def first(self) -> datetime:
        return self.first_ts if self.first_ts is not None else self.points[0][0]

    @property
    def last(self) -> datetime:
        return self.points[-1][0]

    @property
    def box(self) -> BBox:
        return self.points[-1][1]

    def predict(self, ts: datetime) -> BBox:
        """Position attendue à `ts` (vitesse constante estimée sur les deux derniers points)."""
        if len(self.points) < 2:
            return self.box
        (t0, b0), (t1, b1) = self.points[-2], self.points[-1]
        dt = (t1 - t0).total_seconds()
        if dt <= 0:
            return b1
        k = (ts - t1).total_seconds() / dt
        dx, dy = (b1.x1 - b0.x1) * k, (b1.y1 - b0.y1) * k
        return BBox(int(b1.x1 + dx), int(b1.y1 + dy), int(b1.x2 + dx), int(b1.y2 + dy))

    def add(self, ts: datetime, box: BBox, label: str | None = None) -> None:
        if self.first_ts is None:
            self.first_ts = ts
        self.points.append((ts, box))
        if label:
            self.labels[label] = self.labels.get(label, 0) + 1
        if box.area > self.best_area:
            self.best_area, self.best_ts, self.best_box = box.area, ts, box


def _center_dist(a: BBox, b: BBox) -> float:
    return (((a.x1 + a.x2) - (b.x1 + b.x2)) ** 2 + ((a.y1 + a.y2) - (b.y1 + b.y2)) ** 2) ** 0.5 / 2


class Tracker:
    def __init__(
        self, max_missing_s: float = 3.0, iou_min: float = 0.15, max_dist_ratio: float = 1.0, memory_s: float = 900.0
    ):
        self.max_missing_s, self.iou_min = max_missing_s, iou_min
        self.max_dist_ratio, self.memory_s = max_dist_ratio, memory_s
        self.active: list[Track] = []
        self.finished: list[Track] = []
        self._ids = itertools.count(1)

    def update(self, detections: list[Detection], ts: datetime) -> list[Track]:
        actors = [d for d in detections if d.kind in (DetectionKind.PERSON, DetectionKind.VEHICLE)]
        free = list(self.active)
        pairs = []
        for d in actors:
            for t in free:
                if t.kind != d.kind:
                    continue
                pred = t.predict(ts)
                iou = d.bbox.iou(pred)
                size = max(d.bbox.width, d.bbox.height, t.box.width, t.box.height)
                dist = _center_dist(d.bbox, pred)
                if iou >= self.iou_min or dist <= self.max_dist_ratio * size:
                    pairs.append((iou - dist / max(1, size), d, t))
        used_d, used_t = set(), set()
        for _, d, t in sorted(pairs, key=lambda p: -p[0]):
            if id(d) in used_d or t.id in used_t:
                continue
            t.add(ts, d.bbox, d.label)
            used_d.add(id(d))
            used_t.add(t.id)
        for d in actors:
            if id(d) not in used_d:
                t = Track(next(self._ids), d.kind)
                t.add(ts, d.bbox, d.label)
                self.active.append(t)
        still = []
        for t in self.active:
            if (ts - t.last).total_seconds() > self.max_missing_s:
                self.finished.append(t)
            else:
                still.append(t)
        self.active = still
        self.finished = [t for t in self.finished if (ts - t.last).total_seconds() <= self.memory_s]
        return self.active

    def all_tracks(self) -> list[Track]:
        return self.finished + self.active


@dataclass(slots=True)
class Author:
    track: Track
    contact_ts: datetime
    vehicle: Track | None = None

    @property
    def contact_box(self) -> BBox:
        return next(b for ts, b in self.track.points if ts == self.contact_ts)

    def summary(self) -> str:
        t = self.track
        s = (
            f"{KIND_FR[t.kind]} arrivée {t.first:%H:%M:%S}, au contact de l'objet {self.contact_ts:%H:%M:%S}, "
            f"partie {t.last:%H:%M:%S}"
        )
        if self.vehicle is not None:
            v = self.vehicle
            s += f" · véhicule présent {v.first:%H:%M:%S}–{v.last:%H:%M:%S}"
        return s


def author_for(
    tracker: Tracker,
    region: BBox,
    appeared_at: datetime,
    link_window_s: float = 60.0,
    margin: float = 0.5,
    min_points: int = 3,
) -> Author | None:
    """Acteur passé au contact de la région de l'objet avant son apparition.

    Préférence : une personne plutôt qu'un véhicule, puis la piste restée le plus longtemps au contact,
    puis la plus récente. Les pistes très courtes (fausses détections isolées) sont ignorées.
    """
    m = int(max(region.width, region.height) * margin) + 4
    zone = BBox(region.x1 - m, region.y1 - m, region.x2 + m, region.y2 + m)
    best: tuple | None = None
    for t in tracker.all_tracks():
        if len(t.points) < min_points:
            continue
        gap = (appeared_at - t.last).total_seconds()  # > 0 : parti avant l'apparition
        if t.first > appeared_at or gap > link_window_s or -gap > link_window_s:
            continue
        contacts = [ts for ts, b in t.points if b.intersection(zone) > 0 and ts <= appeared_at]
        if not contacts:
            continue
        key = (t.kind == DetectionKind.PERSON, len(contacts), contacts[-1])
        if best is None or key > best[0]:
            best = (key, t, contacts[-1])
    if best is None:
        return None
    _, track, contact = best
    vehicle = None
    if track.kind == DetectionKind.PERSON:
        size = max(track.best_box.width, track.best_box.height) if track.best_box else 50
        persons = list(track.points)[:: max(1, len(track.points) // 20)]
        best_v: tuple | None = None
        for v in tracker.all_tracks():
            if v.kind != DetectionKind.VEHICLE or v.last < track.first or v.first > track.last:
                continue
            # écart relatif à la taille du véhicule : < 0 = assez proche pour que la personne en soit sortie
            gap = min(
                _center_dist(vb, pb) - 1.5 * size - max(vb.width, vb.height) / 2
                for _, vb in list(v.points)[:: max(1, len(v.points) // 20)]
                for _, pb in persons
            )
            if gap > 0:
                continue
            # le véhicule de la personne reste près d'elle (souvent garé) ; une voiture de passage ne fait que croiser
            together = (min(v.last, track.last) - max(v.first, track.first)).total_seconds()
            key = (-round(gap / size), together)  # le plus proche d'abord, puis la plus longue présence commune
            if best_v is None or key > best_v[0]:
                best_v = (key, v)
        vehicle = best_v[1] if best_v else None
    return Author(track, contact, vehicle)
