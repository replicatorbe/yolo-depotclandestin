"""Objets du domaine : rectangles, détections, passages, candidats, dépôts."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum


@dataclass(frozen=True, slots=True)
class BBox:
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)

    @property
    def area(self) -> int:
        return self.width * self.height

    def intersection(self, other: BBox) -> int:
        w = min(self.x2, other.x2) - max(self.x1, other.x1)
        h = min(self.y2, other.y2) - max(self.y1, other.y1)
        return max(0, w) * max(0, h)

    def iou(self, other: BBox) -> float:
        inter = self.intersection(other)
        union = self.area + other.area - inter
        return inter / union if union else 0.0

    def expand(self, px: int, max_w: int | None = None, max_h: int | None = None) -> BBox:
        x2 = self.x2 + px if max_w is None else min(max_w, self.x2 + px)
        y2 = self.y2 + px if max_h is None else min(max_h, self.y2 + px)
        return BBox(max(0, self.x1 - px), max(0, self.y1 - px), x2, y2)

    def scale(self, sx: float, sy: float) -> BBox:
        return BBox(int(self.x1 * sx), int(self.y1 * sy), int(self.x2 * sx), int(self.y2 * sy))

    def to_normalized(self, w: int, h: int) -> list[float]:
        return [round(self.x1 / w, 4), round(self.y1 / h, 4), round(self.x2 / w, 4), round(self.y2 / h, 4)]

    @staticmethod
    def from_normalized(n: list[float], w: int, h: int) -> BBox:
        return BBox(int(n[0] * w), int(n[1] * h), int(n[2] * w), int(n[3] * h))


class DetectionKind(StrEnum):
    PERSON = "actor_person"
    VEHICLE = "actor_vehicle"
    OBJECT = "object"
    OTHER = "other"


@dataclass(frozen=True, slots=True)
class Detection:
    label: str
    confidence: float
    bbox: BBox
    kind: DetectionKind

    @property
    def is_actor(self) -> bool:
        return self.kind in (DetectionKind.PERSON, DetectionKind.VEHICLE)


@dataclass(slots=True)
class Visit:
    """Passage : présence de personnes et/ou véhicules près de la zone."""

    start: datetime
    end: datetime
    has_person: bool = False
    has_vehicle: bool = False
    best_frame_ts: datetime | None = None
    best_actor_area: int = 0


@dataclass(slots=True)
class Candidate:
    """Région apparue par rapport à la référence, en observation."""

    id: int
    bbox: BBox
    first_seen: datetime
    last_seen: datetime
    hits: int = 1
    checks: int = 1
    vehicle_contact: datetime | None = None  # dernier contact avec un véhicule présent (remorque, coffre…)
    contact_since: datetime | None = None  # début du contact en cours
    small: bool = False  # tache jamais arrivée à la surface minimale (petit objet : seulement si le juge y croit)

    @property
    def presence_ratio(self) -> float:
        return self.hits / self.checks if self.checks else 0.0

    def age(self, now: datetime) -> float:
        return (now - self.first_seen).total_seconds()


class DepositStatus(StrEnum):
    CONFIRMED = "confirmed"
    TO_REVIEW = "to_review"
    TRUE_POSITIVE = "true_positive"
    FALSE_POSITIVE = "false_positive"
    REMOVED = "removed"


STATUS_LABELS = {
    DepositStatus.CONFIRMED: "Dépôt détecté",
    DepositStatus.TO_REVIEW: "Incertain (objet non reconnu)",
    DepositStatus.TRUE_POSITIVE: "Vrai dépôt",
    DepositStatus.FALSE_POSITIVE: "Fausse alerte",
    DepositStatus.REMOVED: "Enlevé",
}


ACTIVE_STATUSES = (DepositStatus.CONFIRMED, DepositStatus.TO_REVIEW, DepositStatus.TRUE_POSITIVE)


@dataclass(slots=True)
class Deposit:
    camera_id: str
    status: DepositStatus
    appeared_at: datetime
    confirmed_at: datetime
    bbox: list[float]
    area_ratio: float
    updated_at: datetime
    id: int | None = None
    removed_at: datetime | None = None
    visit_start: datetime | None = None
    visit_end: datetime | None = None
    label: str | None = None
    label_confidence: float | None = None
    before_path: str | None = None
    after_path: str | None = None
    annotated_path: str | None = None
    visit_path: str | None = None
    clip_path: str | None = None
    note: str | None = None
    verification: str | None = None
    hd_path: str | None = None
    author_path: str | None = None
    plate_verdict: str | None = None
    timeline_path: str | None = None
    extra: dict = field(default_factory=dict)

    @property
    def status_label(self) -> str:
        return STATUS_LABELS[self.status]

    @property
    def is_active(self) -> bool:
        return self.status in ACTIVE_STATUSES and self.removed_at is None

    def to_dict(self) -> dict:
        def iso(d: datetime | None) -> str | None:
            return d.isoformat() if d else None

        return {
            "id": self.id,
            "camera_id": self.camera_id,
            "status": self.status.value,
            "status_label": self.status_label,
            "appeared_at": iso(self.appeared_at),
            "confirmed_at": iso(self.confirmed_at),
            "removed_at": iso(self.removed_at),
            "visit_start": iso(self.visit_start),
            "visit_end": iso(self.visit_end),
            "bbox": self.bbox,
            "area_ratio": self.area_ratio,
            "label": self.label,
            "label_confidence": self.label_confidence,
            "before_path": self.before_path,
            "after_path": self.after_path,
            "annotated_path": self.annotated_path,
            "visit_path": self.visit_path,
            "clip_path": self.clip_path,
            "note": self.note,
            "verification": self.verification,
            "hd_path": self.hd_path,
            "author_path": self.author_path,
            "plate_verdict": self.plate_verdict,
            "timeline_path": self.timeline_path,
            "updated_at": iso(self.updated_at),
        }
