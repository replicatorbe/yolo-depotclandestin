"""Évaluation de la fiabilité sur des vidéos de référence annotées.

Un manifeste YAML décrit les vidéos et les dépôts attendus. Chaque vidéo est rejouée dans le
pipeline complet, chacune dans son propre répertoire de travail. Les alertes produites sont
appariées aux dépôts attendus.

Indicateurs : vrais positifs, fausses alertes, dépôts manqués, précision, rappel, délai moyen
entre le moment attendu et la confirmation, fausses alertes par heure de vidéo, candidats écartés
par raison. Ils sont donnés au total et par groupe (par exemple jour/nuit, statique/dynamique).
"""

from __future__ import annotations

import shutil
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import yaml

from depotwatch.config import AppConfig, CameraConfig, RulesConfig, VerificationConfig, ZoneConfig
from depotwatch.models.domain import BBox
from depotwatch.services.detector import Detector

DEFAULT_START = datetime(2000, 1, 1).astimezone()


@dataclass(slots=True)
class Expected:
    at: datetime
    bbox: list[float] | None = None


@dataclass(slots=True)
class Alert:
    appeared_at: datetime
    confirmed_at: datetime
    bbox: list[float]
    status: str


@dataclass(slots=True)
class Item:
    video: Path
    start: datetime
    expected: list[Expected]
    zones: list[ZoneConfig]
    rules: RulesConfig
    verification: VerificationConfig
    analysis_fps: float = 2.0
    fps: float | None = None
    freeze_s: float = 0.0
    group: dict[str, str] = field(default_factory=dict)
    tol_before: float = 5.0
    tol_after: float = 900.0
    min_iou: float = 0.05


@dataclass(slots=True)
class Metrics:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    hours: float = 0.0
    delays: list[float] = field(default_factory=list)
    review: int = 0  # alertes « à vérifier » (objet non reconnu)
    rejections: Counter = field(default_factory=Counter)

    def add(self, other: Metrics) -> None:
        self.tp += other.tp
        self.fp += other.fp
        self.fn += other.fn
        self.hours += other.hours
        self.delays += other.delays
        self.review += other.review
        self.rejections.update(other.rejections)

    @property
    def precision(self) -> float | None:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else None

    @property
    def recall(self) -> float | None:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else None

    @property
    def mean_delay_s(self) -> float | None:
        return sum(self.delays) / len(self.delays) if self.delays else None

    @property
    def fp_per_hour(self) -> float | None:
        return self.fp / self.hours if self.hours else None

    def to_dict(self) -> dict:
        return {
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "precision": self.precision,
            "recall": self.recall,
            "mean_delay_s": self.mean_delay_s,
            "fp_per_hour": self.fp_per_hour,
            "hours": round(self.hours, 3),
            "to_review": self.review,
            "rejections": dict(self.rejections),
        }


@dataclass(slots=True)
class ItemResult:
    item: Item
    alerts: list[Alert]
    metrics: Metrics


@dataclass(slots=True)
class Report:
    totals: Metrics
    groups: dict[str, Metrics]
    items: list[ItemResult]

    def to_dict(self) -> dict:
        return {
            "totals": self.totals.to_dict(),
            "groups": {k: v.to_dict() for k, v in sorted(self.groups.items())},
            "items": [
                {
                    "video": str(r.item.video),
                    "group": r.item.group,
                    "expected": len(r.item.expected),
                    "alerts": [{"appeared_at": a.appeared_at.isoformat(), "status": a.status} for a in r.alerts],
                    **{k: r.metrics.to_dict()[k] for k in ("tp", "fp", "fn")},
                }
                for r in self.items
            ],
        }

    def text(self) -> str:
        def fmt(v: float | None, pct: bool = False) -> str:
            if v is None:
                return "—"
            return f"{v * 100:.0f} %" if pct else f"{v:.1f}"

        def line(name: str, m: Metrics) -> str:
            return (
                f"{name:28s} trouvés {m.tp:3d}  manqués {m.fn:3d}  fausses alertes {m.fp:3d}  "
                f"précision {fmt(m.precision, True):>5s}  rappel {fmt(m.recall, True):>5s}  "
                f"délai {fmt(m.mean_delay_s):>6s} s  FA/h {fmt(m.fp_per_hour):>5s}"
            )

        out = [f"{len(self.items)} vidéo(s), {self.totals.hours:.2f} h", line("TOTAL", self.totals)]
        out += [line(k, v) for k, v in sorted(self.groups.items())]
        if self.totals.rejections:
            out.append("candidats écartés : " + ", ".join(f"{k} {v}" for k, v in self.totals.rejections.most_common()))
        if self.totals.review:
            out.append(f"alertes « à vérifier » (objet non reconnu) : {self.totals.review}")
        return "\n".join(out)


# -- manifeste -------------------------------------------------------------------


def _dt(value, start: datetime) -> datetime:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.astimezone()
    return datetime.fromisoformat(str(value)).astimezone()


def load_manifest(path: Path) -> list[Item]:
    path = Path(path)
    data = yaml.safe_load(path.read_text())
    d = data.get("defaults", {}) or {}
    items = []
    for raw in data.get("items", []):
        merged = {**d, **raw}
        start = _dt(merged["start"], DEFAULT_START) if merged.get("start") else DEFAULT_START
        expected = []
        for e in merged.get("expected", []) or []:
            at = start + timedelta(seconds=float(e["at_s"])) if "at_s" in e else _dt(e["at"], start)
            expected.append(Expected(at, e.get("bbox")))
        video = Path(merged["video"])
        items.append(
            Item(
                video=video if video.is_absolute() else (path.parent / video),
                start=start,
                expected=expected,
                zones=[ZoneConfig(**z) for z in merged["zones"]],
                rules=RulesConfig(**{**(d.get("rules") or {}), **(raw.get("rules") or {})}),
                verification=VerificationConfig(**{**(d.get("verification") or {}), **(raw.get("verification") or {})}),
                analysis_fps=float(merged.get("analysis_fps", 2.0)),
                fps=merged.get("fps"),
                freeze_s=float(merged.get("freeze_s", 0.0)),
                group={str(k): str(v) for k, v in (merged.get("group") or {}).items()},
                tol_before=float(merged.get("tolerance_before_s", 5.0)),
                tol_after=float(merged.get("tolerance_after_s", 900.0)),
                min_iou=float(merged.get("min_iou", 0.05)),
            )
        )
    return items


# -- appariement -----------------------------------------------------------------


def _iou(a: list[float], b: list[float]) -> float:
    s = 10000
    ba = BBox(*(round(v * s) for v in a))
    bb = BBox(*(round(v * s) for v in b))
    return ba.iou(bb)


def match(
    expected: list[Expected], alerts: list[Alert], tol_before: float, tol_after: float, min_iou: float
) -> tuple[list[tuple[Expected, Alert]], list[Alert], list[Expected]]:
    """Appariement optimal pour des fenêtres de même largeur : chaque attendu, dans l'ordre chronologique,
    prend l'alerte libre compatible la plus ancienne (maximise le nombre d'appariements)."""
    free = sorted(alerts, key=lambda a: a.appeared_at)
    pairs, missed = [], []
    for exp in sorted(expected, key=lambda e: e.at):
        chosen = None
        for a in free:
            gap = (a.appeared_at - exp.at).total_seconds()
            if not -tol_before <= gap <= tol_after:
                continue
            if exp.bbox is not None and _iou(exp.bbox, a.bbox) < min_iou:
                continue
            chosen = a
            break
        if chosen is None:
            missed.append(exp)
        else:
            free.remove(chosen)
            pairs.append((exp, chosen))
    return pairs, free, missed


# -- exécution -------------------------------------------------------------------


def run_item(item: Item, detector: Detector, workdir: Path, detector_cfg=None) -> ItemResult:
    from depotwatch.app import Application  # import tardif : évite un cycle
    from depotwatch.services.video_source import FileSource

    if workdir.exists():
        shutil.rmtree(workdir)
    cfg = AppConfig(
        data_dir=workdir,
        **({"detector": detector_cfg} if detector_cfg is not None else {}),
        verification=item.verification,
        cameras=[
            CameraConfig(
                id="bench",
                name=item.video.stem,
                url="file://" + str(item.video),
                analysis_fps=item.analysis_fps,
                zones=item.zones,
                rules=item.rules,
            )
        ],
    )
    source = FileSource(str(item.video), start=item.start, freeze_s=item.freeze_s, fps=item.fps)
    app = Application(cfg, detector=detector, sources={"bench": source})
    ctrl = app.cameras["bench"]
    try:
        ctrl.run()
        deps = app.repo.list(limit=10000)
    finally:
        app.repo.close()
    alerts = [Alert(d.appeared_at, d.confirmed_at, d.bbox, d.status.value) for d in deps]
    pairs, fps, fns = match(item.expected, alerts, item.tol_before, item.tol_after, item.min_iou)
    m = Metrics(
        tp=len(pairs),
        fp=len(fps),
        fn=len(fns),
        hours=source.duration_s / 3600,
        delays=[(a.confirmed_at - e.at).total_seconds() for e, a in pairs],
        review=sum(1 for a in alerts if a.status == "to_review"),
        rejections=Counter(ctrl.rejections),
    )
    return ItemResult(item, alerts, m)


def run_manifest(
    path: Path, detector: Detector, workdir: Path | None = None, progress=None, detector_cfg=None
) -> Report:
    items = load_manifest(path)
    tmp = None
    if workdir is None:
        tmp = tempfile.TemporaryDirectory(prefix="depotwatch-eval-")
        workdir = Path(tmp.name)
    totals, groups, results = Metrics(), {}, []
    try:
        for i, item in enumerate(items):
            res = run_item(item, detector, Path(workdir) / f"{i:04d}", detector_cfg)
            results.append(res)
            totals.add(res.metrics)
            for k, v in item.group.items():
                groups.setdefault(f"{k}={v}", Metrics()).add(res.metrics)
            if progress:
                progress(i + 1, len(items), res)
    finally:
        if tmp is not None:
            tmp.cleanup()
    return Report(totals, groups, results)
