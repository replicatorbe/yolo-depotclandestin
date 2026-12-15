"""Contrôle croisé d'une journée : objets apparus dans les enregistrements, comparés aux alertes du direct.

Une proposition sans alerte correspondante devient un dépôt « à vérifier » (manqué possible), sans
notification, avec ses images. Le contrôle est consigné et n'est jamais refait pour une journée réussie.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta

import cv2
import numpy as np

from depotwatch.config import CameraConfig, CrosscheckConfig
from depotwatch.crosscheck.sources import truncated
from depotwatch.datasets.timelapse import TimelapseMiner
from depotwatch.models.domain import BBox, Deposit, DepositStatus
from depotwatch.views.renderer import render_deposit

log = logging.getLogger(__name__)
NOTE = "contrôle croisé"
SCALE = 10000


@dataclass(slots=True)
class RunResult:
    frames: int = 0
    proposals: int = 0
    matched: int = 0
    missed: int = 0
    damaged: int = 0  # images clés tronquées écartées (spec 025)
    skipped: bool = False
    error: str | None = None


def _iou(a: list[float], b: list[float]) -> float:
    return BBox(*(round(v * SCALE) for v in a)).iou(BBox(*(round(v * SCALE) for v in b)))


def match_alert(ts: datetime, bbox: list[float], alerts: list[Deposit], before_s: float, after_s: float) -> bool:
    """Vrai si une alerte de la caméra couvre ce lieu (recouvrement ≥ 0,1) à ce moment (fenêtre)."""
    for a in alerts:
        if a.appeared_at - timedelta(seconds=before_s) <= ts <= a.appeared_at + timedelta(seconds=after_s):
            if _iou(bbox, a.bbox) >= 0.1:
                return True
    return False


def _inside(points, x: float, y: float) -> bool:
    poly = np.array(points, np.float32)
    return cv2.pointPolygonTest(poly, (x, y), False) >= 0


def strip_before_after(before: np.ndarray, after: np.ndarray, box: BBox, t_before: str, t_after: str) -> np.ndarray:
    tiles = []
    for img, caption in ((before, t_before), (after, t_after)):
        h, w = img.shape[:2]
        m = max(40, int(max(box.width, box.height) * 1.5))
        crop = img[max(0, box.y1 - m) : min(h, box.y2 + m), max(0, box.x1 - m) : min(w, box.x2 + m)]
        tile = cv2.resize(crop, (320, 240))
        cv2.rectangle(tile, (0, 0), (319, 22), (0, 0, 0), -1)
        cv2.putText(tile, caption, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
    return np.hstack(tiles)


def run_crosscheck(
    day: date, camera: CameraConfig, source, repo, store, detector, judge, cfg: CrosscheckConfig
) -> RunResult:
    key = day.isoformat()
    if repo.has_crosscheck(key, camera.id):
        return RunResult(skipped=True)
    t0, started = time.monotonic(), datetime.now().astimezone()
    start = datetime(day.year, day.month, day.day).astimezone()
    end = start + timedelta(days=1)
    res = RunResult()
    watch = next(z for z in camera.zones if z.kind == "watch")
    excludes = [z.points for z in camera.zones if z.kind == "exclude"]
    try:
        miner = TimelapseMiner(watch.points, detector, judge=judge, judge_min=0.05)
        proposals = []
        for ts, img in source.frames(start, end):
            if truncated(img):  # défense en profondeur : toute source, jamais dans la référence ni « avant »
                res.damaged += 1
                continue
            res.frames += 1
            proposals += miner.feed(ts, img)
        alerts = repo.deposits_between(camera.id, start - timedelta(hours=1), end + timedelta(hours=1))
        for p in proposals:
            h, w = p.after.shape[:2]
            norm = p.bbox.to_normalized(w, h)
            cx, cy = (norm[0] + norm[2]) / 2, (norm[1] + norm[3]) / 2
            if any(_inside(ex, cx, cy) for ex in excludes):
                continue  # bulles, poubelle… : zones exclues par la configuration
            res.proposals += 1
            if match_alert(p.ts, norm, alerts, cfg.match_before_s, cfg.match_after_s):
                res.matched += 1
                continue
            twins = [
                a
                for a in alerts
                if (a.note or "").startswith(NOTE)
                and abs((a.appeared_at - p.ts).total_seconds()) <= 300
                and _iou(norm, a.bbox) >= 0.3
            ]
            if twins:
                continue
            folder = store.folder_for(camera.id, p.ts)
            dep = Deposit(
                camera_id=camera.id,
                status=DepositStatus.TO_REVIEW,
                appeared_at=p.ts,
                confirmed_at=started,
                bbox=norm,
                area_ratio=round(p.bbox.area / (w * h), 5),
                updated_at=started,
                before_path=store.save_jpeg(folder, "avant.jpg", p.before),
                after_path=store.save_jpeg(folder, "apres.jpg", p.after),
                annotated_path=store.save_jpeg(
                    folder, "annotee.jpg", render_deposit(p.after, camera.zones, p.bbox, "manqué possible")
                ),
                timeline_path=store.save_jpeg(
                    folder, "frise.jpg", strip_before_after(p.before, p.after, p.bbox, "avant", f"après  {p.ts:%H:%M}")
                ),
                note=f"{NOTE} du {day:%d/%m/%Y}",
                verification=f"{NOTE} : non détecté en direct (apparu vers {p.ts:%H:%M}, enregistrements du VMS)",
            )
            repo.add(dep)
            alerts.append(dep)
            res.missed += 1
    except Exception as exc:  # noqa: BLE001 — consigné ; nouvel essai la nuit suivante
        res.error = type(exc).__name__ + (f" : {exc}" if isinstance(exc, (FileNotFoundError, ValueError)) else "")
        log.warning("contrôle croisé %s %s : échec (%s)", camera.id, key, res.error)
    repo.add_crosscheck(
        key,
        camera.id,
        started,
        res.frames,
        res.proposals,
        res.matched,
        res.missed,
        res.error,
        round(time.monotonic() - t0, 1),
    )
    log.info(
        "contrôle croisé %s %s : %d images (%d abîmée(s) écartée(s)), %d proposition(s), %d retrouvée(s), "
        "%d manquée(s) possible(s)",
        camera.id,
        key,
        res.frames,
        res.damaged,
        res.proposals,
        res.matched,
        res.missed,
    )
    return res
