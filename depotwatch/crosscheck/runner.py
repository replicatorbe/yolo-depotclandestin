"""Contrôle croisé d'une journée : objets apparus dans les enregistrements, comparés aux alertes du direct.

Une proposition sans alerte correspondante devient un dépôt « à vérifier » (manqué possible), sans
notification, avec ses images. Le contrôle est consigné et n'est jamais refait pour une journée réussie.

Spec 031 : une proposition n'est pas un manqué si elle touche un dépôt déjà signalé et encore présent
(quelqu'un fouille ou complète le tas), ni si l'objet a disparu dix minutes plus tard (personne accroupie
non reconnue, caddie, poussette…).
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
from depotwatch.services.verifier import similarity
from depotwatch.views.renderer import render_deposit

log = logging.getLogger(__name__)
NOTE = "contrôle croisé"
SCALE = 10000
KNOWN_MARGIN = 0.5  # dépôt connu élargi de la moitié de son plus grand côté…
KNOWN_MIN_MARGIN = 0.01  # … et d'au moins 1 % de l'image
KNOWN_COVER = 0.25  # part de la proposition dans cette zone pour la rattacher au dépôt
PERSIST_SIMILARITY = 0.6  # même seuil que la stabilité du repérage


@dataclass(slots=True)
class RunResult:
    frames: int = 0
    proposals: int = 0
    matched: int = 0
    missed: int = 0
    damaged: int = 0  # images clés tronquées écartées (spec 025)
    known: int = 0  # sur un dépôt déjà signalé et encore présent (spec 031)
    transient: int = 0  # disparue peu après (spec 031)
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


def known_deposit_at(ts: datetime, bbox: list[float], deposits: list[Deposit]) -> Deposit | None:
    """Dépôt déjà signalé, présent à `ts`, que la proposition touche (boîte élargie, recouvrement partiel).

    Les dépôts du contrôle de nuit sont ignorés : jamais suivis en direct, ils ne sont jamais « enlevés » et
    masqueraient pour toujours un nouveau dépôt au même endroit.
    """
    x1, y1, x2, y2 = bbox
    area = max(1e-9, (x2 - x1) * (y2 - y1))
    for d in deposits:
        if d.status == DepositStatus.FALSE_POSITIVE or (d.note or "").startswith(NOTE):
            continue
        if d.appeared_at > ts or (d.removed_at is not None and d.removed_at < ts):
            continue
        a1, b1, a2, b2 = d.bbox
        m = max(KNOWN_MIN_MARGIN, KNOWN_MARGIN * max(a2 - a1, b2 - b1))
        iw = min(x2, a2 + m) - max(x1, a1 - m)
        ih = min(y2, b2 + m) - max(y1, b1 - m)
        if iw > 0 and ih > 0 and iw * ih / area >= KNOWN_COVER:
            return d
    return None


def _gray(img: np.ndarray) -> np.ndarray:
    return (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img).astype(np.float32)


@dataclass(slots=True)
class _Watch:
    proposal: object
    due: datetime
    gray: np.ndarray
    looks: int = 0


class PersistenceFilter:
    """Garde une proposition si l'objet est encore là `delay_s` plus tard (une des `checks` images suivantes).

    Une seule image ressemblante suffit : un passant ou une voiture peut masquer l'objet sur une image.
    Sans image ultérieure (fin des enregistrements), la proposition est gardée.
    """

    def __init__(self, delay_s: float, checks: int):
        self.delay = timedelta(seconds=delay_s)
        self.checks = checks
        self.watching: list[_Watch] = []
        self.dropped = 0

    def add(self, proposal, seen_at: datetime) -> list:
        if self.delay.total_seconds() <= 0:
            return [proposal]
        self.watching.append(_Watch(proposal, seen_at + self.delay, _gray(proposal.after)))
        return []

    def feed(self, ts: datetime, img: np.ndarray) -> list:
        due = [w for w in self.watching if ts >= w.due]
        if not due:
            return []
        cur, kept = _gray(img), []
        for w in due:
            if cur.shape == w.gray.shape and similarity(cur, w.gray, w.proposal.bbox) >= PERSIST_SIMILARITY:
                kept.append(w)
            else:
                w.looks += 1
        gone = [w for w in due if w.looks >= self.checks]
        self.dropped += len(gone)
        self.watching = [w for w in self.watching if w not in kept and w not in gone]
        return [w.proposal for w in kept]

    def finish(self) -> list:
        rest, self.watching = [w.proposal for w in self.watching], []
        return rest


def _inside(points, x: float, y: float) -> bool:
    poly = np.array(points, np.float32)
    return cv2.pointPolygonTest(poly, (x, y), False) >= 0


def _excluded(p, excludes) -> bool:
    """Bulles, poubelle… : zones exclues par la configuration (centre de la proposition)."""
    h, w = p.after.shape[:2]
    x1, y1, x2, y2 = p.bbox.to_normalized(w, h)
    return any(_inside(ex, (x1 + x2) / 2, (y1 + y2) / 2) for ex in excludes)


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
        persist = PersistenceFilter(cfg.persist_check_s, cfg.persist_checks)
        proposals = []
        for ts, img in source.frames(start, end):
            if truncated(img):  # défense en profondeur : toute source, jamais dans la référence ni « avant »
                res.damaged += 1
                continue
            res.frames += 1
            proposals += persist.feed(ts, img)
            for p in miner.feed(ts, img):
                if not _excluded(p, excludes):
                    proposals += persist.add(p, ts)
        proposals += persist.finish()
        proposals.sort(key=lambda p: p.ts)
        res.transient = res.proposals = persist.dropped
        alerts = repo.deposits_between(camera.id, start - timedelta(hours=1), end + timedelta(hours=1))
        present = repo.deposits_active_between(camera.id, start, end)
        for p in proposals:
            h, w = p.after.shape[:2]
            norm = p.bbox.to_normalized(w, h)
            res.proposals += 1
            if match_alert(p.ts, norm, alerts, cfg.match_before_s, cfg.match_after_s):
                res.matched += 1
                continue
            if known_deposit_at(p.ts, norm, present) is not None:
                res.known += 1  # quelqu'un fouille ou complète un tas déjà signalé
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
        known=res.known,
        transient=res.transient,
    )
    log.info(
        "contrôle croisé %s %s : %d images (%d abîmée(s) écartée(s)), %d proposition(s), %d retrouvée(s), "
        "%d manquée(s) possible(s), %d sur un dépôt déjà signalé, %d passagère(s)",
        camera.id,
        key,
        res.frames,
        res.damaged,
        res.proposals,
        res.matched,
        res.missed,
        res.known,
        res.transient,
    )
    return res
