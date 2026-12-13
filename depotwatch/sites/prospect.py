"""Prospection : relire des jours d'enregistrements d'une caméra et compter les objets abandonnés qui restent.

Sert à choisir les sites à surveiller sur une mesure, pas à l'œil. Seule une vignette recadrée (avant/après) est
gardée par objet trouvé ; elle est purgée avec la conservation des preuves.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import cv2

from depotwatch.crosscheck.runner import strip_before_after
from depotwatch.datasets.timelapse import TimelapseMiner

log = logging.getLogger(__name__)
FULL_FRAME = [(0.03, 0.03), (0.97, 0.03), (0.97, 0.97), (0.03, 0.97)]


@dataclass(slots=True)
class ProspectResult:
    frames: int = 0
    proposals: int = 0
    skipped_days: int = 0
    errors: int = 0


def prospect_camera(
    cam, days: list[date], source, detector, judge, repo, out_dir: Path, step_s: float = 600, judge_min: float = 0.2
) -> ProspectResult:
    """Prospecte les jours non encore faits (dans l'ordre ; le détecteur continue d'un jour au suivant)."""
    res = ProspectResult()
    out_dir = Path(out_dir)
    miner, prev = None, None
    for day in sorted(days):
        key = day.isoformat()
        if repo.prospect_done(cam.device_id, key):
            res.skipped_days += 1
            miner = None
            continue
        if miner is None or prev != day - timedelta(days=1):
            miner = TimelapseMiner(
                FULL_FRAME, detector, judge=judge, judge_min=judge_min, gap_reset_s=max(900, step_s * 3)
            )
        prev = day
        start = datetime(day.year, day.month, day.day).astimezone()
        frames, proposals, error = 0, [], None
        try:
            for ts, img in source.frames(start, start + timedelta(days=1)):
                frames += 1
                proposals += miner.feed(ts, img)
        except Exception as exc:  # noqa: BLE001 — consigné, le jour sera repris
            error = type(exc).__name__
            log.warning("prospection %s %s : %s", cam.name, key, error)
            miner = None
        repo.delete_prospect_findings(cam.device_id, start, start + timedelta(days=1))
        folder = out_dir / cam.device_id
        for p in proposals:
            folder.mkdir(parents=True, exist_ok=True)
            h, w = p.after.shape[:2]
            name = f"{p.ts:%Y%m%d-%H%M%S}.jpg"
            strip = strip_before_after(p.before, p.after, p.bbox, "avant", f"après  {p.ts:%d/%m %H:%M}")
            cv2.imwrite(str(folder / name), strip, [cv2.IMWRITE_JPEG_QUALITY, 85])
            repo.add_prospect_finding(cam.device_id, p.ts, p.bbox.to_normalized(w, h), f"{cam.device_id}/{name}")
        repo.add_prospect_day(cam.device_id, cam.name, key, frames, len(proposals), error)
        res.frames += frames
        res.proposals += len(proposals)
        res.errors += error is not None
        log.info("prospection %s %s : %d images, %d objet(s)", cam.name, key, frames, len(proposals))
    return res
