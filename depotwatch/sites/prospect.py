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
    cam,
    days: list[date],
    source,
    detector,
    judge,
    repo,
    out_dir: Path,
    step_s: float = 300,
    judge_min: float = 0.35,
    hours: tuple[int, int] = (0, 24),
    analysis_width: int = 1280,
    min_area_ratio: float = 0.0003,
) -> ProspectResult:
    """Prospecte les jours non encore faits (dans l'ordre ; le détecteur continue d'un jour au suivant).

    Réglages mesurés sur le time-lapse validé (4 vrais dépôts de 2 % de la largeur) : à 960 px et 0,2 % de
    surface minimale, aucun n'est retrouvé ; à 1 280 px, 0,03 %, une image toutes les 5 min et juge ≥ 0,35 :
    3 sur 4 (≈ 1,4 fausse piste par jour et par caméra).
    Avec `hours`, seule la plage de jour est relue ; la nuit n'efface pas la référence (dépôts nocturnes vus
    le matin).
    """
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
            gap = max(900, step_s * 3) + (24 - (hours[1] - hours[0])) * 3600
            miner = TimelapseMiner(
                FULL_FRAME,
                detector,
                judge=judge,
                judge_min=judge_min,
                gap_reset_s=gap,
                analysis_width=analysis_width,
                min_area_ratio=min_area_ratio,
            )
        prev = day
        start = datetime(day.year, day.month, day.day).astimezone()
        frames, proposals, error = 0, [], None
        try:
            for ts, img in source.frames(start + timedelta(hours=hours[0]), start + timedelta(hours=hours[1])):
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
