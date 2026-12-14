"""Identification du véhicule d'un dépôt déjà enregistré, à partir du véhicule désigné par un agent.

Cas d'usage : le suivi a lié le mauvais véhicule (ou aucun). L'agent désigne, parmi les véhicules repartis
pendant la visite, celui de l'auteur ; le verdict est recalculé avec les mêmes règles qu'en direct
(aller-retour, ordre de passage). La plaque n'est jamais affichée ici : elle se consulte sur la fiche,
consultation tracée.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

from depotwatch.config import PlatesConfig
from depotwatch.services.plate_calibration import SideCalibration
from depotwatch.services.plates import copy_to_deposit
from depotwatch.services.vehicle_match import VehicleVisit, Verdict, match_vehicle, verdict_summary

SEARCH_BEFORE_S = 600.0  # véhicules repartis jusqu'à 10 min avant l'apparition de l'objet…
SEARCH_AFTER_S = 900.0  # … et jusqu'à 15 min après (le véhicule peut rester garé)


def candidate_vehicles(repo, deposit) -> list[dict]:
    """Véhicules repartis autour de la visite (sans plaque) : id, arrivée, départ, côté, type."""
    t0 = deposit.visit_start or deposit.appeared_at
    t1 = deposit.visit_end or deposit.appeared_at
    return repo.departures_detail(
        t0 - timedelta(seconds=SEARCH_BEFORE_S), t1 + timedelta(seconds=SEARCH_AFTER_S), deposit.camera_id
    )


def reidentify(repo, store, cfg: PlatesConfig, deposit, departure_id: int, arrival: datetime | None = None) -> Verdict:
    dep = next((d for d in candidate_vehicles(repo, deposit) if d["id"] == departure_id), None)
    if dep is None:
        raise ValueError(f"véhicule {departure_id} : pas reparti pendant la visite du dépôt {deposit.id}")
    visit = VehicleVisit(
        arrival or dep["arrival"] or dep["departure"], dep["departure"], dep["label"], side=dep["side"]
    )
    reads = repo.plates_between(
        visit.arrival - timedelta(seconds=900), visit.departure + timedelta(seconds=cfg.offset_s + cfg.tolerance_s + 60)
    )
    departures = [
        (d["departure"], d["side"])
        for d in repo.departures_detail(
            visit.departure - timedelta(seconds=90), visit.departure + timedelta(seconds=90), deposit.camera_id
        )
    ]
    side_cal = repo.plate_calibration(deposit.camera_id).get(dep["side"]) or SideCalibration(
        dep["side"] or "?", None, 0.0, 0.0, 0.0, 0.0, 0, False, "calage pas encore calculé"
    )
    verdict = match_vehicle(visit, reads, departures, cfg, {}, side_cal=side_cal)
    repo.unlink_plates(deposit.id)
    if verdict.matches:
        repo.link_plates(
            deposit.id,
            [
                (m.read.id, i + 1, m.score, m.evidence.get("écart_s", 0.0), "départ", m.evidence)
                for i, m in enumerate(verdict.matches)
            ],
        )
        if deposit.after_path:
            copy_to_deposit(store, store.root / Path(deposit.after_path).parent, verdict.matches)
    parts = [p for p in (deposit.verification or "").split(" · ") if p and not p.startswith("véhicule :")]
    parts.append(f"véhicule désigné par un agent (reparti à {visit.departure.astimezone():%H:%M:%S})")
    parts.append(verdict_summary(verdict))  # jamais la plaque elle-même
    deposit.verification = " · ".join(parts)
    deposit.plate_verdict = verdict.level
    repo.update(deposit)
    return verdict
